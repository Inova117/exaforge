"""Unit tests for EXAFORGE Production Runtime (`exaforge.accelerate`) and General Zero-Touch Optimizer."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

import exaforge
from exaforge.core.optimizer import (
    inspect_target_module,
    optimize_module,
    retrieve_relevant_primitives,
)
from exaforge.core.types import Primitive
from exaforge.runtime.accelerator import Int4Linear, MoERouterTopK, RMSNormSwiGLU, RoPEQKNorm

REPO_ROOT = Path(__file__).resolve().parent.parent


class _TinyMixedModel(nn.Module):
    """Contains both EXAFORGE-supported ops and an unsupported nn.Linear (to test safe fallback)."""

    def __init__(self, device: str = "cuda") -> None:
        super().__init__()
        self.proj = Int4Linear(256, 256, group_size=128, device=device, seed=7)
        self.router = MoERouterTopK(256, 64, top_k=8, device=device, seed=8)
        self.norm_act = RMSNormSwiGLU(256, device=device)
        self.rope = RoPEQKNorm(64, device=device)
        self.unsupported = nn.Linear(256, 256, bias=False, device=device, dtype=torch.float16)

    def forward(self, x, res, gate, q, cos, sin):
        h = self.proj(x)
        a = self.norm_act(h, res, gate)
        w, idx = self.router(a)
        qr = self.rope(q, cos, sin)
        out = self.unsupported(a)
        return out, w, idx, qr


def test_accelerate_replacement_fallback_and_accuracy() -> None:
    if not torch.cuda.is_available():
        return
    model = _TinyMixedModel(device="cuda").eval()
    fast = exaforge.accelerate(model, inplace=False).eval()
    report = fast._exaforge_accel_report
    assert report.replaced_count == 4
    assert report.fallback_count >= 1  # self.unsupported stays untouched

    torch.manual_seed(42)
    x = torch.randn(4, 256, dtype=torch.float16, device="cuda") * 0.5
    res = torch.randn(4, 256, dtype=torch.float16, device="cuda") * 0.5
    gate = torch.randn(4, 256, dtype=torch.float16, device="cuda") * 0.5
    q = torch.randn(4, 4, 64, dtype=torch.float16, device="cuda") * 0.5
    angles = torch.rand(4, 32, dtype=torch.float32, device="cuda")
    cos, sin = torch.cos(angles).to(torch.float16), torch.sin(angles).to(torch.float16)

    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        ref_out, ref_w, ref_idx, ref_qr = model(x, res, gate, q, cos, sin)
        fast_out, fast_w, fast_idx, fast_qr = fast(x, res, gate, q, cos, sin)
        torch.cuda.synchronize()
    torch.backends.cuda.matmul.allow_tf32 = True

    assert torch.allclose(fast_out.float(), ref_out.float(), atol=5e-2, rtol=2e-2)
    assert torch.allclose(fast_w.float(), ref_w.float(), atol=1e-2, rtol=1e-2)
    assert torch.equal(fast_idx.to(torch.int64), ref_idx.to(torch.int64))
    assert torch.allclose(fast_qr.float(), ref_qr.float(), atol=1e-2, rtol=1e-2)

    # Also verify CUDA Graph capture + replay parity (including shape-keyed cache)
    fast_cg = exaforge.accelerate(model, inplace=False, cudagraph=True).eval()
    with torch.no_grad():
        cg_out1, cg_w1, cg_idx1, cg_qr1 = fast_cg(x, res, gate, q, cos, sin)
        cg_out2, cg_w2, cg_idx2, cg_qr2 = fast_cg(x, res, gate, q, cos, sin)
        torch.cuda.synchronize()
    assert torch.allclose(cg_out1.float(), fast_out.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(cg_out2.float(), fast_out.float(), atol=1e-2, rtol=1e-2)
    assert torch.equal(cg_idx2.to(torch.int64), fast_idx.to(torch.int64))


def test_accelerate_hf_quantize_and_decode_parity() -> None:
    if not torch.cuda.is_available():
        return
    from exaforge.runtime.hf_accelerator import ExaforgeHFInt4Linear, accelerate_hf

    class _MiniHF(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(512, 512, bias=True, dtype=torch.float16, device="cuda")
            self.down_proj = nn.Linear(512, 256, bias=False, dtype=torch.float16, device="cuda")
            self.lm_head = nn.Linear(256, 128, bias=False, dtype=torch.float16, device="cuda")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.down_proj(self.q_proj(x)))

    torch.manual_seed(11)
    m = _MiniHF().eval()
    x_dec = torch.randn(1, 1, 512, dtype=torch.float16, device="cuda") * 0.2
    x_pre = torch.randn(1, 24, 512, dtype=torch.float16, device="cuda") * 0.2
    with torch.no_grad():
        ref_dec = m(x_dec)
        ref_pre = m(x_pre)

    m_acc, rep = accelerate_hf(m, group_size=128)
    assert rep.replaced_layers == 2
    assert rep.skipped_layers == 1
    assert isinstance(m_acc.q_proj, ExaforgeHFInt4Linear)
    assert isinstance(m_acc.lm_head, nn.Linear)

    with torch.no_grad():
        out_dec = m_acc(x_dec)
        out_pre = m_acc(x_pre)
        torch.cuda.synchronize()

    cos_dec = float(torch.nn.functional.cosine_similarity(out_dec.float().flatten(), ref_dec.float().flatten(), dim=0))
    cos_pre = float(torch.nn.functional.cosine_similarity(out_pre.float().flatten(), ref_pre.float().flatten(), dim=0))
    assert cos_dec > 0.99, f"HF decode cosine too low: {cos_dec}"
    assert cos_pre > 0.99, f"HF prefill cosine too low: {cos_pre}"

    # Verify single-pass fused Triton INT4->FP16 prefill dequant matches PyTorch reference bit-for-bit within 1 ULP
    from exaforge.runtime.hf_accelerator import dequant_int4_to_fp16_fused

    qw, sc, zp = m_acc.q_proj.qweight, m_acc.q_proj.scales, m_acc.q_proj.zeros
    w_tri = dequant_int4_to_fp16_fused(qw, sc, zp, group_size=128)
    low = (qw & 0x0F).to(torch.float16)
    high = ((qw >> 4) & 0x0F).to(torch.float16)
    w_ref = (torch.stack((low, high), dim=-1).reshape(qw.shape[0], qw.shape[1] * 2) - zp.repeat_interleave(128, dim=-1)) * sc.repeat_interleave(128, dim=-1)
    assert float((w_tri.float() - w_ref.float()).abs().max().item()) < 2e-3


def test_optimizer_has_zero_hardcoded_demo_templates() -> None:
    """Hostile-diligence guard: optimizer.py must never contain demo-specific generators."""
    opt_src = (REPO_ROOT / "exaforge" / "core" / "optimizer.py").read_text(encoding="utf-8")
    forbidden = [
        "_synthesize_residual_rmsnorm_geglu_candidates",
        "fused_residual_rmsnorm_geglu",
        "unseen_geglu_rmsnorm_residual",
        "unseen_gemma3_softcap_attn",
        "fused_res_rmsnorm_geglu",
    ]
    for token in forbidden:
        assert token not in opt_src, f"Hardcoded demo template token found in optimizer.py: {token}"


def test_optimizer_ast_and_primitive_retrieval_on_arbitrary_modules() -> None:
    geglu_path = REPO_ROOT / "exaforge" / "demos" / "unseen_geglu_rmsnorm_residual.py"
    gemma_path = REPO_ROOT / "exaforge" / "demos" / "unseen_gemma3_softcap_attn.py"

    info1 = inspect_target_module(geglu_path.read_text(encoding="utf-8"))
    assert "rmsnorm" in info1["detected_ops"]
    assert "gelu" in info1["detected_ops"]
    assert info1["forward_args"] == ["x", "residual", "gate", "up", "weight"]

    info2 = inspect_target_module(gemma_path.read_text(encoding="utf-8"))
    assert "matmul" in info2["detected_ops"]
    assert "tanh" in info2["detected_ops"]
    assert "softmax" in info2["detected_ops"]
    assert "causal" in info2["detected_ops"]
    assert info2["forward_args"] == ["q", "k", "v"]

    prims = [
        Primitive("p_moe", "gpu_kernels", "MoE router topk", 86.0, "c1", ["moe"]),
        Primitive("p_attn", "gpu_kernels", "Split-causal FlashAttention-2 softmax matmul", 129.0, "c2", ["causal", "softmax"]),
    ]
    ranked = retrieve_relevant_primitives(prims, info2["detected_ops"], top_k=2)
    assert ranked[0].name == "p_attn"


def test_optimizer_local_mode_on_unseen_gemma3_softcap_attn() -> None:
    if not torch.cuda.is_available():
        return
    gemma_path = REPO_ROOT / "exaforge" / "demos" / "unseen_gemma3_softcap_attn.py"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_data = Path(tmp) / "data"
        tmp_data.mkdir(parents=True, exist_ok=True)
        # Copy cached hardware profile + primitives to avoid re-profiling during unit test
        for fname in ("hardware_profile.json", "primitives.json"):
            src = REPO_ROOT / "data" / fname
            if src.exists():
                shutil.copy2(src, tmp_data / fname)

        rep = optimize_module(
            target_path=gemma_path,
            data_dir=tmp_data,
            generations=1,
            backend="local",
        )
        assert rep["backend"] == "local"
        assert rep["best_result"] is not None
        assert rep["best_result"]["passed"] is True
        assert Path(rep["next_physics_prompt_path"]).exists()
        assert Path(rep["dropin_module_path"]).exists()
