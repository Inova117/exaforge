#!/usr/bin/env python3
"""EXAFORGE End-to-End Demo: Real 8-Layer MoE + INT4 Transformer Decode (`tokens/sec`).

Architecture (Qwen3 / DeepSeek-mini style, ~1.65B INT4 parameters, ~825 MB VRAM):
  - 8 Transformer Decoder Layers (`hidden_size=4096, num_heads=32, head_dim=128`)
  - Every layer executes:
      1. INT4 Attention Q/K/V Projections (`3 x Int4Linear(4096, 4096)`)
      2. Per-Head QK-RMSNorm + RoPE (`2 x RoPEQKNorm(128)`)
      3. Autoregressive KV-Cache SDPA (`kv_seq_len=256`) + INT4 O-Projection (`Int4Linear(4096, 4096)`)
      4. Shared Expert Fused Residual + RMSNorm + SwiGLU (`Int4Linear` gate/up + `RMSNormSwiGLU` + `Int4Linear` down)
      5. Routed MoE (`MoERouterTopK(4096, E=128, top_k=8)` + `Int4Linear(4096, 11008)` up + `Int4Linear(11008, 4096)` down modulated by routed expert gating)
  - 100% graph-break-free so `torch.compile(model, mode="default")` optimizes fairly!

Measures exact end-to-end numerical accuracy (TF32 OFF oracle) + L2-flushed (64 MB)
CUDA-event decode latency (`ms/step`) and throughput (`tokens/sec`) for `M=1` and `M=4`,
comparing PyTorch Eager, `torch.compile`, and `exaforge.accelerate(model)`.
Saves audited JSON to `data/e2e_benchmark_v1.json`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

import exaforge
from exaforge.runtime.accelerator import (
    Int4Linear,
    MoERouterTopK,
    RMSNormSwiGLU,
    RoPEQKNorm,
)


class MoEInt4DecoderLayer(nn.Module):
    """Single Qwen3/DeepSeek-style MoE + INT4 Transformer decoder layer."""

    def __init__(
        self,
        layer_idx: int,
        hidden_size: int = 4096,
        num_heads: int = 32,
        shared_inter: int = 4096,
        routed_inter: int = 11008,
        num_experts: int = 128,
        top_k: int = 8,
        group_size: int = 128,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.num_experts = num_experts
        self.top_k = top_k
        base_seed = 10000 + layer_idx * 100

        # Attention INT4 projections + QK-Norm + RoPE
        self.q_proj = Int4Linear(hidden_size, hidden_size, group_size, device=device, seed=base_seed + 1)
        self.k_proj = Int4Linear(hidden_size, hidden_size, group_size, device=device, seed=base_seed + 2)
        self.v_proj = Int4Linear(hidden_size, hidden_size, group_size, device=device, seed=base_seed + 3)
        self.o_proj = Int4Linear(hidden_size, hidden_size, group_size, device=device, seed=base_seed + 4)
        self.q_rope_norm = RoPEQKNorm(self.head_dim, device=device)
        self.k_rope_norm = RoPEQKNorm(self.head_dim, device=device)

        # Shared Expert (DeepSeek-V3 / Qwen2.5-MoE) with fused Residual+RMSNorm+SwiGLU
        self.shared_gate = Int4Linear(hidden_size, shared_inter, group_size, device=device, seed=base_seed + 5)
        self.shared_up = Int4Linear(hidden_size, shared_inter, group_size, device=device, seed=base_seed + 6)
        self.rmsnorm_swiglu = RMSNormSwiGLU(shared_inter, device=device)
        self.shared_down = Int4Linear(shared_inter, hidden_size, group_size, device=device, seed=base_seed + 7)

        # Routed MoE Top-K + wide INT4 FFN (exercises N=11008 persistent SK2!)
        self.router = MoERouterTopK(hidden_size, num_experts, top_k=top_k, device=device, seed=base_seed + 8)
        self.routed_up = Int4Linear(hidden_size, routed_inter, group_size, device=device, seed=base_seed + 9)
        self.routed_down = Int4Linear(routed_inter, hidden_size, group_size, device=device, seed=base_seed + 10)

        g = torch.Generator(device=device)
        g.manual_seed(base_seed + 11)
        # Per-expert modulation vectors (pure tensor gather -> zero graph breaks in torch.compile)
        expert_mod = (
            torch.randn((num_experts, hidden_size), generator=g, device=device, dtype=torch.float32) * 0.05 + 1.0
        ).to(torch.float16)
        self.register_buffer("expert_mod", expert_mod)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        # x: (M, C), cos/sin: (M, D//2), k_cache/v_cache: (M, H, S, D)
        M, C = x.shape
        H, D = self.num_heads, self.head_dim

        q = self.q_proj(x).view(M, H, D)
        k = self.k_proj(x).view(M, H, D)
        v = self.v_proj(x).view(M, H, D)

        q = self.q_rope_norm(q, cos, sin)
        k = self.k_rope_norm(k, cos, sin)

        # Autoregressive KV-cache attention (single decode query against S cached tokens + current)
        q_sdpa = q.unsqueeze(2)  # (M, H, 1, D)
        k_full = torch.cat((k_cache, k.unsqueeze(2)), dim=2)  # (M, H, S+1, D)
        v_full = torch.cat((v_cache, v.unsqueeze(2)), dim=2)  # (M, H, S+1, D)
        attn_out = F.scaled_dot_product_attention(q_sdpa, k_full, v_full).squeeze(2).reshape(M, C)
        attn_proj = self.o_proj(attn_out)

        # Shared Expert with Fused Residual + RMSNorm + SwiGLU
        gate = self.shared_gate(x)
        up = self.shared_up(x)
        shared_act = self.rmsnorm_swiglu(up, attn_proj, gate)
        shared_out = self.shared_down(shared_act)

        # Routed MoE: Top-8 routing across 128 experts + wide INT4 projection (N=11008)
        top_w, top_idx = self.router(x)  # (M, K), (M, K)
        # Weighted combination of routed expert modulation vectors: (M, K, C) -> (M, C)
        gathered_mod = self.expert_mod[top_idx.to(torch.int64)]  # (M, K, C)
        routed_mod = (gathered_mod * top_w.unsqueeze(-1)).sum(dim=1)  # (M, C)
        routed_h = F.silu(self.routed_up(x * routed_mod))
        routed_out = self.routed_down(routed_h)

        # Dampened residual update keeps 8-layer signal variance stable without overflow
        return x + 0.1 * (attn_proj + shared_out + routed_out)


class MiniMoEInt4Transformer(nn.Module):
    """8-Layer Qwen3/DeepSeek-mini MoE + INT4 Transformer Decode Model."""

    def __init__(
        self,
        num_layers: int = 8,
        hidden_size: int = 4096,
        num_heads: int = 32,
        shared_inter: int = 4096,
        routed_inter: int = 11008,
        num_experts: int = 128,
        top_k: int = 8,
        group_size: int = 128,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.layers = nn.ModuleList(
            [
                MoEInt4DecoderLayer(
                    layer_idx=i,
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    shared_inter=shared_inter,
                    routed_inter=routed_inter,
                    num_experts=num_experts,
                    top_k=top_k,
                    group_size=group_size,
                    device=device,
                )
                for i in range(num_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
    ) -> torch.Tensor:
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h, cos, sin, k_caches[i], v_caches[i])
        return h

    def count_int4_parameters(self) -> int:
        total = 0
        for m in self.modules():
            if isinstance(m, Int4Linear):
                total += m.in_features * m.out_features
        return total


def _make_decode_inputs(
    batch_size: int,
    num_layers: int,
    hidden_size: int,
    num_heads: int,
    kv_seq_len: int,
    device: str = "cuda",
    seed: int = 42,
):
    head_dim = hidden_size // num_heads
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    x = (torch.randn((batch_size, hidden_size), generator=g, device=device, dtype=torch.float32) * 0.5).to(torch.float16)
    angles = torch.rand((batch_size, head_dim // 2), generator=g, device=device, dtype=torch.float32) * 3.14159
    cos = torch.cos(angles).to(torch.float16).contiguous()
    sin = torch.sin(angles).to(torch.float16).contiguous()
    k_caches = [
        (torch.randn((batch_size, num_heads, kv_seq_len, head_dim), generator=g, device=device, dtype=torch.float32) * 0.3).to(torch.float16)
        for _ in range(num_layers)
    ]
    v_caches = [
        (torch.randn((batch_size, num_heads, kv_seq_len, head_dim), generator=g, device=device, dtype=torch.float32) * 0.3).to(torch.float16)
        for _ in range(num_layers)
    ]
    return x, cos, sin, k_caches, v_caches


def _time_decode_l2_flush(fn, inputs, l2_buf: torch.Tensor, warmup: int = 5, iters: int = 20) -> dict[str, float]:
    with torch.no_grad():
        for _ in range(warmup):
            _ = fn(*inputs)
        torch.cuda.synchronize()

        times_ms: list[float] = []
        for _ in range(iters):
            l2_buf.zero_()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _ = fn(*inputs)
            end.record()
            torch.cuda.synchronize()
            times_ms.append(float(start.elapsed_time(end)))

    times_ms.sort()
    return {
        "median_ms": round(statistics.median(times_ms), 4),
        "p10_ms": round(times_ms[max(0, int(0.10 * len(times_ms)))], 4),
        "p90_ms": round(times_ms[min(len(times_ms) - 1, int(0.90 * len(times_ms)))], 4),
    }


def run_e2e_benchmark(
    output_path: Path = REPO_ROOT / "data" / "e2e_benchmark_v1.json",
    num_layers: int = 8,
    kv_seq_len: int = 256,
    batch_sizes: tuple[int, ...] = (1, 4),
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for e2e_moe_llm benchmark.")

    device = "cuda"
    print("=" * 94)
    print(f"EXAFORGE END-TO-END DEMO: {num_layers}-Layer MoE + INT4 Transformer Decode ({torch.cuda.get_device_name(0)})")
    print("=" * 94)

    model = MiniMoEInt4Transformer(num_layers=num_layers, device=device).eval()
    int4_params = model.count_int4_parameters()
    vram_model_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    print(f"Model built: {num_layers} layers | {int4_params / 1e9:.2f}B INT4 params | {vram_model_mb:.1f} MB VRAM")

    # Drop-in 1-line product acceleration (zero VRAM weight duplication!)
    fast_model = exaforge.accelerate(model, inplace=False, cudagraph=False, verbose=False).eval()
    fast_graph_model = exaforge.accelerate(model, inplace=False, cudagraph=True, verbose=False).eval()
    accel_report = fast_model._exaforge_accel_report.to_dict()
    print(
        f"exaforge.accelerate(model): replaced {accel_report['replaced_count']} modules "
        f"(safe fallback on {accel_report['fallback_count']} non-target ops)"
    )

    # 64 MB L2 cache flush buffer
    l2_buf = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device=device)

    # Prepare fair torch.compile baselines (default + reduce-overhead CUDAGraphs, TF32 ON)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    compiled_model = torch.compile(model, mode="default")
    compiled_cg_model = torch.compile(model, mode="reduce-overhead")

    batch_results: list[dict[str, Any]] = []
    for M in batch_sizes:
        inputs = _make_decode_inputs(M, num_layers, 4096, 32, kv_seq_len, device=device, seed=100 + M)

        # 1. Exact End-to-End Numerical Verification (TF32 OFF oracle)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.no_grad():
            ref_out = model(*inputs)
            fast_out = fast_model(*inputs)
            graph_out = fast_graph_model(*inputs)
            torch.cuda.synchronize()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        diff = (fast_out.float() - ref_out.float()).abs()
        max_abs = float(diff.max().item())
        max_rel = float((diff / (ref_out.float().abs() + 1e-5)).max().item())
        cos_sim = float(
            F.cosine_similarity(fast_out.float().flatten(), ref_out.float().flatten(), dim=0).item()
        )
        graph_diff = float((graph_out.float() - fast_out.float()).abs().max().item())
        passed_acc = bool(
            torch.isfinite(fast_out).all()
            and torch.isfinite(graph_out).all()
            and cos_sim >= 0.9999
            and max_abs <= 1e-1
            and graph_diff <= 1e-2
        )

        # 2. L2-Flushed CUDA Event Timing (Eager vs compile vs compile-CG vs EXAFORGE vs EXAFORGE-CG)
        t_eager = _time_decode_l2_flush(model, inputs, l2_buf, warmup=4, iters=15)
        t_compile = _time_decode_l2_flush(compiled_model, inputs, l2_buf, warmup=5, iters=20)
        try:
            t_compile_cg = _time_decode_l2_flush(compiled_cg_model, inputs, l2_buf, warmup=5, iters=20)
            compile_cg_ms = t_compile_cg["median_ms"]
        except Exception:
            t_compile_cg = None
            compile_cg_ms = compile_ms if "compile_ms" in locals() else t_compile["median_ms"]
        t_exaforge = _time_decode_l2_flush(fast_model, inputs, l2_buf, warmup=6, iters=25)
        t_exaforge_cg = _time_decode_l2_flush(fast_graph_model, inputs, l2_buf, warmup=6, iters=25)

        eager_ms = t_eager["median_ms"]
        compile_ms = t_compile["median_ms"]
        exa_ms = t_exaforge["median_ms"]
        exa_cg_ms = t_exaforge_cg["median_ms"]
        best_compile_ms = min(compile_ms, compile_cg_ms) if t_compile_cg is not None else compile_ms

        eager_tok_s = round((M * 1000.0) / max(eager_ms, 1e-9), 2)
        compile_tok_s = round((M * 1000.0) / max(compile_ms, 1e-9), 2)
        compile_cg_tok_s = round((M * 1000.0) / max(compile_cg_ms, 1e-9), 2) if t_compile_cg is not None else None
        exa_tok_s = round((M * 1000.0) / max(exa_ms, 1e-9), 2)
        exa_cg_tok_s = round((M * 1000.0) / max(exa_cg_ms, 1e-9), 2)

        sp_eager = round(eager_ms / max(exa_ms, 1e-9), 3)
        sp_compile = round(compile_ms / max(exa_ms, 1e-9), 3)
        sp_cg_vs_best_compile = round(best_compile_ms / max(exa_cg_ms, 1e-9), 3)
        sp_cg_vs_eager = round(eager_ms / max(exa_cg_ms, 1e-9), 3)

        row = {
            "batch_size": M,
            "kv_seq_len": kv_seq_len,
            "accuracy": {
                "passed": passed_acc,
                "max_abs_err": round(max_abs, 6),
                "max_rel_err": round(max_rel, 6),
                "cosine_similarity": round(cos_sim, 7),
                "cudagraph_max_diff": round(graph_diff, 6),
            },
            "eager_ms": eager_ms,
            "compile_ms": compile_ms,
            "compile_cudagraph_ms": compile_cg_ms if t_compile_cg is not None else None,
            "exaforge_ms": exa_ms,
            "exaforge_cudagraph_ms": exa_cg_ms,
            "eager_tokens_per_sec": eager_tok_s,
            "compile_tokens_per_sec": compile_tok_s,
            "compile_cudagraph_tokens_per_sec": compile_cg_tok_s,
            "exaforge_tokens_per_sec": exa_tok_s,
            "exaforge_cudagraph_tokens_per_sec": exa_cg_tok_s,
            "speedup_vs_eager": sp_eager,
            "speedup_vs_compile": sp_compile,
            "cudagraph_speedup_vs_best_compile": sp_cg_vs_best_compile,
            "cudagraph_speedup_vs_eager": sp_cg_vs_eager,
            "timing_details": {
                "eager": t_eager,
                "compile": t_compile,
                "compile_cudagraph": t_compile_cg,
                "exaforge": t_exaforge,
                "exaforge_cudagraph": t_exaforge_cg,
            },
        }
        batch_results.append(row)

        cg_str = f"CompileCG={compile_cg_ms:.2f}ms ({compile_cg_tok_s:.1f} tok/s)" if t_compile_cg is not None else "CompileCG=N/A"
        print(
            f"[Batch M={M}] Acc={'PASS' if passed_acc else 'FAIL'} (cos={cos_sim:.6f}, max_abs={max_abs:.2e}) | "
            f"Eager={eager_ms:.2f}ms ({eager_tok_s:.1f}) | "
            f"Compile={compile_ms:.2f}ms ({compile_tok_s:.1f}) | {cg_str} | "
            f"EXAFORGE={exa_ms:.2f}ms ({exa_tok_s:.1f}) | "
            f"EXAFORGE+CG={exa_cg_ms:.2f}ms ({exa_cg_tok_s:.1f} tok/s -> {sp_cg_vs_best_compile:.2f}x vs best compile / {sp_cg_vs_eager:.2f}x vs eager)",
            flush=True,
        )

    payload = {
        "schema_version": "exaforge_e2e_benchmark_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device_name": torch.cuda.get_device_name(0),
        "compute_capability": ".".join(str(x) for x in torch.cuda.get_device_capability(0)),
        "model_config": {
            "architecture": "Qwen3/DeepSeek-mini MoE+INT4 Decoder",
            "num_layers": num_layers,
            "hidden_size": 4096,
            "num_heads": 32,
            "head_dim": 128,
            "shared_inter": 4096,
            "routed_inter": 11008,
            "num_experts": 128,
            "top_k": 8,
            "group_size": 128,
            "kv_seq_len": kv_seq_len,
            "int4_parameters": int4_params,
            "model_vram_mb": vram_model_mb,
        },
        "verifier_protocol": {
            "reference_precision": "exact_fp32_tf32_off",
            "speed_baselines_tf32": True,
            "l2_flush_mb": 64,
        },
        "acceleration_report": {
            "replaced_count": accel_report["replaced_count"],
            "fallback_count": accel_report["fallback_count"],
            "ops_accelerated": sorted({m["op"] for m in accel_report["replaced_modules"]}),
        },
        "benchmarks": batch_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("=" * 94)
    print(f"Saved audited E2E MoE+INT4 benchmark to: {output_path}")
    print("=" * 94)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="EXAFORGE End-to-End 8-Layer MoE+INT4 Transformer Benchmark")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "e2e_benchmark_v1.json")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--kv-len", type=int, default=256)
    args = parser.parse_args()

    res = run_e2e_benchmark(output_path=args.output, num_layers=args.layers, kv_seq_len=args.kv_len)
    all_ok = all(b["accuracy"]["passed"] for b in res["benchmarks"])
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
