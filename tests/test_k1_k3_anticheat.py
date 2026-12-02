"""Unit tests for EXAFORGE Anti-Cheat & Kill Criteria K1-K3 cloud suite (covers B1–B7)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from exaforge.core.provenance import collect_provenance, compute_source_tree_sha256, file_sha256
from exaforge.core.types import EvalResult
from exaforge.demos.hf_real_llm_benchmark import (
    build_prompt_ids,
    evaluate_k3_prefill,
    torchao_skip_lm_head_filter,
)
from exaforge.domains.gpu_kernels.verifier import (
    GPUKernelEvaluator,
    _compile_fallback_chain,
)
from scripts.benchmark_70b_and_marlin import (
    SHAPES,
    _tensor_nbytes,
    bootstrap_geomean_speedup_ci,
    bootstrap_speedup_ci,
    compute_cold_l2_slots,
    evaluate_k1_k2,
)


def test_provenance_includes_generated_kernels_and_never_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EXAFORGE_GIT_COMMIT", raising=False)
    prov = collect_provenance()
    assert prov["git_commit"] != "unknown"
    assert len(prov["source_tree_sha256"]) == 64
    assert prov["source_tree_sha256"] == compute_source_tree_sha256()

    # B6: source_tree_sha256 MUST include data/generated/**/*.py (the measured g29 kernel!)
    (tmp_path / "exaforge").mkdir()
    (tmp_path / "exaforge" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "data" / "generated").mkdir(parents=True)
    gen_k = tmp_path / "data" / "generated" / "kern.py"
    gen_k.write_text("def run_kernel(): return 1\n", encoding="utf-8")
    h1 = compute_source_tree_sha256(tmp_path)
    gen_k.write_text("def run_kernel(): return 2\n", encoding="utf-8")
    h2 = compute_source_tree_sha256(tmp_path)
    assert h1 != h2, "Modifying data/generated/**/*.py must change source_tree_sha256"
    assert len(file_sha256(gen_k)) == 64

    # Non-git directory falls back to nogit-tree hash or .git_commit stamp (never "unknown")
    nogit_prov = collect_provenance(tmp_path)
    assert nogit_prov["git_commit"].startswith("nogit-tree:")
    assert nogit_prov["git_source"] == "source_tree_sha256"

    (tmp_path / ".git_commit").write_text("abc1234\n", encoding="utf-8")
    stamped_prov = collect_provenance(tmp_path)
    assert stamped_prov["git_commit"] == "abc1234"
    assert stamped_prov["git_source"] == "file:.git_commit"


def test_verifier_defaults_to_max_autotune_best_and_legacy_unknown_default(tmp_path: Path) -> None:
    # B1: verifier defaults to max-autotune-best (min of max-autotune & max-autotune-no-cudagraphs)
    ev = GPUKernelEvaluator(data_dir=tmp_path)
    assert ev.compile_mode == "max-autotune-best"
    assert _compile_fallback_chain("max-autotune-best") == (
        "max-autotune",
        "max-autotune-no-cudagraphs",
        "default",
    )
    assert _compile_fallback_chain("max-autotune-no-cudagraphs") == (
        "max-autotune-no-cudagraphs",
        "default",
    )
    assert _compile_fallback_chain("default") == ("default",)

    # B7: EvalResult.from_dict on legacy v1 records MUST default to "unknown", NEVER "max-autotune"
    old_payload = {
        "task_id": "t",
        "candidate_id": "c",
        "passed": True,
        "score": 1.5,
        "primary_metric": 0.2,
        "baseline_eager_ms": 0.6,
        "baseline_compile_ms": 0.3,
        "speedup_vs_eager": 3.0,
        "speedup_vs_compile": 1.5,
        "roofline_pct": 80.0,
        "effective_bw_gb_s": 250.0,
        "effective_tflops": 1.0,
        "max_abs_err": 1e-4,
        "max_rel_err": 1e-4,
        "niche_key": "memory_bound:rf_high:compact",
        "bottleneck": "memory_bound",
        "diagnostics": "ok",
    }
    parsed = EvalResult.from_dict(old_payload)
    assert parsed.compile_mode == "unknown"


def test_llama3_8b_ffn_shape_corrected_and_no_11008() -> None:
    llama3_shapes = [s for s in SHAPES if "Llama-3-8B" in s["label"]]
    assert len(llama3_shapes) == 2
    for s in llama3_shapes:
        assert s["N"] == 14336, f"Expected true Llama-3-8B FFN N=14336, got {s}"
        assert s["K"] == 4096
    assert all(s["N"] != 11008 for s in SHAPES)


def test_cold_l2_slot_calculation() -> None:
    l2_target = 128 * 1024 * 1024
    slots, ok = compute_cold_l2_slots(
        slot_bytes=6_422_528,
        l2_evict_bytes=l2_target,
        max_pool_bytes=512 * 1024 * 1024,
        replays_per_event=100,
    )
    assert ok is True
    assert slots * 6_422_528 >= l2_target

    slots_big, ok_big = compute_cold_l2_slots(
        slot_bytes=469_762_048,
        l2_evict_bytes=l2_target,
        max_pool_bytes=512 * 1024 * 1024,
        replays_per_event=100,
    )
    assert slots_big == 1
    assert ok_big is True


def test_tensor_nbytes_torchao_tile_packed_to_4d() -> None:
    """B8 regression: _tensor_nbytes must measure physical packed INT4 bytes, never logical BF16 size."""
    if not torch.cuda.is_available():
        return
    try:
        from torchao.quantization import Int4WeightOnlyConfig, quantize_
    except Exception:
        pytest.skip("torchao not installed")

    N, K, G = 14336, 4096, 128  # Llama-3-8B FFN
    lin = nn.Sequential(nn.Linear(K, N, bias=False, dtype=torch.bfloat16, device="cuda")).eval()
    quantize_(lin, Int4WeightOnlyConfig(group_size=G, int4_packing_format="tile_packed_to_4d"))

    measured = _tensor_nbytes(lin[0].weight)
    expected_int4_plus_scales = (N * K) // 2 + N * (K // G) * 4  # ~31.2 MB (logical BF16 would be 117.4 MB)
    assert abs(measured - expected_int4_plus_scales) / expected_int4_plus_scales <= 0.10, (
        f"Expected physical torchao INT4 bytes ~{expected_int4_plus_scales}, got {measured}"
    )

    slots, ok = compute_cold_l2_slots(
        slot_bytes=measured,
        l2_evict_bytes=128 * 1024 * 1024,
        max_pool_bytes=512 * 1024 * 1024,
        replays_per_event=100,
    )
    assert ok is True
    assert slots >= 5
    assert slots * measured >= 128 * 1024 * 1024


def test_paired_bootstrap_and_k1_k2_protocol_enforcement() -> None:
    # B4: paired interleaved bootstrap preserves shared drift cancellation
    drift = [0.05 * ((i % 20) - 10) / 10.0 for i in range(200)]
    base = [1.10 + d for d in drift]
    cand = [1.00 + d for d in drift]
    ci = bootstrap_speedup_ci(base, cand, n_boot=500, seed=42, paired=True)
    assert ci["bootstrap_mode"] == "paired_interleaved"
    assert ci["speedup_raw"] == pytest.approx(1.10, rel=1e-2)
    assert ci["ci95_low"] > 1.05
    assert ci["statistically_faster"] is True

    noisy_a = [1.00 + (0.05 if i % 2 == 0 else -0.05) for i in range(200)]
    noisy_b = [1.00 + (0.05 if i % 2 == 0 else -0.05) for i in range(200)]
    ci_tie = bootstrap_speedup_ci(noisy_a, noisy_b, n_boot=500, seed=42, paired=True)
    assert ci_tie["ci95_low"] <= 1.0 <= ci_tie["ci95_high"]
    assert ci_tie["statistically_faster"] is False

    valid_proto = {
        "replays_per_event": 100,
        "samples": 200,
        "timing_interleaved": True,
    }

    def _make_rows(
        marlin_ratios: list[float],
        cold_ok: bool = True,
        ao_actual_mode: str = "max-autotune-no-cudagraphs",
    ) -> list[dict]:
        return [
            {
                "spec": {"label": f"shape_{i}"},
                "backends": {
                    "exaforge_run_kernel": {"available": True, "cold_l2_verified": cold_ok, "roofline_exceeded_105pct": False},
                    "vllm_marlin_int4": {"available": True, "cold_l2_verified": cold_ok, "roofline_exceeded_105pct": False},
                    "torchao_int4_compile": {
                        "available": True,
                        "cold_l2_verified": cold_ok,
                        "roofline_exceeded_105pct": False,
                        "compile_mode_requested": "max-autotune-no-cudagraphs",
                        "compile_mode_actual": ao_actual_mode,
                    },
                },
                "exaforge_speedup_vs": {"vllm_marlin_int4": round(r, 3)},
                "exaforge_speedup_ci95_vs": {
                    "vllm_marlin_int4": {"speedup_raw": r, "statistically_faster": r > 1.01}
                },
            }
            for i, r in enumerate(marlin_ratios)
        ]

    gm_pass = bootstrap_geomean_speedup_ci([(base, cand)] * 7, n_boot=300, seed=42, paired=True)

    # Full valid PASS (4/7 unrounded wins)
    rows_pass = _make_rows([1.05, 1.04, 1.03, 1.01, 0.98, 0.97, 0.96])
    eval_ok = evaluate_k1_k2(
        rows_pass,
        {"vllm_marlin_int4": gm_pass, "torchao_int4_compile": gm_pass},
        timing_protocol=valid_proto,
    )
    assert eval_ok["K1_marlin"]["status"] == "PASS"
    assert eval_ok["K2_timing_torchao"]["status"] == "PASS"

    # NB2: 0.9996 rounds to 1.000 at 3 decimals but MUST NOT count as a K1 win!
    rows_round_cheat = _make_rows([1.05, 1.04, 1.03, 0.9996, 0.98, 0.97, 0.96])
    eval_round = evaluate_k1_k2(
        rows_round_cheat,
        {"vllm_marlin_int4": gm_pass, "torchao_int4_compile": gm_pass},
        timing_protocol=valid_proto,
    )
    assert eval_round["K1_marlin"]["shapes_won"] == 3
    assert eval_round["K1_marlin"]["status"] == "KILL"

    # B2: INVALID_PROTOCOL when replays < 100 or samples < 200 or not interleaved
    eval_low_samples = evaluate_k1_k2(
        rows_pass,
        {"vllm_marlin_int4": gm_pass, "torchao_int4_compile": gm_pass},
        timing_protocol={"replays_per_event": 10, "samples": 20, "timing_interleaved": True},
    )
    assert eval_low_samples["K1_marlin"]["status"] == "INVALID_PROTOCOL"
    assert eval_low_samples["K2_timing_torchao"]["status"] == "INVALID_PROTOCOL"

    # B2: INVALID_PROTOCOL when cold_l2_verified is False
    eval_warm = evaluate_k1_k2(
        _make_rows([1.05] * 7, cold_ok=False),
        {"vllm_marlin_int4": gm_pass, "torchao_int4_compile": gm_pass},
        timing_protocol=valid_proto,
    )
    assert eval_warm["K2_timing_torchao"]["status"] == "INVALID_PROTOCOL"

    # B2: INVALID_PROTOCOL when torchao fell back to compile_mode="default"
    eval_downgrade = evaluate_k1_k2(
        _make_rows([1.05] * 7, ao_actual_mode="default"),
        {"vllm_marlin_int4": gm_pass, "torchao_int4_compile": gm_pass},
        timing_protocol=valid_proto,
    )
    assert eval_downgrade["K2_timing_torchao"]["status"] == "INVALID_PROTOCOL"

    # Subset < 7 shapes -> INCOMPLETE_SUBSET
    eval_sub = evaluate_k1_k2(
        rows_pass[:3],
        {"vllm_marlin_int4": gm_pass, "torchao_int4_compile": gm_pass},
        timing_protocol=valid_proto,
    )
    assert eval_sub["K1_marlin"]["status"] == "INCOMPLETE_SUBSET"
    assert eval_sub["K2_timing_torchao"]["status"] == "INCOMPLETE_SUBSET"


def test_k3_prompt_builder_lm_head_filter_and_verdict_logic() -> None:
    # B5: torchao filter matches EXAFORGE by excluding lm_head
    lin = nn.Linear(16, 16)
    assert torchao_skip_lm_head_filter(lin, "model.layers.0.mlp.up_proj") is True
    assert torchao_skip_lm_head_filter(lin, "lm_head") is False
    assert torchao_skip_lm_head_filter(lin, "model.lm_head") is False
    assert torchao_skip_lm_head_filter(nn.LayerNorm(16), "model.norm") is False

    class DummyTokenizer:
        eos_token_id = 2

        def __call__(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = True):
            toks = [100 + (hash(w) % 5000) for w in text.split()]
            if return_tensors == "pt":
                return SimpleNamespace(input_ids=torch.tensor([toks], dtype=torch.long))
            return SimpleNamespace(input_ids=toks)

    tok = DummyTokenizer()
    ids_512 = build_prompt_ids(tok, min_tokens=512, batch_size=2, device="cpu")
    assert ids_512.shape == (2, 512)

    pass_res = evaluate_k3_prefill(
        {
            "exaforge_int4": {"cudagraph": {"ttft_ms": 62.0}},
            "hf_torchao_int4": {"available": True, "cudagraph": {"ttft_ms": 57.23}},
            "hf_fp16": {"cudagraph": {"ttft_ms": 37.35}},
        },
        prompt_tokens=512,
    )
    assert pass_res["status"] == "PASS"

    kill_res = evaluate_k3_prefill(
        {
            "exaforge_int4": {"cudagraph": {"ttft_ms": 221.03}},
            "hf_torchao_int4": {"available": True, "cudagraph": {"ttft_ms": 57.23}},
            "hf_fp16": {"cudagraph": {"ttft_ms": 37.35}},
        },
        prompt_tokens=512,
    )
    assert kill_res["status"] == "KILL"

    # NB8: missing EXAFORGE block does not raise TypeError(float(None))
    missing_res = evaluate_k3_prefill({}, prompt_tokens=512)
    assert missing_res["status"] == "BLOCKED_EXAFORGE_MISSING"


def test_live_gpu_verifier_max_autotune_best_picks_strongest_baseline(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        return
    ev = GPUKernelEvaluator(data_dir=tmp_path, compile_mode="max-autotune-best")
    hw = ev.ensure_hardware_profile()
    seed = Path("exaforge/domains/gpu_kernels/seeds/fused_rmsnorm_swiglu_v0.py").resolve()
    res = ev.evaluate("fused_rmsnorm_swiglu", seed, "smoke_max_autotune_best")
    assert res.passed is True
    assert res.compile_mode == "max-autotune-best"
    assert len(res.shape_results) == 3
    for sr in res.shape_results:
        assert sr["compile_mode_requested"] == "max-autotune-best"
        cands = sr["compile_candidates_ms"]
        assert "max-autotune" in cands and "max-autotune-no-cudagraphs" in cands
        # B1 invariant: compile_ms MUST equal min of both compiled baselines!
        assert sr["compile_ms"] == min(cands.values())
        assert sr["compile_mode_winner"] in cands
        assert sr["candidate_ci95_ms"][0] <= sr["candidate_ci95_ms"][1]
    assert hw.measured_bw_gb_s > 0
