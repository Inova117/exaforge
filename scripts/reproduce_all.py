#!/usr/bin/env python3
"""EXAFORGE v1 — One-Command Hermetic Reproduction & Audit Script.

Sequentially verifies all 15 final elite kernels (5 Core LLM/MoE operators +
10 official ScalingIntelligence/KernelBench Level 2 & 3 tasks) through EXAFORGE's
unmodified hermetic subprocess verifier (exact FP32 oracle with TF32 OFF,
TF32 ON for speed baselines, 64 MB L2 cache flush, 18 OOD dynamic-shape &
extreme-distribution checks), and writes an audited JSON report to
`data/verified_report_v1.json`.

Usage:
  .venv/bin/python scripts/reproduce_all.py
  .venv/bin/python scripts/reproduce_all.py --force-hardware   # e.g. on H100 / B200
  .venv/bin/python scripts/reproduce_all.py --suite kernelbench
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import triton

from exaforge.core.evolution import export_dashboard
from exaforge.core.ledger import DiscoveryLedger
from exaforge.core.provenance import collect_provenance
from exaforge.core.types import HardwareProfile
from exaforge.domains.gpu_kernels.benchmarks import (
    CORE_TASK_IDS,
    KERNELBENCH_TASK_IDS,
    TASKS,
)
from exaforge.domains.gpu_kernels.verifier import GPUKernelEvaluator, VALID_COMPILE_MODES

# Pinned manifest of the 15 final verified EXAFORGE v1 elite kernels (repo-relative paths).
ELITE_MANIFEST: dict[str, dict[str, str]] = {
    # --- 5 Core LLM / MoE Operators ---
    "fused_rmsnorm_swiglu": {
        "candidate_id": "fused_rmsnorm_swiglu_g001_i0",
        "code_path": "exaforge/domains/gpu_kernels/seeds/fused_rmsnorm_swiglu_v0.py",
        "backend": "Triton",
    },
    "fused_moe_router_topk": {
        "candidate_id": "fused_moe_router_topk_g008_i3",
        "code_path": "data/generated/fused_moe_router_topk/fused_moe_qwarp_g008_i3.py",
        "backend": "CUDA C++/PTX (NVRTC)",
    },
    "fused_int4_dequant_gemv": {
        "candidate_id": "fused_int4_dequant_gemv_g025_i3",
        "code_path": "data/generated/fused_int4_dequant_gemv/fused_int4_mma_g025_i3.py",
        "backend": "CUDA C++/PTX (NVRTC)",
    },
    "fused_rope_qknorm": {
        "candidate_id": "fused_rope_qknorm_g001_i0",
        "code_path": "exaforge/domains/gpu_kernels/seeds/fused_rope_qknorm_v0.py",
        "backend": "Triton",
    },
    "fused_cross_entropy_chunked": {
        "candidate_id": "fused_cross_entropy_chunked_g001_i0",
        "code_path": "exaforge/domains/gpu_kernels/seeds/fused_cross_entropy_chunked_v0.py",
        "backend": "Triton",
    },
    # --- 10 Official KernelBench-Verified Tasks (6 Level 2 + 4 Level 3) ---
    "kb_l2_14_gemm_div_sum_scale": {
        "candidate_id": "kb_l2_14_gemm_div_sum_scale_g006_i2",
        "code_path": "data/generated/kb_l2_14_gemm_div_sum_scale/kb_l2_14_g006_i2.py",
        "backend": "CUDA C++ (NVRTC)",
    },
    "kb_l2_22_matmul_scale_res_clamp_lse_mish": {
        "candidate_id": "kb_l2_22_matmul_scale_res_clamp_lse_mish_g003_i1",
        "code_path": "data/generated/kb_l2_22_matmul_scale_res_clamp_lse_mish/kb_l2_22_g003_i1.py",
        "backend": "Triton",
    },
    "kb_l2_37_matmul_swish_bias_groupnorm": {
        "candidate_id": "kb_l2_37_matmul_swish_bias_groupnorm_g003_i1",
        "code_path": "data/generated/kb_l2_37_matmul_swish_bias_groupnorm/kb_l2_37_g003_i1.py",
        "backend": "Triton",
    },
    "kb_l2_56_matmul_sigmoid_sum": {
        "candidate_id": "kb_l2_56_matmul_sigmoid_sum_g001_i0",
        "code_path": "data/generated/kb_l2_56_matmul_sigmoid_sum/kb_l2_56_g001_i0.py",
        "backend": "Triton",
    },
    "kb_l2_95_matmul_add_swish_tanh_gelu_hardtanh": {
        "candidate_id": "kb_l2_95_matmul_add_swish_tanh_gelu_hardtanh_g005_i1",
        "code_path": "data/generated/kb_l2_95_matmul_add_swish_tanh_gelu_hardtanh/kb_l2_95_g005_i1.py",
        "backend": "Triton",
    },
    "kb_l2_99_matmul_gelu_softmax": {
        "candidate_id": "kb_l2_99_matmul_gelu_softmax_g001_i0",
        "code_path": "data/generated/kb_l2_99_matmul_gelu_softmax/kb_l2_99_g001_i0.py",
        "backend": "Triton",
    },
    "kb_l3_43_mingpt_causal_attention": {
        "candidate_id": "kb_l3_43_mingpt_causal_attention_g007_i1",
        "code_path": "data/generated/kb_l3_43_mingpt_causal_attention/kb_l3_43_g007_i1.py",
        "backend": "Triton",
    },
    "kb_l3_44_minigpt_block": {
        "candidate_id": "kb_l3_44_minigpt_block_g001_i0",
        "code_path": "data/generated/kb_l3_44_minigpt_block/kb_l3_44_g001_i0.py",
        "backend": "Triton",
    },
    "kb_l3_50_relu_self_attention": {
        "candidate_id": "kb_l3_50_relu_self_attention_g007_i1",
        "code_path": "data/generated/kb_l3_50_relu_self_attention/kb_l3_50_g007_i1.py",
        "backend": "Triton",
    },
    "kb_l3_31_vision_attention": {
        "candidate_id": "kb_l3_31_vision_attention_g006_i1",
        "code_path": "data/generated/kb_l3_31_vision_attention/kb_l3_31_g006_i1.py",
        "backend": "Hybrid Triton + CUDA (NVRTC)",
    },
}


def _git_commit() -> str:
    return str(collect_provenance(REPO_ROOT)["git_commit"])


def _detect_backend(code_text: str) -> str:
    has_cuda = "compile_cuda_source" in code_text or "load_ptx_source" in code_text
    has_triton = "@triton.jit" in code_text
    if has_cuda and has_triton:
        return "Hybrid Triton + CUDA (NVRTC)"
    if has_cuda:
        return "CUDA C++/PTX (NVRTC)"
    if has_triton:
        return "Triton"
    return "PyTorch"


def _geomean(values: list[float]) -> float:
    pos = [v for v in values if v > 0.0]
    if not pos:
        return 0.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    passed_rows = [r for r in rows if r["passed"]]
    n_pass = len(passed_rows)
    return {
        "tasks_total": total,
        "tasks_passed": n_pass,
        "pass_rate": round(n_pass / total, 4) if total else 0.0,
        "geomean_speedup_vs_compile": round(_geomean([r["speedup_vs_compile"] for r in passed_rows]), 4),
        "geomean_speedup_vs_eager": round(_geomean([r["speedup_vs_eager"] for r in passed_rows]), 4),
        "mean_roofline_pct": round(
            sum(r["roofline_pct"] for r in passed_rows) / n_pass, 2
        ) if n_pass else 0.0,
        "median_roofline_pct": round(
            sorted(r["roofline_pct"] for r in passed_rows)[n_pass // 2], 2
        ) if n_pass else 0.0,
        "tasks_beating_compile": sum(1 for r in passed_rows if r["speedup_vs_compile"] >= 1.0),
    }


def _resolve_manifest(from_ledger: bool, data_dir: Path) -> dict[str, dict[str, str]]:
    if not from_ledger:
        return ELITE_MANIFEST
    ledger_path = data_dir / "ledger.jsonl"
    best: dict[str, dict[str, Any]] = {}
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            c = json.loads(line)
            ev = c.get("eval_result")
            if not ev or not ev.get("passed"):
                continue
            tid = c["task_id"]
            if tid not in best or ev["primary_metric"] < best[tid]["eval_result"]["primary_metric"]:
                best[tid] = c
    resolved: dict[str, dict[str, str]] = {}
    for tid, fallback in ELITE_MANIFEST.items():
        if tid in best:
            c = best[tid]
            p = Path(c["code_path"])
            rel = str(p.relative_to(REPO_ROOT)) if p.is_absolute() and REPO_ROOT in p.parents else str(p)
            text = (REPO_ROOT / rel).read_text(encoding="utf-8") if (REPO_ROOT / rel).exists() else ""
            resolved[tid] = {
                "candidate_id": c["candidate_id"],
                "code_path": rel,
                "backend": _detect_backend(text),
            }
        else:
            resolved[tid] = fallback
    return resolved


def _ensure_hardware_profile(
    evaluator: GPUKernelEvaluator, data_dir: Path, force_hardware: bool
) -> HardwareProfile:
    hw_path = data_dir / "hardware_profile.json"
    live_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    need_force = force_hardware
    if hw_path.exists() and not need_force:
        hw = HardwareProfile.from_dict(json.loads(hw_path.read_text(encoding="utf-8")))
        if hw.device_name == live_name:
            return hw
        print(
            f"[reproduce_all] Detected new GPU '{live_name}' (cached profile was '{hw.device_name}'); "
            "re-profiling empirical Roofline..."
        )
        need_force = True
    else:
        print(f"[reproduce_all] Profiling empirical GPU Roofline on '{live_name}'...")
    return evaluator.ensure_hardware_profile(force=need_force)


def main() -> int:
    parser = argparse.ArgumentParser(description="EXAFORGE v1 1-Command Hermetic Reproduction Suite")
    parser.add_argument("--suite", choices=["all", "core", "kernelbench"], default="all")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "verified_report_v1.json")
    parser.add_argument("--force-hardware", action="store_true", help="Re-profile empirical GPU Roofline")
    parser.add_argument("--from-ledger", action="store_true", help="Pick lowest-latency passing elite from ledger.jsonl")
    parser.add_argument("--no-dashboard", action="store_true", help="Skip re-exporting data/dashboard.html")
    parser.add_argument(
        "--compile-mode",
        choices=list(VALID_COMPILE_MODES),
        default="max-autotune-best",
        help="torch.compile mode for baseline comparison (default: max-autotune-best = min of max-autotune & max-autotune-no-cudagraphs)",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU is required to run EXAFORGE reproduction suite.", file=sys.stderr)
        return 2

    data_dir = args.data_dir.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    evaluator = GPUKernelEvaluator(data_dir=data_dir, compile_mode=args.compile_mode)
    hw = _ensure_hardware_profile(evaluator, data_dir, args.force_hardware)
    manifest = _resolve_manifest(args.from_ledger, data_dir)

    if args.suite == "core":
        task_ids = list(CORE_TASK_IDS)
    elif args.suite == "kernelbench":
        task_ids = list(KERNELBENCH_TASK_IDS)
    else:
        task_ids = list(CORE_TASK_IDS) + list(KERNELBENCH_TASK_IDS)

    t_start = time.time()

    print("=" * 98)
    print(f"EXAFORGE v1 HERMETIC REPRODUCTION | GPU: {hw.device_name} ({hw.compute_capability})")
    print(
        f"Empirical Roofline: BW={hw.measured_bw_gb_s:.2f} GB/s | "
        f"FP16={hw.measured_fp16_tflops:.2f} TFLOPs | TF32={hw.measured_tf32_tflops:.2f} TFLOPs | "
        f"Ridge={hw.ridge_point_fp16:.1f} FLOPs/B"
    )
    print(f"Tasks: {len(task_ids)} ({args.suite}) | Strict GPU serialization | 18 OOD checks + 64MB L2 flush")
    print("=" * 98)

    results: list[dict[str, Any]] = []
    for idx, tid in enumerate(task_ids, start=1):
        entry = manifest[tid]
        code_abs = (REPO_ROOT / entry["code_path"]).resolve()
        if not code_abs.exists():
            raise FileNotFoundError(f"Elite kernel file missing for {tid}: {code_abs}")
        code_bytes = code_abs.read_bytes()
        code_sha = hashlib.sha256(code_bytes).hexdigest()[:16]

        print(f"[{idx:02d}/{len(task_ids):02d}] Verifying {tid} ({entry['candidate_id']})...", flush=True)
        ev = evaluator.evaluate(
            task_id=tid,
            candidate_path=code_abs,
            candidate_id=entry["candidate_id"],
        )
        # Retry once ONLY on transient host/WSL2 PyTorch import SIGABRT (exit=-6), never on correctness/runtime errors
        if (not ev.passed) and ev.error and "SubprocessCrash(exit=-6)" in ev.error:
            print(f"        -> Transient import SIGABRT (exit=-6) on {tid}; retrying subprocess once...", flush=True)
            ev = evaluator.evaluate(
                task_id=tid,
                candidate_path=code_abs,
                candidate_id=entry["candidate_id"],
            )

        suite_tag = "core" if tid in CORE_TASK_IDS else (
            "kernelbench_l2" if tid.startswith("kb_l2_") else "kernelbench_l3"
        )
        row: dict[str, Any] = {
            "task_id": tid,
            "task_name": TASKS[tid].title,
            "suite": suite_tag,
            "candidate_id": entry["candidate_id"],
            "code_path": entry["code_path"],
            "code_sha256": code_sha,
            "backend": entry["backend"],
            "compile_mode_requested": args.compile_mode,
            "compile_mode_actual": ev.compile_mode,
            "passed": ev.passed,
            "candidate_ms": round(ev.primary_metric, 4),
            "eager_ms": round(ev.baseline_eager_ms, 4),
            "compile_ms": round(ev.baseline_compile_ms, 4),
            "speedup_vs_eager": round(ev.speedup_vs_eager, 3),
            "speedup_vs_compile": round(ev.speedup_vs_compile, 3),
            "effective_bw_gb_s": round(ev.effective_bw_gb_s, 2),
            "effective_tflops": round(ev.effective_tflops, 3),
            "roofline_pct": round(ev.roofline_pct, 2),
            "max_abs_err": ev.max_abs_err,
            "max_rel_err": ev.max_rel_err,
            "bottleneck": ev.bottleneck,
            "niche_key": ev.niche_key,
            "error": ev.error,
            "per_shape": ev.shape_results,
        }
        results.append(row)

        status_str = "PASS" if ev.passed else f"FAIL ({ev.error})"
        print(
            f"        -> {status_str} | cand={ev.primary_metric:.4f}ms "
            f"(eager={ev.baseline_eager_ms:.4f}ms, compile={ev.baseline_compile_ms:.4f}ms) | "
            f"{ev.speedup_vs_compile:.3f}x compile / {ev.speedup_vs_eager:.3f}x eager | "
            f"{ev.effective_bw_gb_s:.1f} GB/s, {ev.effective_tflops:.2f} TF, {ev.roofline_pct:.1f}% RF | "
            f"max_abs={ev.max_abs_err:.2e}",
            flush=True,
        )

    elapsed_s = round(time.time() - t_start, 2)
    core_rows = [r for r in results if r["suite"] == "core"]
    kb_rows = [r for r in results if r["suite"].startswith("kernelbench")]
    kb_l2_rows = [r for r in results if r["suite"] == "kernelbench_l2"]
    kb_l3_rows = [r for r in results if r["suite"] == "kernelbench_l3"]

    by_tid = {r["task_id"]: r for r in results}
    hito1_checks: dict[str, Any] = {}
    if "fused_int4_dequant_gemv" in by_tid:
        r = by_tid["fused_int4_dequant_gemv"]
        hito1_checks["fused_int4_dequant_gemv"] = {
            "passed_ood": r["passed"],
            "speedup_vs_compile": r["speedup_vs_compile"],
            "target_compile_gt_8_5x": r["speedup_vs_compile"] > 8.5,
            "effective_bw_gb_s": r["effective_bw_gb_s"],
            "target_bw_gt_220": r["effective_bw_gb_s"] > 220.0,
            "roofline_pct": r["roofline_pct"],
            "target_roofline_gt_66": r["roofline_pct"] > 66.0,
        }
    if "fused_moe_router_topk" in by_tid:
        r = by_tid["fused_moe_router_topk"]
        hito1_checks["fused_moe_router_topk"] = {
            "passed_ood": r["passed"],
            "speedup_vs_compile": r["speedup_vs_compile"],
            "target_compile_gt_8_0x": r["speedup_vs_compile"] > 8.0,
            "effective_bw_gb_s": r["effective_bw_gb_s"],
            "target_bw_gt_200": r["effective_bw_gb_s"] > 200.0,
            "roofline_pct": r["roofline_pct"],
            "target_roofline_gt_60": r["roofline_pct"] > 60.0,
        }

    kb_summary = _summarize_group(kb_rows) if kb_rows else {}
    hito2_checks = (
        {
            "tasks_passed_ge_9": kb_summary["tasks_passed"] >= 9,
            "geomean_compile_ge_1_5x": kb_summary["geomean_speedup_vs_compile"] >= 1.5,
            "geomean_eager_ge_3_0x": kb_summary["geomean_speedup_vs_eager"] >= 3.0,
            "mean_roofline_gt_55": kb_summary["mean_roofline_pct"] > 55.0,
        }
        if kb_rows
        else {}
    )

    ledger = DiscoveryLedger(data_dir)
    primitives = [p.to_dict() for p in ledger.load_primitives()]

    provenance = collect_provenance(REPO_ROOT)
    compile_modes_observed = sorted({str(r.get("compile_mode_actual", "unknown")) for r in results})

    report = {
        "schema_version": "exaforge_verified_report_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_s,
        "git_commit": provenance["git_commit"],
        "provenance": provenance,
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "triton": triton.__version__,
            "cuda": torch.version.cuda,
        },
        "verifier_config": {
            "isolated_subprocess": True,
            "reference_precision": "exact_fp32_tf32_off",
            "baseline_speed_tf32": True,
            "torch_compile_mode_requested": args.compile_mode,
            "torch_compile_modes_observed": compile_modes_observed,
            "l2_flush_mb": 64,
            "ood_tests_per_task": 18,
        },
        "public_reference_sota": {
            "benchmark": "KernelBench-Verified (Public Frontier LLMs)",
            "mean_roofline_pct": 23.5,
            "geomean_speedup_vs_compile": 0.88,
        },
        "hardware_profile": hw.to_dict(),
        "summaries": {
            "all_15": _summarize_group(results),
            "core_5": _summarize_group(core_rows) if core_rows else {},
            "kernelbench_10": kb_summary,
            "kernelbench_l2_6": _summarize_group(kb_l2_rows) if kb_l2_rows else {},
            "kernelbench_l3_4": _summarize_group(kb_l3_rows) if kb_l3_rows else {},
        },
        "milestone_checks": {
            "hito1": hito1_checks,
            "hito2": hito2_checks,
        },
        "primitives_count": len(primitives),
        "primitives": primitives,
        "results": results,
    }

    out_path = args.output.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not args.no_dashboard:
        dash_path = export_dashboard(data_dir=data_dir)
        print(f"\n[reproduce_all] Updated investor dashboard: {dash_path}")

    print("\n" + "=" * 98)
    print(f"VERIFIED AUDIT REPORT WRITTEN: {out_path} ({elapsed_s:.1f}s)")
    print("-" * 98)
    for label, key in [
        ("CORE LLM/MoE (5)", "core_5"),
        ("KERNELBENCH L2 (6)", "kernelbench_l2_6"),
        ("KERNELBENCH L3 (4)", "kernelbench_l3_4"),
        ("KERNELBENCH ALL (10)", "kernelbench_10"),
        ("ALL TASKS (15)", "all_15"),
    ]:
        s = report["summaries"].get(key)
        if not s:
            continue
        print(
            f"  {label:<22} | {s['tasks_passed']:2d}/{s['tasks_total']:2d} PASS | "
            f"Geomean Compile={s['geomean_speedup_vs_compile']:.3f}x | "
            f"Geomean Eager={s['geomean_speedup_vs_eager']:.3f}x | "
            f"Mean Roofline={s['mean_roofline_pct']:.1f}%"
        )
    print("=" * 98)

    all_passed = all(r["passed"] for r in results)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
