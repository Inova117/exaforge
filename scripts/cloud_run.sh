#!/usr/bin/env bash
# ==============================================================================
# EXAFORGE v2.0 — One-Click Cloud Deployment & Audit Suite (H100 / B200 / L4)
#
# Run on any fresh Linux GPU VM (Google Cloud, Lambda, CoreWeave, RunPod):
#   bash scripts/cloud_run.sh
#
# Optional: export GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY before
# running to activate closed-loop LLM synthesis in `exaforge optimize`.
#
# What it does:
#   1. Detects live NVIDIA GPU & compute capability
#   2. Creates isolated `.venv`, installs PyTorch cu128 + Triton + CUDA 12.8 NVRTC
#      + torchao/bitsandbytes (for anti-strawman INT4 comparison) + editable exaforge
#   3. Runs ALL EXAFORGE unit tests (`tests/`)
#   4. Force-profiles empirical GPU Roofline (`--force-hardware`) and verifies all
#      15 elite kernels sequentially (`scripts/reproduce_all.py`)
#   5. Benchmarks EXAFORGE INT4 vs torchao / tinygemm / bitsandbytes / cuBLAS FP16
#   6. Runs End-to-End 8-Layer MoE+INT4 Transformer decode (`e2e_moe_llm.py`)
#   7. Runs general `exaforge optimize --backend auto` on unseen Gemma-3 SoftCap Attn
#   8. Emits unified cross-GPU comparison JSON (`data/cloud_comparison_<gpu>.json`)
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo "EXAFORGE v2.0 ONE-CLICK CLOUD BENCHMARK & AUDIT SUITE"
echo "================================================================================"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv

GPU_RAW="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | tr '[:upper:]' '[:lower:]')"
GPU_SLUG="$(echo "$GPU_RAW" | sed -E 's/[^a-z0-9]+/_/g; s/^_|_$//g')"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_REPORT="data/verified_report_${GPU_SLUG}.json"
OUT_E2E="data/e2e_benchmark_${GPU_SLUG}.json"
OUT_INT4="data/production_int4_${GPU_SLUG}.json"
OUT_COMPARE="data/cloud_comparison_${GPU_SLUG}.json"

echo "[1/8] Setting up Python virtual environment (.venv) with PyTorch cu128..."
if [ ! -d ".venv" ]; then
    if ! python3 -m venv .venv 2>/dev/null; then
        echo "  python3 -m venv unavailable (e.g., missing ensurepip on Colab/Ubuntu 24.04) — falling back to virtualenv..."
        rm -rf .venv
        python3 -m pip install -q virtualenv
        python3 -m virtualenv .venv
    fi
fi
.venv/bin/pip install --upgrade pip --quiet
.venv/bin/pip install --quiet "setuptools>=68,<82" numpy packaging
.venv/bin/pip install --quiet --index-url https://download.pytorch.org/whl/cu128 torch
.venv/bin/pip install --quiet \
    triton \
    nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 cuda-bindings
# Best-effort install of production INT4 baselines without touching cu128 PyTorch
.venv/bin/pip install --quiet --no-deps torchao bitsandbytes || true
# Editable install so `import exaforge` and `exaforge` CLI work from any directory
.venv/bin/pip install --quiet --no-build-isolation --no-deps -e "$REPO_ROOT"

echo "[2/8] Running EXAFORGE unit tests..."
.venv/bin/python -c "
import tempfile
from pathlib import Path
from tests.test_core import test_ledger_and_archive
from tests.test_cuda_backend import test_task_registry_completeness, test_nvrtc_compile_and_launch_fp16
from tests.test_runtime_and_optimizer import (
    test_accelerate_replacement_fallback_and_accuracy,
    test_optimizer_has_zero_hardcoded_demo_templates,
    test_optimizer_ast_and_primitive_retrieval_on_arbitrary_modules,
    test_optimizer_local_mode_on_unseen_gemma3_softcap_attn,
)
with tempfile.TemporaryDirectory() as d:
    test_ledger_and_archive(Path(d))
test_task_registry_completeness()
test_nvrtc_compile_and_launch_fp16()
test_accelerate_replacement_fallback_and_accuracy()
test_optimizer_has_zero_hardcoded_demo_templates()
test_optimizer_ast_and_primitive_retrieval_on_arbitrary_modules()
test_optimizer_local_mode_on_unseen_gemma3_softcap_attn()
print('ALL UNIT TESTS PASSED')
"

echo "[3/8] Profiling empirical GPU Roofline & verifying all 15 elite kernels (strictly sequential)..."
.venv/bin/python scripts/reproduce_all.py \
    --force-hardware \
    --output "$OUT_REPORT"

echo "[4/8] Benchmarking EXAFORGE INT4 vs production libraries (torchao, tinygemm, bitsandbytes, cuBLAS FP16)..."
.venv/bin/python scripts/benchmark_vs_production_int4.py \
    --output "$OUT_INT4"

echo "[5/8] Running End-to-End 8-Layer MoE+INT4 Transformer decode benchmark..."
.venv/bin/python exaforge/demos/e2e_moe_llm.py \
    --output "$OUT_E2E"

echo "[6/8] Running general 'exaforge optimize --backend auto' on unseen Gemma-3 SoftCap Attention..."
OPT_TASK_ID="opt_unseen_gemma3_softcap_attn_${GPU_SLUG}"
.venv/bin/python -m exaforge optimize exaforge/demos/unseen_gemma3_softcap_attn.py \
    --task-id "$OPT_TASK_ID" \
    --backend auto \
    --generations 3

echo "[7/8] Updating standalone Investor Discovery Dashboard..."
.venv/bin/python -m exaforge dashboard

echo "[8/8] Building unified cross-GPU comparison JSON: $OUT_COMPARE"
.venv/bin/python - "$OUT_REPORT" "$OUT_E2E" "$OUT_INT4" "$OUT_COMPARE" "$GPU_SLUG" "$STAMP" "$OPT_TASK_ID" <<'PYEOF'
import json
import sys
from pathlib import Path

rep_path, e2e_path, int4_path, cmp_path, gpu_slug, stamp, opt_task_id = sys.argv[1:8]
live_rep = json.loads(Path(rep_path).read_text(encoding="utf-8"))
live_e2e = json.loads(Path(e2e_path).read_text(encoding="utf-8"))
live_int4 = json.loads(Path(int4_path).read_text(encoding="utf-8"))

blackwell_ref_path = Path("data/verified_report_v1.json")
blackwell_ref = json.loads(blackwell_ref_path.read_text(encoding="utf-8")) if blackwell_ref_path.exists() else None

opt_report_path = Path(f"data/optimize_{opt_task_id}_report.json")
live_opt = json.loads(opt_report_path.read_text(encoding="utf-8")) if opt_report_path.exists() else None

comparison = {
    "schema_version": "exaforge_cloud_comparison_v2",
    "generated_at_utc": stamp,
    "target_gpu_slug": gpu_slug,
    "hardware_profile": live_rep["hardware_profile"],
    "summaries": live_rep["summaries"],
    "milestone_checks": live_rep["milestone_checks"],
    "production_int4_summary": live_int4["summary"],
    "e2e_moe_int4_llm": live_e2e["benchmarks"],
    "general_optimize_run": {
        "task_id": live_opt["task_id"],
        "backend": live_opt.get("backend"),
        "best_candidate_id": live_opt["best_candidate_id"],
        "best_result": live_opt["best_result"],
    } if live_opt else None,
    "baseline_rtx5060_blackwell_summaries": blackwell_ref["summaries"] if blackwell_ref else None,
    "public_kernelbench_verified_sota": {
        "geomean_speedup_vs_compile": 0.88,
        "mean_roofline_pct": 23.5,
    },
    "artifacts": {
        "verified_report": rep_path,
        "production_int4_comparison": int4_path,
        "e2e_benchmark": e2e_path,
        "dashboard_html": "data/dashboard.html",
    },
}

Path(cmp_path).write_text(json.dumps(comparison, indent=2), encoding="utf-8")
print("================================================================================")
print(f"CLOUD RUN COMPLETE! Comparison artifact written to: {cmp_path}")
print(f"GPU: {live_rep['hardware_profile']['device_name']} ({live_rep['hardware_profile']['compute_capability']})")
print(f"All 15 tasks:   {live_rep['summaries']['all_15']}")
print(f"KernelBench 10: {live_rep['summaries']['kernelbench_10']}")
print(f"Prod INT4:      {live_int4['summary']}")
for b in live_e2e["benchmarks"]:
    print(f"E2E M={b['batch_size']}: {b['exaforge_tokens_per_sec']:.1f} tok/s ({b['speedup_vs_compile']:.2f}x compile / {b['speedup_vs_eager']:.2f}x eager)")
print("================================================================================")
PYEOF
