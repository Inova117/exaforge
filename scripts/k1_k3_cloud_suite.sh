#!/usr/bin/env bash
# ==============================================================================
# EXAFORGE K1–K3 Cloud Verification Suite (Datacenter A100 / H100 / B200)
#
# Executes all Bar-Raiser Kill Criteria (K1, K2, K3) + max-autotune verification
# in one auditable command with zero silent fallbacks:
#   - Gate 0: Environment setup (vLLM + matching PyTorch/CUDA + torchao + bnb +
#             requests) + hard pre-flight check for `vllm._custom_ops.gptq_marlin_gemm`
#             + full `pytest -v` suite.
#   - K1 + K2: `scripts/benchmark_70b_and_marlin.py`
#              * True Llama-3-8B FFN (N=14336, K=4096)
#              * 100 replays/event x 200 samples, cold-L2 rotating weight pool (>=128MB)
#              * 95% bootstrap CIs on latency, per-shape speedup & geomean speedup
#              * `--require-marlin` hard gate against real vLLM GPTQ-Marlin
#              * `torchao_int4_compile` with `mode="max-autotune-no-cudagraphs"`
#   - K3:      `exaforge/demos/hf_real_llm_benchmark.py`
#              * Real `Qwen/Qwen2.5-7B-Instruct` with fused Triton INT4->FP16 prefill
#              * Exact `--prompt-tokens 512`, `--trials 10`, M=1 (full baselines) & M=4
#              * Checks EXAFORGE CG TTFT <= 1.5x torchao CG TTFT
#   - Optional (`--skip-reproduce-15` to skip):
#              `scripts/reproduce_all.py --compile-mode max-autotune`
#   - Output:  Consolidated `data/k1_k3_verdict_<gpu_slug>.json` with PASS/KILL verdicts
#              and cryptographic `git_commit` + `source_tree_sha256` provenance.
#
# Usage:
#   bash scripts/k1_k3_cloud_suite.sh
#   bash scripts/k1_k3_cloud_suite.sh --skip-reproduce-15
#   bash scripts/k1_k3_cloud_suite.sh --model Qwen/Qwen2.5-1.5B-Instruct --allow-missing-marlin
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

MODEL="Qwen/Qwen2.5-7B-Instruct"
PROMPT_TOKENS=512
TRIALS=10
REPLAYS_PER_EVENT=100
SAMPLES=200
SKIP_REPRODUCE_15=0
ALLOW_MISSING_MARLIN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --prompt-tokens) PROMPT_TOKENS="$2"; shift 2 ;;
        --trials) TRIALS="$2"; shift 2 ;;
        --replays-per-event) REPLAYS_PER_EVENT="$2"; shift 2 ;;
        --samples) SAMPLES="$2"; shift 2 ;;
        --skip-reproduce-15) SKIP_REPRODUCE_15=1; shift ;;
        --allow-missing-marlin) ALLOW_MISSING_MARLIN=1; shift ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

echo "================================================================================"
echo "EXAFORGE K1-K3 CLOUD AUDIT SUITE (MARLIN + IC95 COLD-L2 + PREFILL>=512t)"
echo "================================================================================"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv

GPU_RAW="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | tr '[:upper:]' '[:lower:]')"
GPU_SLUG="$(echo "$GPU_RAW" | sed -E 's/[^a-z0-9]+/_/g; s/^_|_$//g')"

# Preserve git commit provenance via env var (without dirtying git working tree)
if git rev-parse --short HEAD >/dev/null 2>&1; then
    GIT_SHA="$(git rev-parse --short HEAD)"
    export EXAFORGE_GIT_COMMIT="$GIT_SHA"
fi

echo "[1/6] Setting up isolated .venv with ABI-matched vLLM + PyTorch + torchao + bnb..."
if [ ! -d ".venv" ]; then
    if ! python3 -m venv .venv 2>/dev/null; then
        rm -rf .venv
        python3 -m pip install -q virtualenv
        python3 -m virtualenv .venv
    fi
fi
.venv/bin/pip install --upgrade pip --quiet
.venv/bin/pip install --quiet "setuptools>=68,<82" numpy packaging requests psutil pydantic pytest

# Install vLLM WITH its real runtime dependencies first so PyTorch + vLLM C++ ABI match cleanly.
if ! .venv/bin/python -c "import torch, vllm, requests; from vllm import _custom_ops as ops; assert any(hasattr(o, n) for o in (ops, getattr(torch.ops, '_C', None)) if o is not None for n in ('gptq_marlin_gemm', 'marlin_gemm'))" 2>/dev/null; then
    echo "  Installing vLLM (with runtime deps) for official GPTQ-Marlin kernel..."
    if ! .venv/bin/pip install --quiet vllm; then
        if [ "$ALLOW_MISSING_MARLIN" -eq 0 ]; then
            echo "ERROR: vLLM installation failed and --allow-missing-marlin was not set." >&2
            exit 3
        fi
        echo "  WARNING: vLLM install failed; continuing only because --allow-missing-marlin is set."
        .venv/bin/pip install --quiet --index-url https://download.pytorch.org/whl/cu128 torch
    fi
fi

# Do not clobber vLLM's ABI-matched triton if already importable
if ! .venv/bin/python -c "import triton" 2>/dev/null; then
    .venv/bin/pip install --quiet triton
fi
.venv/bin/pip install --quiet nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 cuda-bindings
.venv/bin/pip install --quiet transformers accelerate safetensors huggingface_hub tokenizers
.venv/bin/pip install --quiet --no-deps torchao bitsandbytes || true
.venv/bin/pip install --quiet --no-build-isolation --no-deps -e "$REPO_ROOT"

echo "[2/6] Pre-flight gate: verifying CUDA, requests, torchao, vLLM Marlin op, and unit tests..."
.venv/bin/python - "$ALLOW_MISSING_MARLIN" <<'PYEOF'
import sys
import torch
import requests
import triton

allow_missing = bool(int(sys.argv[1]))
assert torch.cuda.is_available(), "CUDA GPU not available"
print(f"  PyTorch={torch.__version__} Triton={triton.__version__} CUDA={torch.version.cuda} GPU={torch.cuda.get_device_name(0)} requests={requests.__version__}")

try:
    import torchao
    from torchao.quantization import Int4WeightOnlyConfig, quantize_  # noqa: F401
    print(f"  torchao={getattr(torchao, '__version__', 'unknown')} Int4WeightOnlyConfig=OK")
except Exception as exc:
    raise SystemExit(f"PRE-FLIGHT FAIL (K2/K3 torchao gate): {type(exc).__name__}: {exc}")

try:
    import bitsandbytes as bnb
    print(f"  bitsandbytes={getattr(bnb, '__version__', 'unknown')} OK")
except Exception as exc:
    print(f"  WARNING: bitsandbytes unavailable ({exc})")

try:
    import vllm
    from vllm import _custom_ops as ops
    marlin_op_found = next(
        (
            f"{label}.{name}"
            for label, obj in (("vllm._custom_ops", ops), ("torch.ops._C", getattr(torch.ops, "_C", None)))
            if obj is not None
            for name in ("gptq_marlin_gemm", "marlin_gemm")
            if hasattr(obj, name)
        ),
        None,
    )
    assert marlin_op_found is not None, f"No Marlin GEMM op found (marlin attrs: {[x for x in dir(ops) if 'marlin' in x.lower()]})"
    print(f"  vLLM={getattr(vllm, '__version__', 'unknown')} {marlin_op_found}=OK")
except Exception as exc:
    if not allow_missing:
        raise SystemExit(f"PRE-FLIGHT FAIL (K1 Marlin gate): {type(exc).__name__}: {exc}")
    print(f"  WARNING: Marlin unavailable ({exc}), continuing due to --allow-missing-marlin")
PYEOF

OUT_FREEZE="data/pip_freeze_${GPU_SLUG}.txt"
mkdir -p data
.venv/bin/pip freeze > "$OUT_FREEZE"
.venv/bin/python -m pytest -v

OUT_K1_K2="data/marlin_70b_showdown_${GPU_SLUG}.json"
OUT_K3_M1="data/hf_real_llm_k3_m1_${GPU_SLUG}.json"
OUT_K3_M4="data/hf_real_llm_k3_m4_${GPU_SLUG}.json"
OUT_REP15="data/verified_report_max_autotune_${GPU_SLUG}.json"
OUT_VERDICT="data/k1_k3_verdict_${GPU_SLUG}.json"

echo "[3/6] Running K1 + K2: Cold-L2 100-replay x 200-sample Showdown (Marlin + torchao IC95)..."
MARLIN_ARGS=(--require-marlin)
if [ "$ALLOW_MISSING_MARLIN" -eq 1 ]; then
    MARLIN_ARGS=()
fi
.venv/bin/python scripts/benchmark_70b_and_marlin.py \
    --force-hardware \
    --replays-per-event "$REPLAYS_PER_EVENT" \
    --samples "$SAMPLES" \
    --compile-mode max-autotune-no-cudagraphs \
    "${MARLIN_ARGS[@]}" \
    --output "$OUT_K1_K2"

echo "[4/6] Running K3: Real Open-Weight LLM (${MODEL}, prompt=${PROMPT_TOKENS}t, trials=${TRIALS})..."
.venv/bin/python exaforge/demos/hf_real_llm_benchmark.py \
    --model "$MODEL" \
    --prompt-tokens "$PROMPT_TOKENS" \
    --batch-size 1 \
    --max-new-tokens 128 \
    --trials "$TRIALS" \
    --output "$OUT_K3_M1"

.venv/bin/python exaforge/demos/hf_real_llm_benchmark.py \
    --model "$MODEL" \
    --prompt-tokens "$PROMPT_TOKENS" \
    --batch-size 4 \
    --max-new-tokens 128 \
    --trials "$TRIALS" \
    --skip-bnb \
    --skip-torchao \
    --output "$OUT_K3_M4"

if [ "$SKIP_REPRODUCE_15" -eq 0 ]; then
    echo "[5/6] Running 15-Operator Hermetic Audit with torch.compile(mode='max-autotune-best')..."
    .venv/bin/python scripts/reproduce_all.py \
        --compile-mode max-autotune-best \
        --no-dashboard \
        --output "$OUT_REP15"
else
    echo "[5/6] Skipping 15-Operator reproduce_all.py (--skip-reproduce-15 set)."
fi

echo "[6/6] Aggregating consolidated K1-K3 Kill-Criteria Verdict JSON: ${OUT_VERDICT}"
.venv/bin/python - "$OUT_K1_K2" "$OUT_K3_M1" "$OUT_K3_M4" "$OUT_REP15" "$OUT_FREEZE" "$OUT_VERDICT" "$SKIP_REPRODUCE_15" <<'PYEOF'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from exaforge.core.provenance import collect_provenance

k12_path, k3_m1_path, k3_m4_path, rep15_path, freeze_path, out_path, skip_rep = sys.argv[1:8]
k12 = json.loads(Path(k12_path).read_text(encoding="utf-8"))
k3_m1 = json.loads(Path(k3_m1_path).read_text(encoding="utf-8"))
k3_m4 = json.loads(Path(k3_m4_path).read_text(encoding="utf-8"))
rep15 = json.loads(Path(rep15_path).read_text(encoding="utf-8")) if (skip_rep == "0" and Path(rep15_path).exists()) else None

prov = collect_provenance()
k1 = k12["kill_criteria_eval"]["K1_marlin"]
k2 = k12["kill_criteria_eval"]["K2_timing_torchao"]
k3 = k3_m1["kill_criteria_eval"]["K3_prefill"]

verdicts = {"K1_marlin": k1["status"], "K2_timing_torchao": k2["status"], "K3_prefill": k3["status"]}
all_pass = all(v == "PASS" for v in verdicts.values())

summary = {
    "schema_version": "exaforge_k1_k3_verdict_v1",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "git_commit": prov["git_commit"],
    "provenance": prov,
    "gpu_name": k12["hardware_profile"]["device_name"],
    "compute_capability": k12["hardware_profile"]["compute_capability"],
    "overall_k1_k3_pass": all_pass,
    "verdicts": verdicts,
    "K1_marlin": k1,
    "K2_timing_torchao": k2,
    "K3_prefill": k3,
    "m4_decode_tok_per_sec": k3_m4["backends"]["exaforge_int4"]["cudagraph"]["decode_tok_per_sec"],
    "reproduce_15_max_autotune": {
        "compile_modes_observed": rep15["verifier_config"]["torch_compile_modes_observed"],
        "all_15": rep15["summaries"]["all_15"],
        "kernelbench_10": rep15["summaries"]["kernelbench_10"],
    } if rep15 else None,
    "artifacts": {
        "k1_k2_showdown": k12_path,
        "k3_m1_real_llm": k3_m1_path,
        "k3_m4_real_llm": k3_m4_path,
        "reproduce_15_max_autotune": rep15_path if rep15 else None,
        "pip_freeze": freeze_path,
    },
}
Path(out_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("================================================================================")
print(f"CONSOLIDATED K1-K3 VERDICT ({summary['gpu_name']} | git={prov['git_commit']}):")
for k, v in verdicts.items():
    print(f"  {k:<20s}: {v}")
print(f"  OVERALL K1-K3 PASS  : {all_pass}")
print(f"  Saved to            : {out_path}")
print("================================================================================")
PYEOF
