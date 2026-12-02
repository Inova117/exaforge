#!/usr/bin/env bash
# ==============================================================================
# EXAFORGE Phase 2 — Real Open-Weight LLM (Qwen2.5-7B-Instruct) & 70B/Marlin Showdown
#   1. Sets up isolated `.venv` with PyTorch cu128 + transformers + accelerate + torchao + bnb
#   2. Best-effort installs prebuilt `vllm` (for official `vllm._custom_ops.gptq_marlin_gemm`)
#   3. Runs `scripts/benchmark_70b_and_marlin.py` (7B/8B/70B pure-silicon CUDA Graph showdown vs Marlin/tinygemm/torchao/cuBLAS)
#   4. Runs `exaforge/demos/hf_real_llm_benchmark.py --model Qwen/Qwen2.5-7B-Instruct` (real weights, PPL, text, tok/s)
#   5. Bundles audited JSONs + log into `/content/datacenter_phase2_results.zip`
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo "EXAFORGE PHASE 2: REAL QWEN2.5-7B-INSTRUCT + 70B / vLLM MARLIN SHOWDOWN"
echo "================================================================================"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv

GPU_RAW="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | tr '[:upper:]' '[:lower:]')"
GPU_SLUG="$(echo "$GPU_RAW" | sed -E 's/[^a-z0-9]+/_/g; s/^_|_$//g')"

echo "[1/5] Setting up .venv..."
if [ ! -d ".venv" ]; then
    if ! python3 -m venv .venv 2>/dev/null; then
        rm -rf .venv
        python3 -m pip install -q virtualenv
        python3 -m virtualenv .venv
    fi
fi
.venv/bin/pip install --upgrade pip --quiet
.venv/bin/pip install --quiet "setuptools>=68,<82" numpy packaging
.venv/bin/pip install --quiet --index-url https://download.pytorch.org/whl/cu128 torch
.venv/bin/pip install --quiet triton nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 cuda-bindings
.venv/bin/pip install --quiet transformers accelerate safetensors huggingface_hub tokenizers requests psutil pydantic
.venv/bin/pip install --quiet --no-deps torchao bitsandbytes || true
.venv/bin/pip install --quiet --no-build-isolation --no-deps -e "$REPO_ROOT"

echo "[2/5] Installing vLLM with runtime deps (for official GPTQ-Marlin kernel; never --no-deps)..."
if ! .venv/bin/python -c "import vllm, requests; from vllm import _custom_ops as ops; assert hasattr(ops, 'gptq_marlin_gemm')" 2>/dev/null; then
    .venv/bin/pip install --quiet vllm || true
fi

echo "[3/5] Running 7B/8B/70B Pure-Silicon Showdown (K1+K2: 100 replays x 200 interleaved rounds, cold-L2, IC95)..."
.venv/bin/python scripts/benchmark_70b_and_marlin.py \
    --force-hardware \
    --replays-per-event 100 \
    --samples 200 \
    --compile-mode max-autotune-no-cudagraphs \
    --require-marlin \
    --output "data/marlin_70b_showdown_${GPU_SLUG}.json"

echo "[4/5] Running REAL Open-Weight HuggingFace LLM Benchmark (K3: Qwen/Qwen2.5-7B-Instruct, 512t prompt, 10 trials, M=1 & M=4)..."
.venv/bin/python exaforge/demos/hf_real_llm_benchmark.py \
    --model Qwen/Qwen2.5-7B-Instruct \
    --prompt-tokens 512 \
    --trials 10 \
    --batch-size 1 \
    --max-new-tokens 128 \
    --output "data/hf_real_llm_qwen25_7b_m1_${GPU_SLUG}.json"

.venv/bin/python exaforge/demos/hf_real_llm_benchmark.py \
    --model Qwen/Qwen2.5-7B-Instruct \
    --prompt-tokens 512 \
    --trials 10 \
    --batch-size 4 \
    --max-new-tokens 128 \
    --skip-bnb \
    --skip-torchao \
    --output "data/hf_real_llm_qwen25_7b_m4_${GPU_SLUG}.json"

echo "[5/5] Packaging audited Phase 2 datacenter results..."
if [ -d "/content" ]; then
    zip -j /content/datacenter_phase2_results.zip \
        "data/marlin_70b_showdown_${GPU_SLUG}.json" \
        "data/hf_real_llm_qwen25_7b_m1_${GPU_SLUG}.json" \
        "data/hf_real_llm_qwen25_7b_m4_${GPU_SLUG}.json" \
        data/hardware_profile.json \
        /content/phase2_run.log 2>/dev/null || true
    ls -lh /content/datacenter_phase2_results.zip || true
fi
echo "================================================================================"
echo "PHASE 2 REAL LLM & 70B/MARLIN SHOWDOWN COMPLETE!"
echo "================================================================================"
