#!/usr/bin/env bash
# ==============================================================================
# EXAFORGE Phase 1 — Datacenter SOTA Sweep (A100 / H100 / B200)
#   1. Installs isolated `.venv` + PyTorch cu128 + Triton + NVRTC + torchao + bnb
#   2. Best-effort builds official IST-DASLab/marlin via local nvcc for head-to-head
#   3. Runs `scripts/sweep_datacenter_int4.py --force-hardware` (Eager + CUDA-Graph Pure Silicon)
#   4. Runs `exaforge/demos/e2e_moe_llm.py` (Eager vs Compile vs Compile-CG vs EXAFORGE vs EXAFORGE+CG)
#   5. Bundles all audited JSONs + logs into `/content/datacenter_phase1_results.zip` (if /content exists)
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

echo "================================================================================"
echo "EXAFORGE PHASE 1: DATACENTER INT4 SOTA SWEEP (vs Marlin, tinygemm, torchao, bnb)"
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
.venv/bin/pip install --quiet "setuptools>=68,<82" numpy packaging wheel ninja
.venv/bin/pip install --quiet --index-url https://download.pytorch.org/whl/cu128 torch
.venv/bin/pip install --quiet triton nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 cuda-bindings
.venv/bin/pip install --quiet --no-deps torchao bitsandbytes || true
.venv/bin/pip install --quiet --no-build-isolation --no-deps -e "$REPO_ROOT"

echo "[2/5] Best-effort build of official IST-DASLab/marlin (for real SOTA comparison)..."
if command -v nvcc >/dev/null 2>&1; then
    if ! .venv/bin/python -c "import marlin" 2>/dev/null; then
        rm -rf /tmp/marlin_src
        if git clone --depth 1 https://github.com/IST-DASLab/marlin.git /tmp/marlin_src; then
            (cd /tmp/marlin_src && TORCH_CUDA_ARCH_LIST="8.0;8.9;9.0" "$REPO_ROOT/.venv/bin/pip" install --no-build-isolation --no-deps . || true)
        fi
    fi
else
    echo "  nvcc not found — skipping Marlin source build."
fi

echo "[3/5] Running Datacenter INT4 SOTA Sweep (24 EXAFORGE kernels vs Marlin / tinygemm / torchao / bnb / cuBLAS)..."
.venv/bin/python scripts/sweep_datacenter_int4.py \
    --force-hardware \
    --output "data/datacenter_int4_sweep_${GPU_SLUG}.json"

echo "[4/5] Running E2E 8-Layer MoE+INT4 Decoder (including CUDA Graphs vs torch.compile reduce-overhead)..."
.venv/bin/python exaforge/demos/e2e_moe_llm.py \
    --output "data/e2e_cg_${GPU_SLUG}.json"

echo "[5/5] Packaging audited datacenter results..."
if [ -d "/content" ]; then
    zip -j /content/datacenter_phase1_results.zip \
        "data/datacenter_int4_sweep_${GPU_SLUG}.json" \
        "data/e2e_cg_${GPU_SLUG}.json" \
        data/hardware_profile.json \
        /content/phase1_run.log 2>/dev/null || true
    ls -lh /content/datacenter_phase1_results.zip || true
fi
echo "================================================================================"
echo "PHASE 1 DATACENTER SWEEP COMPLETE!"
echo "================================================================================"
