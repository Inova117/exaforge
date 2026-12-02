# EXAFORGE — Datacenter A100 / H100 / B200 K1–K3 Validation Runbook

> **Roadmap / Target Execution Runbook (Zero H100/H200/B200/GB200 or vLLM Marlin JSONs on disk yet).**  
> This runbook executes our 1-command anti-cheat Kill-Criteria suite (`scripts/k1_k3_cloud_suite.sh`) on a datacenter NVIDIA **A100 (`sm_80`)**, **H100 (`sm_90a`)**, or **B200 (`sm_100a`)** GPU node to close **K1 (vLLM Marlin)**, **K2 (cold-L2 interleaved `95%` CI)**, and **K3 (symmetric `lm_head` + 512-token prefill on `Qwen/Qwen2.5-7B-Instruct`)**.
>
> *Context from historical A100-40GB sweep (`data/a100/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json`):* `vllm_marlin_int4` was `available: false` (`ModuleNotFoundError: requests`), and EXAFORGE lost to `torchao_int4_compile` on `70B M=1` (`0.947×` Attn, `0.932×` FFN). This runbook resolves both gaps cleanly.

---

## Step 1: Launch a Datacenter GPU VM

- **Target Instances (roadmap targets, not yet benchmarked):**
  - Datacenter H100: `a3-highgpu-1g` (NVIDIA H100 `80 GB`) or A100 (`a2-highgpu-1g` `40 GB` / `a2-ultragpu-1g` `80 GB`) or B200 (`a4-highgpu`).
  - OS Image: Ubuntu 22.04 / 24.04 Deep Learning VM with NVIDIA Driver 550+ / CUDA 12.8 compatible and sufficient root disk for HF model cache (`>= 80 GB`).

---

## Step 2: Clone & Execute `scripts/k1_k3_cloud_suite.sh` (1 Command)

Checkout branch `t3/exaforge-funding-warroom` (private repo; authenticate via SSH key or read-only token):

```bash
git clone -b t3/exaforge-funding-warroom https://github.com/Inova117/exaforge.git
cd exaforge
bash scripts/k1_k3_cloud_suite.sh
```

What the suite runs and produces:
1. **`pytest -v` (`102` unit + anti-cheat + adversarial docs-audit tests).**
2. **K1 (`vllm._custom_ops.gptq_marlin_gemm` head-to-head, `available: false` previously):** 7-shape showdown (`7B`, corrected `Llama-3-8B N=14336`, `70B` `M=1` & `M=4`) via `scripts/benchmark_70b_and_marlin.py` (`g29.run_kernel` production dispatch, `--require-marlin`).
3. **K2 (Cold-L2 Interleaved `95%` CI):** `100` cold-L2 replays × `200` randomized round-robin rounds with physical cold-L2 verification and paired bootstrap `95%` CI against `torch.compile(torchao, mode="max-autotune")`.
4. **K3 (Symmetric `Qwen/Qwen2.5-7B-Instruct` 512-tok Prefill & Decode):** `lm_head` excluded symmetrically on both EXAFORGE and `torchao`, 512 prompt tokens × `10` trials, fused Triton prefill (`Kill Criterion C: TTFT <= 1.50× torchao`; `Kill Criterion B: decode > 1.05× torchao` without CI overlap).
5. **15-Operator Audit (`scripts/reproduce_all.py`):** Re-run with `torch.compile(mode="max-autotune-best")` (`min` of `max-autotune` and `max-autotune-no-cudagraphs` per shape) + cryptographic `source_tree_sha256` provenance.
6. **Consolidated Verdict:** `data/k1_k3_verdict_<gpu_slug>.json` (`PASS` / `KILL` / `INVALID_PROTOCOL`) + `data/pip_freeze_<gpu_slug>.txt`.

---

## Step 3: Post-Run Audit Gate (Before Any External Publication)

1. Pull the generated JSONs from `data/` into the worktree and commit them.
2. Update `REPORT_V2.md`, `README.md`, `INVESTOR_MEMO.md`, and `GRANTS_SUBMISSION_PACK.md` strictly from those audited JSONs.
3. Run `python3 -I scripts/audit_docs_vs_json.py` (all root `*.md` PASS, exit `0`) and pass Bar Raiser Keeper Test (`claude-opus-5-5`).
4. Only after explicit CEO approval from Martin, proceed to external grant submission or public launch.
