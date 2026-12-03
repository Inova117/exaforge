# EXAFORGE — Datacenter A100 (Completed) / H100 / B200 (Roadmap) K1–K3 Validation Runbook

> **Execution Status (2026-12-02):** **A100-SXM4-40GB P0-3 COMPLETED** (`commit b280269`, `source_tree_sha256` `3278cae8...`, `0` protocol violations, 6 artifacts committed under `data/a100_k1_k3/`): **K2 PASS** (`1.0487×` `[1.0481, 1.0488]` vs `torch.compile(torchao, mode="max-autotune-no-cudagraphs")`, peak `1,207.8 GB/s` / `89.64%` RF), **K3 PASS** (`119.03 tok/s` symmetric `Qwen2.5-7B-Instruct` vs `torchao` `99.06 tok/s` without `torch.compile` in BF16, 512t TTFT `56.83 ms` vs `415.50 ms` = `7.31×` faster, VRAM `5,463.1 MB` vs `5,787.9 MB`, `M=4` `362.53 tok/s`), **15/15 `max-autotune-best` PASS** (`1.9979×`), and **honest K1 KILL** (`0.9034×` `[0.9031, 0.9035]` vs real `vLLM 0.34.0` `marlin_gemm`, `1/7` shapes won at `1.081×`).  
> **Roadmap Targets (Zero H100/H200/B200/GB200/FP4 JSONs on disk yet):** This runbook remains the 1-command reproduction guide for A100 and the target bring-up runbook for NVIDIA **H100 (`sm_90a`)** and **B200 (`sm_100a`)**.

---

## Step 1: Launch a Datacenter GPU VM

- **Completed Silicon:** `NVIDIA A100-SXM4-40GB` (`sm_80`, results in `data/a100_k1_k3/`).
- **Target Instances (roadmap targets, not yet benchmarked):**
  - Datacenter H100: `a3-highgpu-1g` (NVIDIA H100 `80 GB`) or A100 (`a2-highgpu-1g` `40 GB` / `a2-ultragpu-1g` `80 GB`) or B200 (`a4-highgpu`).
  - OS Image: Ubuntu 22.04 / 24.04 Deep Learning VM with NVIDIA Driver 550+ / CUDA 12.8+ compatible and sufficient root disk for HF model cache (`>= 80 GB`).

---

## Step 2: Clone & Execute `scripts/k1_k3_cloud_suite.sh` (1 Command)

```bash
git clone https://github.com/Inova117/exaforge.git
cd exaforge
bash scripts/k1_k3_cloud_suite.sh
```

What the suite runs and produces:
1. **`pytest -v` (unit + anti-cheat + adversarial docs-audit tests).**
2. **K1 (`vllm._custom_ops.gptq_marlin_gemm` head-to-head):** 7-shape showdown (`7B`, `Llama-3-8B N=14336`, `70B` `M=1` & `M=4`) via `scripts/benchmark_70b_and_marlin.py` (`g29.run_kernel` production dispatch, `--require-marlin`). On A100-40GB: **K1 KILL** (`0.9034×`, `1/7` shapes won at `1.081×`).
3. **K2 (Cold-L2 Interleaved `95%` CI):** `100` cold-L2 replays × `200` randomized round-robin rounds with physical cold-L2 verification (`128 MB` eviction vs `40 MB` L2) and paired bootstrap `95%` CI against `torch.compile(torchao, mode="max-autotune-no-cudagraphs")`. On A100-40GB: **K2 PASS** (`1.0487×` `[1.0481, 1.0488]`, peak `1,207.8 GB/s` / `89.64%` RF).
4. **K3 (Symmetric `Qwen/Qwen2.5-7B-Instruct` 512-tok Prefill & Decode):** `lm_head` excluded symmetrically on both EXAFORGE and `torchao`, 512 prompt tokens × `10` trials, fused Triton prefill (`Kill Criterion C: TTFT <= 1.50× torchao`). On A100-40GB: **K3 PASS** (`56.83 ms` vs `torchao` `415.50 ms`, `119.03 tok/s` vs `99.06 tok/s`, `M=4` `362.53 tok/s`).
5. **15-Operator Audit (`scripts/reproduce_all.py`):** Runs with `torch.compile(mode="max-autotune-best")` + cryptographic `source_tree_sha256` provenance. On A100-40GB: **`15/15 PASS`** (`1.9979×` compile / `4.1369×` eager).
6. **Consolidated Verdict:** `data/k1_k3_verdict_<gpu_slug>.json` (`PASS` / `KILL` / `INVALID_PROTOCOL`) + `data/pip_freeze_<gpu_slug>.txt`.

---

## Step 3: Post-Run Audit Gate (Before Any External Publication)

1. Pull the generated JSONs from `data/` into the worktree and commit them (e.g., `data/a100_k1_k3/`).
2. Update `REPORT_V2.md`, `README.md`, `INVESTOR_MEMO.md`, and `GRANTS_SUBMISSION_PACK.md` strictly from those audited JSONs.
3. Run `python3 -I scripts/audit_docs_vs_json.py` (all 9 root `*.md` PASS, exit `0`) and pass Bar Raiser Keeper Test (`claude-opus-5-5`).
4. Only after explicit CEO approval from Martin, proceed to external grant submission or public launch.
