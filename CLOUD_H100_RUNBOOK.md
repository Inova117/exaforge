# EXAFORGE — 10-Minute Google Cloud H100 / B200 / L4 Validation Runbook

This runbook produces the **Cross-Silicon Datacenter Proof** (`data/cloud_comparison_<gpu>.json`) comparing your Blackwell RTX 5060 baseline directly against a datacenter NVIDIA **H100 (`sm_90a`)**, **B200 (`sm_100a`)**, or **L4 (`sm_89`)** GPU using your Google Cloud compute credits.

---

## Step 1: Launch a GPU VM in Google Cloud Console
- **Recommended Machine:**
  - **Best for mega-funding prestige:** `a3-highgpu-1g` (1× NVIDIA **H100 80GB**) or `a4-highgpu` (**B200**)
  - **Fastest / easiest quota if H100 needs approval:** `g2-standard-8` (1× NVIDIA **L4 24GB**) — still gives true datacenter Ada Lovelace (`sm_89`) vs Blackwell (`sm_120`) cross-architecture proof!
- **Boot Disk / OS:** Deep Learning VM Linux (Ubuntu 22.04 / 24.04 with NVIDIA Driver 550+ / CUDA 12.8 compatible), `100 GB` disk.

---

## Step 2: Clone & Run in 1 Command (SSH inside the GCP VM)

Authenticate GitHub (since the repo is currently private) or use a read-only personal access token / SSH key:

### Option A — Recommended First: K1–K3 Kill-Criteria Audit Suite (Marlin + Cold-L2 IC95 + Prefill >=512t + `max-autotune`)
```bash
git clone https://github.com/Inova117/exaforge.git
cd exaforge
bash scripts/k1_k3_cloud_suite.sh
```
Produces:
- `data/k1_k3_verdict_<gpu_slug>.json` — Consolidated `PASS` / `KILL` / `INVALID_PROTOCOL` verdict for **K1** (real `vllm._custom_ops.gptq_marlin_gemm`, `>=4/7` unrounded wins), **K2** (`100` cold-L2 replays/event × `200` randomized interleaved rounds, paired bootstrap 95% CI vs `torchao_int4_compile` `>=1.03×` & `CI95_low > 1.0`), and **K3** (`Qwen/Qwen2.5-7B-Instruct` fused Triton prefill at `512` prompt tokens, `10` trials, symmetric `lm_head` exclusion, `TTFT <= 1.5× torchao`) + cryptographic `git_commit` / `source_tree_sha256` (including `data/generated/`) + `data/pip_freeze_<gpu_slug>.txt`.
- `data/marlin_70b_showdown_<gpu_slug>.json` — True Llama-3-8B (`N=14336`) + 7B/70B interleaved cold-L2 statistical showdown (`g29.run_kernel` production dispatch).
- `data/hf_real_llm_k3_m1_<gpu_slug>.json` & `data/hf_real_llm_k3_m4_<gpu_slug>.json` — Multi-trial 512-token real LLM benchmarks.
- `data/verified_report_max_autotune_<gpu_slug>.json` — 15-operator audit under `torch.compile(mode="max-autotune-best")` (`min` of `max-autotune` and `max-autotune-no-cudagraphs` per shape).

### Option B — Full Legacy Cloud Comparison Suite
```bash
bash scripts/cloud_run.sh
```

*(If you also want to test live LLM-driven zero-touch evolution on `unseen_gemma3_softcap_attn.py` during the cloud run, export `GEMINI_API_KEY="your-key"` before running `bash scripts/cloud_run.sh`!)*

---

## Step 3: Pull the Audited Cross-Silicon Artifacts Back Locally

When `cloud_run.sh` finishes (~8–12 minutes), copy back the generated files from `data/`:
- `data/cloud_comparison_<gpu_slug>.json`
- `data/verified_report_<gpu_slug>.json`
- `data/production_int4_comparison_<gpu_slug>.json`
- `data/e2e_benchmark_<gpu_slug>.json`
- `data/dashboard.html`

Then bring them back into this conversation—we will:
1. Audit every single H100/B200/L4 number side-by-side against Blackwell `sm_120`.
2. Fill the `[H100/B200]` numbers into `INVESTOR_MEMO.md`, `APPLICATIONS_PACK.md`, and `README.md`.
3. Flip `Inova117/exaforge` from **private → public** and launch!
