# EXAFORGE — Funding & Ecosystem Applications Pack (Zero-Smoke Verified Draft)

> **STATUS: GRANTS READY (GCP START TIER $2,000 + AWS ACTIVATE FOUNDERS $1,000) — NVIDIA INCEPTION PAUSED/OMITTED (CEO RULE: NO NEW COMPANY INCORPORATION).**  
> **Guardrail:** Zero external submissions or public posts (GitHub / X / Show HN / YC) without explicit CEO approval from Martin.  
> **Canonical Non-Dilutive Grant Pack:** See [`GRANTS_SUBMISSION_PACK.md`](GRANTS_SUBMISSION_PACK.md) for the ready-to-paste submission pack for **Google for Startups Cloud Program (Start Tier $2,000)** and **AWS Activate Founders ($1,000)** (operating under personal RUC `1715063614001`, `martin@zerionstudio.com`, `https://zerionstudio.com/exaforge`).  
> **Positioning (Post P0-3 A100 K1–K3 Audit):** **Verified Zero-Repack INT4 GPU Inference Runtime (CUDA PTX + Triton) & Hermetic Anti-Cheat Kernel Verifier**. `g029_i3` is an **expert-written CUDA PTX kernel verified by EXAFORGE's hermetic harness** (`parent_id=null` in `data/ledger.jsonl:113`, no autonomous lineage); autonomous blind LLM search is an early R&D prototype (`0.8511×` vs `torch.compile`, `1/9` wins on an 8 GB laptop GPU). Zero H100/H200/B200/GB200/FP4 runs exist on disk (strictly roadmap targets).

---

## 1. Active Non-Dilutive GPU Grants (0% Equity · No New Incorporation Required)

### 1.1 Google for Startups Cloud Program — Start Tier (`https://cloud.google.com/startup`)
- **Eligible Tier Today:** **Start Tier ($2,000 USD / 1 yr)** while bootstrapped (Scale AI Track up to $350,000 requires institutional equity funding Pre-Seed–Series A).
- **Audited Technical Summary (100% Traced to `data/a100_k1_k3/` & `data/`):**
  - **A100-SXM4-40GB K3 PASS (`Qwen/Qwen2.5-7B-Instruct`, symmetric `lm_head` excluded in both, 512t prompt, 10 trials, `commit b280269`, `git_dirty: true` Colab `.venv`, `source_tree_sha256` `3278cae8...` verified bit-for-bit):** `119.03 tok/s` `[119.00, 119.06]` vs `torchao 0.18 + CG` (`BF16`, **without `torch.compile`**) `99.06 tok/s` (`1.202×`), `1.648×` vs `bnb NF4 + CG` (`72.23 tok/s`), `1.955×` vs `HF FP16 + CG` (`60.90 tok/s`). 512t TTFT `56.83 ms` vs `torchao` `415.50 ms` (`7.31×` faster, ratio `0.1368×`; FP16 `44.34 ms`); symmetric VRAM `5,463.1 MB` vs `torchao` `5,787.9 MB` (`-324.8 MB`). `M=4` decode `362.53 tok/s` vs FP16 `212.03 tok/s` (`1.710×`, TTFT `157.89 ms` vs `154.18 ms`).
  - **A100-SXM4-40GB K2 PASS / K1 KILL (`g029_i3` expert-written CUDA PTX, `parent_id=null` in `data/ledger.jsonl:113`, 100 replays × 200 interleaved cold-L2 samples, `0` protocol violations):** `1.0487×` `[1.0481, 1.0488]` vs `torch.compile(torchao, mode="max-autotune-no-cudagraphs")`, `1.2377×` vs `tinygemm`, `2.0936×` vs `bnb NF4`, `2.8045×` vs `cuBLAS FP16`, peaking at `1,207.8 GB/s` (`89.64%` RF). Honest **K1 KILL** vs repacked `vLLM 0.34.0` `marlin_gemm`: `0.9034×` `[0.9031, 0.9035]` (`1/7` shapes won at `1.081×` on shape 1 `Qwen2.5-7B QKV`).
  - **15-Operator `max-autotune-best` Audit:** `15/15 PASS`, `1.9979×` geomean vs `max-autotune-best`, `4.1369×` vs eager, `42.82%` mean RF (`KernelBench 10/10`: `1.7028×` compile / `2.6601×` eager).
  - **RTX 5060 Blackwell (`sm_120`, `Qwen2.5-1.5B-Instruct`, 512t, `git_dirty: true` anchored to `14183b7`):** `114.27 tok/s` vs `torchao` (`BF16`, **without `torch.compile`**) `95.18 tok/s` (`1.201×`; `find_multiple(K, 1024)` adds `+24.4%` INT4 bytes explaining `~1.15×`, leaving `~1.05×` kernel+fusion gain; post-load weight-only `memory_allocated` `1,171.7 MB` vs `1,340.0 MB`), 512t TTFT `101.87 ms` (`+7.0%` parity vs FP16 `95.17 ms`, `3.16×` faster than `torchao` `321.88 ms`).
- **Use of Credits:** Extend `scripts/k1_k3_cloud_suite.sh` to GCE H100 (`sm_90a`, roadmap target), close the ~9.7% K1 gap to repacked Marlin without offline repacking, eliminate 8 GB laptop OOMs (`3/12` blind KernelBench tasks), and scale Gemini kernel-search sweeps against `max-autotune-best`.

### 1.2 AWS Activate Founders (`https://aws.amazon.com/activate`, web-verified `2026-12-01`)
- **Eligible Tier Today:** **Founders Tier ($1,000)** (standard Founders credit tier; no new company incorporation required).
- **Use of Credits:** Single-GPU `g5`/`g6e` Spot verification runs (A10G / L40S, after GPU vCPU quota approval), S3 artifact storage, and Bedrock cross-family code auditing.

### 1.3 NVIDIA Inception — PAUSED / OMITTED
- **Status:** Paused/omitted under CEO permanent rule (no new S.A.S. or C-Corp incorporation).

---

## 2. Y Combinator / Institutional Accelerator Draft — OUT OF SCOPE / FROZEN UNDER CEO NO-INCORPORATION RULE

> **STATUS: OUT OF SCOPE / FROZEN UNDER CEO NO-INCORPORATION RULE (2026-12-02).** Y Combinator requires Delaware C-Corp (or equivalent corporate) incorporation upon funding; archived here for reference only while Martin operates under personal RUC `1715063614001`.

- **Describe what your product does in 50 characters or less:**
  > Verified zero-repack INT4 GPU runtime & verifier.
- **What are you building?**
  > EXAFORGE builds a verified, zero-repack quantized INT4 inference runtime (`exaforge.accelerate_hf`, native CUDA PTX via NVRTC + Triton) paired with an isolated anti-cheat GPU kernel verification harness (`exaforge/domains/gpu_kernels/verifier.py`: exact FP32 oracle with TF32 OFF, 64 MB L2 cache flush, 18 OOD checks per operator, cryptographic `source_tree_sha256` provenance). Unlike static vendor libraries that require offline 4D weight repacking or apply costly `find_multiple(K, 1024)` padding, EXAFORGE executes directly on standard row-major `(N, K/2)` weights via a 1-line `StaticCache` CUDA Graph runtime for HuggingFace LLMs.
  >
  > Audited on datacenter `NVIDIA A100-SXM4-40GB` (`commit b280269`, `0` protocol violations): **K2 PASS** (`1.0487×` `[1.0481, 1.0488]` vs `torch.compile(torchao, mode="max-autotune-no-cudagraphs")`, peak `1,207.8 GB/s` / `89.64%` RF), **K3 PASS** (`119.03 tok/s` symmetric `Qwen2.5-7B-Instruct` vs `torchao` `99.06 tok/s` without `torch.compile` in BF16, `56.83 ms` vs `415.50 ms` `torchao` 512t TTFT = `7.31×` faster, `-324.8 MB` less VRAM; `362.53 tok/s` at `M=4`), and **15/15 `max-autotune-best` PASS** (`1.9979×`). We honestly report **K1 KILL** (`0.9034×` vs repacked `vLLM 0.34.0` Marlin, `1/7` shapes won at `1.081×`) and `g029_i3` provenance (`parent_id=null` in `data/ledger.jsonl:113`, expert-written and verified by EXAFORGE).
- **How do or will you make money (`[HIPÓTESIS]`)?**
  > Enterprise inference runtime licensing + verified compute-savings share for high-spend open-weight LLM inference teams, plus hermetic verification / bring-up engagements for new GPU architectures (H100/B200 roadmap FP4/NVFP4 and AMD ROCm).

---

## 3. Public Launch Blueprint (FROZEN — Requires CEO OK)

> **DO NOT POST** on X or Hacker News until Martin gives explicit OK.

### Draft Show HN Title
> `Show HN: EXAFORGE – Zero-repack CUDA PTX INT4 runtime & anti-cheat GPU kernel verifier (audited A100 K1–K3 JSONs)`

### Draft Launch Thread Principles (Zero-Smoke)
1. **Lead with Verifiable Artifacts, Never Hype:** Publish `scripts/audit_docs_vs_json.py`, `scripts/k1_k3_cloud_suite.sh`, `data/a100_k1_k3/`, and exact provenance (`source_tree_sha256` `3278cae8...`).
2. **Radical Technical Honesty:** Lead openly with **K2 PASS (`1.0487×`)**, **K3 PASS (`119.03 tok/s`, `7.31×` faster 512t TTFT vs `torchao` running without `torch.compile` in `BF16`, `-324.8 MB` VRAM vs `torchao`)**, **15/15 `max-autotune-best` (`1.9979×`)**, AND **K1 KILL (`0.9034×` vs repacked vLLM Marlin, `1/7` shapes)**, `g029_i3` provenance (`parent_id=null`), `torchao` K-padding (`+24.4%` on 1.5B), and blind KernelBench R&D (`0.8511×`).
3. **Call to Action:** Invite GPU/compiler engineers to reproduce `pytest -v` and `scripts/k1_k3_cloud_suite.sh` and challenge any number on GitHub.
