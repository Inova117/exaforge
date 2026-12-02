# EXAFORGE — Funding & Ecosystem Applications Pack (Zero-Smoke Verified Draft)

> **STATUS: DRAFT — FROZEN UNTIL P0-1 (`6/6` DOCS PASS) + LEGAL/DOMAIN CHECKLIST + DATACENTER K1–K3.**  
> **Guardrail:** Zero external submissions or public posts (GitHub / X / Show HN / YC) without explicit CEO approval from Martin.  
> **Canonical Non-Dilutive Grant Pack:** See [`GRANTS_SUBMISSION_PACK.md`](GRANTS_SUBMISSION_PACK.md) for the full web-verified eligibility matrix and submission checklist for **NVIDIA Inception**, **Google for Startups Cloud Program (Start Tier)**, and **AWS Activate Founders**.  
> **Positioning (War-Room 2026-12-02 + CEO OK Decision #1):** **Verified Zero-Repack INT4 GPU Inference Runtime (CUDA PTX + Triton) & Hermetic Anti-Cheat Kernel Verifier**. `g029_i3` is an **expert-written CUDA PTX kernel verified by EXAFORGE's hermetic harness** (`parent_id=null` in `data/ledger.jsonl:113`, no autonomous lineage); autonomous blind LLM search is an early R&D prototype (`0.8511×` vs `torch.compile`, `1/9` wins on an 8 GB laptop GPU).

---

## 1. Non-Dilutive GPU Grants (0% Equity — Submit First After CEO Gate)

### 1.1 NVIDIA Inception (`https://www.nvidia.com/en-us/startups/`)
- **One-Line Pitch (133 chars):**
  > Verified zero-repack CUDA PTX & Triton INT4 inference runtime and hermetic anti-cheat kernel verifier for open-weight LLMs on NVIDIA.
- **Technical Summary (100% Traced to `data/` & `data/a100/`):**
  - **Symmetric `Qwen/Qwen2.5-1.5B-Instruct` on RTX 5060 Blackwell (`data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json`, `lm_head` excluded on both sides, 512-tok prompt, 10 trials, `git_dirty: true` pre-commit anchored to commit `14183b7`):** `114.27 tok/s` (`95%` CI `[114.13, 114.44]`) vs `torchao 0.18 INT4 + CG` (`BF16`, **without `torch.compile`**) `95.18 tok/s` (`1.201×`; `torchao` `find_multiple(K, 1024)` adds `+24.4%` INT4 bytes explaining `~1.15×`, leaving `~1.05×` kernel+fusion gain; post-load weight-only `memory_allocated` VRAM `1,171.7 MB` vs `1,340.0 MB`), `1.361×` vs `bnb NF4 + CG` (`83.97 tok/s`), `2.111×` vs `HF FP16 + CG` (`54.12 tok/s`). 512-tok TTFT: `101.87 ms` (`+7.0%` parity vs FP16 `95.17 ms`; `3.16×` vs `torchao` tinygemm `321.88 ms`). ~150-token PPL `45.338` (`ΔPPL +6.28` vs FP16 `39.0585`).
  - **Historical `Qwen/Qwen2.5-7B-Instruct` on Datacenter `A100-SXM4-40GB` (commit `69ae2e3`):** `140.8 tok/s` (`M=1`, `7.102 ms` TPOT) = `1.182×` vs `torchao INT4 + CG` (`119.1 tok/s`), `1.680×` vs `bnb NF4 + CG` (`83.83 tok/s`), `2.106×` vs `HF FP16 + CG` (`66.86 tok/s`), `5.384×` vs `HF FP16 Eager`; `M=4` `536.51 tok/s` (`2.066×` vs `HF FP16 + CG`, FP16-only). *Mandatory caveats:* historical `lm_head` asymmetry (`torchao` quantized `lm_head`, EXAFORGE did not), VRAM `5,470.1 MB` vs `5,075.0 MB` `torchao` (`+395.1 MB`), A100 TTFT `221.03 ms` M=1 / `238.93 ms` M=4 (`3.86×` slower than `torchao` `57.23 ms`), and ~150-token small-sample PPL noise (`26.749` vs FP16 `27.3892`; logit cosine `0.9411` vs `torchao` `0.9395`).
  - **Expert-Written CUDA PTX INT4 GEMV (`g029_i3`, `parent_id=null` in `data/ledger.jsonl:113`, verified by EXAFORGE, zero offline 4D repacking):** `1.351×` vs Meta `aten::tinygemm` on `A100-80GB` (`597.86 GB/s` mean graph BW, `36.05%` RF); `1.261×` across 7 shapes on `A100-40GB` peaking at `954.26 GB/s` (`70.81%` RF on `Llama-3-70B FFN M=4`, while trailing `torchao_int4_compile` on `70B M=1` at `0.947×` Attn / `0.932×` FFN; `vllm_marlin_int4` `available: false` pending K1); `1.281×` vs `tinygemm` on RTX 5060 (`256.28 GB/s`, `77.42%` RF).
  - **Hermetic 15-Operator Audit & Blind KernelBench Prototype:** `15/15 PASS` on `A100-80GB` (`2.2519×` vs `torch.compile(mode="default")`, `3.8265×` vs eager, `37.65%` mean RF); early blind `ScalingIntelligence/KernelBench` run on 8 GB RTX 5060 reached `8/9` executable pass (`88.9%`), `1.0273×` vs eager, `0.8511×` vs `torch.compile` (`1/9` beating compile at `1.258×` on L3 `1_MLP`, `11.42%` mean RF).

### 1.2 Google for Startups Cloud Program (`https://cloud.google.com/startup`)
- **Eligible Tier Today:** **Start Tier ($2,000 USD / 1 yr)** while bootstrapped (Scale AI Track up to $350,000 requires verifiable institutional equity funding Pre-Seed–Series A).
- **Use of Credits:** Execute `scripts/k1_k3_cloud_suite.sh` on GCE A100/H100 nodes (vLLM Marlin K1, 100-replay cold-L2 95% CI K2, symmetric 7B 512-tok K3, `torch.compile(mode="max-autotune")`), eliminate 8 GB laptop OOMs (`3/12` blind KernelBench tasks), and run frontier Gemini kernel-search sweeps.

### 1.3 AWS Activate (`https://aws.amazon.com/activate`)
- **Eligible Tier Today:** **Founders Tier ($1,000 starting, up to $5,000)**; upgradeable later to Portfolio via Provider Org ID.
- **Use of Credits:** Single-GPU `g5`/`g6e` Spot verification runs (A10G / L40S, after GPU vCPU quota approval), S3 artifact storage, and Bedrock cross-family code auditing.

---

## 2. Y Combinator Application Draft (Deep-Tech / AI Infrastructure Track — Frozen Until Datacenter K1–K3)

- **Describe what your company does in 50 characters or less:**
  > Verified zero-repack INT4 GPU runtime & verifier.
- **What is your company going to make?**
  > EXAFORGE builds a verified, zero-repack quantized INT4 inference runtime (`exaforge.accelerate_hf`, native CUDA PTX via NVRTC + Triton) paired with an isolated anti-cheat GPU kernel verification harness (`exaforge/domains/gpu_kernels/verifier.py`: exact FP32 oracle with TF32 OFF, 64 MB L2 cache flush, 18 OOD checks per operator, cryptographic `source_tree_sha256` provenance). Unlike static vendor libraries that require offline 4D weight repacking or apply costly `find_multiple(K, 1024)` padding (`+24.4%` INT4 bytes on `Qwen2.5-1.5B`), EXAFORGE executes directly on row-major `(N, K/2)` weights and exposes a 1-line `StaticCache` CUDA Graph runtime for HuggingFace LLMs.
  >
  > Audited benchmarks across RTX 5060 Blackwell (`sm_120`) and Datacenter A100 (`sm_80`) are 100% traced to JSON artifacts via `scripts/audit_docs_vs_json.py`, including our symmetric `lm_head` + 512-tok RTX 5060 benchmark (`114.27 tok/s` vs `torchao` `95.18 tok/s` without `torch.compile`, `101.87 ms` TTFT = `+7.0%` parity vs FP16 `95.17 ms` and `3.16×` faster than `torchao` `321.88 ms`) and expert-written PTX INT4 GEMV (`g029_i3`, `parent_id=null` in `data/ledger.jsonl:113`, `1.351×` vs Meta `tinygemm` on A100-80GB). Next milestone (prior to public launch): closing datacenter K1 (vLLM Marlin), K2 (100-replay interleaved cold-L2 95% CI), and K3 (symmetric 7B 512-tok) on A100/H100.
- **How do or will you make money (`[HIPÓTESIS]`)?**
  > Enterprise inference runtime licensing + verified compute-savings share for high-spend open-weight LLM inference teams, plus hermetic verification / bring-up engagements for new GPU architectures (H100/B200 roadmap FP4/NVFP4 and AMD ROCm).

---

## 3. Public Launch Blueprint (FROZEN — Requires Datacenter K1–K3 PASS + CEO OK)

> **DO NOT POST** on X or Hacker News until `scripts/k1_k3_cloud_suite.sh` closes K1 (vLLM Marlin), K2 (100-replay interleaved 95% CI), and K3 (symmetric 7B 512-tok on A100/H100) and Martin gives explicit OK.

### Draft Show HN Title (Subject to K1–K3 Outcome)
> `Show HN: EXAFORGE – Zero-repack CUDA PTX INT4 runtime & anti-cheat GPU kernel verifier (audited JSONs + honest caveats)`

### Draft Launch Thread Principles (Zero-Smoke)
1. **Lead with Verifiable Artifacts, Never Hype:** Publish `scripts/audit_docs_vs_json.py`, `scripts/k1_k3_cloud_suite.sh`, raw JSONs, and exact provenance (`source_tree_sha256`).
2. **Radical Technical Honesty:** Explicitly disclose `g029_i3` provenance (`parent_id=null`, expert-written and verified by EXAFORGE), the `torchao` `find_multiple(K, 1024)` padding breakdown (`+24.4%` bytes -> `~1.15×` of `1.201×`, `~1.05×` kernel+fusion), historical `lm_head` asymmetry on A100 `69ae2e3`, `70B M=1` losses (`0.947×` / `0.932×`), and blind KernelBench prototype geomean (`0.8511×` vs compile).
3. **Call to Action:** Invite GPU/compiler engineers to reproduce `pytest -v` and `scripts/k1_k3_cloud_suite.sh` and challenge any benchmark number directly on GitHub.
