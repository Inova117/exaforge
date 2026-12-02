# EXAFORGE — Zero-Smoke Non-Dilutive Grants Submission Pack (3 Grants · Target: Dec 7, 2026)

> **STATUS: DRAFT READY FOR CEO APPROVAL — NOT SUBMITTED.**  
> **Guardrail:** Zero external submissions without explicit OK from Martin.  
> **Zero-Smoke Guarantee:** Every numeric metric with units (`tok/s`, `ms`, `MB`, `GB/s`, `%`, `×`) in this document is verified programmatically against audited JSONs under `data/` and `data/a100/` via `python3 scripts/audit_docs_vs_json.py GRANTS_SUBMISSION_PACK.md` (alongside forbidden-claim linting and mandatory caveat checks). All unverified projections are tagged `[HIPÓTESIS]`.  
> **Positioning (War-Room 2026-12-01 Decision):** Verified **INT4 GPU Inference Runtime & Physics-Guided CUDA/PTX + Triton Kernel Autotuner** (no inflated hype; FP4/NVFP4 and H100/B200 remain explicitly scoped as roadmap targets, never executed results).

---

## 0. Verified Eligibility Matrix & Optimal Submission Sequence (Web-Checked 2026-12-01)

| # | Program & Official URL | Equity / Cost | Verified Credit Tier | Hard Eligibility Requirements (Web-Verified) | Strategic Action & Sequencing |
| :-: | --- | :---: | --- | --- | --- |
| **1** | **NVIDIA Inception**<br>`https://www.nvidia.com/en-us/startups/` | **0% / Free** | Partner cloud credits + DGX Cloud eligibility + HW/SW discounts + DLI | Legally incorporated (<10 yrs; pre-incorporation generally rejected), ≥1 founder, ≥1 developer, **live website**, active NVIDIA GPU/CUDA use case. Any funding stage / pre-revenue OK. *(Corporate domain email recommended).* | **SUBMIT FIRST.** Zero equity, unlocks partner cloud credits & acts as an ecosystem partner (including potential AWS Activate Provider Org ID). |
| **2** | **Google for Startups Cloud Program**<br>`https://cloud.google.com/startup` | **0% / Free** | **Start Tier:** **$2,000** (1 yr)<br>**Scale AI Track:** up to **$350,000** (2 yrs: $250K Y1 + 20% up to $100K Y2) | **Start Tier:** Pre-funded/bootstrapped, working MVP, **corporate domain email explicitly required**, active GCP Billing ID, no prior startup credits (discretionary review). *Note: Google's own pages conflict on company age (<2 yrs on homepage vs <10 yrs on benefits page — verify on form).*<br>**Scale AI Track ($350K):** **Requires institutional equity funding (Pre-Seed–Series A)** + Gemini core product foundation. | **SUBMIT START TIER NOW ($2,000)** if pre-funded (do NOT apply cold to $350K Scale AI Track without institutional backing). Queue **Scale AI Track** after accelerator / Pre-Seed close. |
| **3** | **AWS Activate**<br>`https://aws.amazon.com/activate` | **0% / Free** | **Founders Tier:** **$1,000** (up to **$5,000** for select startups)<br>**Portfolio Tier:** upgradeable later via Provider Org ID | **Founders Tier:** Self-funded/bootstrapped, **new to AWS Activate Credits OR requesting more credits than previously received**, founded <10 yrs, pre-Series B, **live company website**, active AWS account on **Paid plan tier** (5–10 business days review). | **SUBMIT FOUNDERS NOW ($1,000).** Because AWS allows subsequent requests for *more credits than previously received*, applying to Founders today does NOT block upgrading to Portfolio later via NVIDIA Inception / accelerator Org ID. |

---

## 1. Pre-Submission Blocker Checklist for Martin (15-Min CEO Gate)

Confirm these items before clicking Submit (Google explicitly requires a corporate domain email; NVIDIA and AWS require a live company website and professional profile):

- [ ] **Legal Entity & Incorporation Date:** Confirm registered company name, jurisdiction, and incorporation date (mandatory for **NVIDIA Inception**; `<10 yrs` for **AWS Activate**; check `<2 yrs` vs `<10 yrs` on **GCP Start** form).
- [ ] **Live Website & Corporate Domain Email:** Live 1-page site (e.g., `https://exaforge.ai` or owned domain) + corporate email (`martin@<domain>`, explicitly required by Google Cloud Startups and strongly recommended for NVIDIA/AWS).
- [ ] **GCP Billing Account ID:** Active Google Cloud Billing Account ID with no prior Google Cloud startup credits beyond free trial.
- [ ] **AWS Account ID (Paid Plan) + GPU Quota Request:** Active AWS account on Paid plan tier + AWS Builder ID; submit an early Service Quota increase for single-GPU `g5`/`g6e` instances (new AWS accounts start at 0 GPU vCPU quota).
- [ ] **Repo Visibility Decision:** Keep `Inova117/exaforge` **private** until CI docs-vs-JSON + Kill Criteria K1–K3 pass (share audited JSON bundle or private read-only access with grant reviewers upon request).

---

## 2. Canonical Audited Metrics Ledger (100% Traced to Disk JSONs)

*Every metric below matches the audited JSON files in this repository verbatim. Known limitations and caveats are disclosed upfront to survive technical due diligence.*

| Benchmark & GPU | Audited JSON Source | Verified Headline Numbers | Mandatory Honest Caveats / Limitations |
| --- | --- | --- | --- |
| **Real LLM: `Qwen/Qwen2.5-7B-Instruct` (`M=1` & `M=4`)**<br>Datacenter `A100-SXM4-40GB` (`sm_80`) | `data/a100/hf_real_llm_qwen25_7b_m1_nvidia_a100_sxm4_40gb.json`<br>`data/a100/hf_real_llm_qwen25_7b_m4_nvidia_a100_sxm4_40gb.json` | • **Decode (`M=1`, CG):** **`140.8 tok/s`** (`7.102 ms` TPOT) = **`1.182×`** vs `torchao INT4 + CG` (`119.1 tok/s`), **`1.680×`** vs `bnb NF4 + CG` (`83.83 tok/s`), **`2.106×`** vs `HF FP16 + CG` (`66.86 tok/s`), **`5.384×`** vs `HF FP16 Eager` (`26.15 tok/s`).<br>• **Decode (`M=4` aggregate throughput, CG):** **`536.51 tok/s`** (`7.456 ms` TPOT) = **`2.066×`** vs `HF FP16 + CG` (`259.73 tok/s`), **`5.256×`** vs `HF FP16 Eager` (`102.07 tok/s`).<br>• **Self-Consistency & Quality:** `cudagraph_exact_token_match: true` (token-for-token identical output between EXAFORGE CUDA Graph and EXAFORGE eager); directional internal PPL `26.749` (vs FP16 `27.3892`, `bnb` `28.678`, `torchao` `29.4658`); logit cosine vs FP16 **`0.9411`**. <br>• **VRAM:** **`5,470.1 MB`** (`2.66×` smaller than FP16 `14,568.6 MB`). | • **VRAM vs INT4 baselines:** EXAFORGE (`5,470.1 MB`) uses **+395.1 MB more** than `torchao` (`5,075.0 MB`) and +131.4 MB more than `bnb NF4` (`5,338.7 MB`).<br>• **Prefill TTFT on A100-40GB:** **`221.03 ms`** (`M=1`, 28-tok prompt) and **`238.93 ms`** (`M=4`) vs `57.23 ms` (`torchao` M=1) and `37.35 ms` (`HF FP16 + CG` M=1); fused Triton prefill was not yet re-run on A100-40GB.<br>• **M=4 scope:** compared against FP16 only (no INT4 baselines run at `M=4`).<br>• **PPL caveat:** measured on a single ~150-token internal paragraph (`exaforge/demos/hf_real_llm_benchmark.py`, NOT WikiText-2); logit cosine vs FP16 (`0.9411`) is lower than `bnb NF4` (`0.9719`), and `cudagraph_exact_token_match` verifies runtime self-consistency (CG vs eager), NOT bit-exact parity with FP16. |
| **Real LLM: `Qwen/Qwen2.5-1.5B-Instruct` (`M=1`)**<br>RTX 5060 Laptop Blackwell (`sm_120`) | `data/hf_real_llm_qwen_qwen2_5_1_5b_instruct_nvidia_geforce_rtx_5060_laptop_gpu.json` | • **Decode (`M=1`, CG):** **`135.24 tok/s`** (`7.394 ms` TPOT) = **`1.016×`** vs `torchao + CG` (`133.13 tok/s`), **`1.432×`** vs `bnb NF4 + CG` (`94.44 tok/s`), **`2.368×`** vs `HF FP16 + CG` (`57.1 tok/s`).<br>• **Fused Triton Prefill TTFT:** **`22.52 ms`** (vs `22.32 ms` `torchao`, `20.35 ms` `HF FP16 + CG`).<br>• **VRAM:** `1,172.2 MB` (vs `1,496.6 MB` `torchao`, `2,945.3 MB` `HF FP16`); directional PPL `45.338` (vs FP16 `39.0585`, `torchao` `51.5812`). | • Consumer 8 GB laptop GPU; `bnb NF4` had lower VRAM (`1,137.1 MB`) and directional PPL (`43.8719`). |
| **Pure-Silicon INT4 GEMV (`g029_i3` CUDA PTX, raw row-major weights)**<br>`A100-SXM4-80GB` (4 shapes) & `RTX 5060` (4 shapes) | `data/a100/datacenter_int4_sweep_nvidia_a100_sxm4_80gb.json`<br>`data/datacenter_int4_sweep_nvidia_geforce_rtx_5060_laptop_gpu.json` | • **A100-80GB geomean (CUDAGraph):** **`1.351×`** vs Meta `aten::tinygemm`, **`1.067×`** vs `torchao_int4_compile`, **`2.064×`** vs `bnb_nf4`, **`2.153×`** vs `cuBLAS FP16`; mean graph BW **`597.86 GB/s`** (`36.05%` of `1,658.72 GB/s` empirical HBM2e).<br>• **RTX 5060 geomean (CUDAGraph):** **`1.281×`** vs `tinygemm`, **`1.048×`** vs `torchao_int4_compile`, **`2.338×`** vs `bnb_nf4`, **`3.105×`** vs `cuBLAS FP16`; mean graph BW `256.28 GB/s` (`77.42%` RF). | • Single-replay CUDA Event timing (`scripts/benchmark_70b_and_marlin.py` / sweep) has `1.024 µs` timer granularity and no 95% CI yet (narrow `1.048×–1.067×` margins vs `torchao_int4_compile` require multi-replay re-verification). |
| **7B / 70B-Class INT4 Sweep (7 shapes)**<br>Datacenter `A100-SXM4-40GB` (`sm_80`) | `data/a100/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json` | • **Geomean across 7 shapes:** **`1.261×`** vs `aten::tinygemm`, **`1.065×`** vs `torchao_int4_compile`, **`1.784×`** vs `bnb_nf4`, **`2.513×`** vs `cuBLAS FP16`.<br>• **Peak Bandwidth:** **`954.26 GB/s`** (`70.81%` of `1,347.65 GB/s` empirical RF) on `Llama-3-70B FFN M=4` (`N=28672, K=8192`). | • **`vllm_marlin_int4` = `available: false`** (`ModuleNotFoundError: No module named 'requests'`) — head-to-head vs vLLM Marlin is pending.<br>• **Per-shape losses vs `torchao_int4_compile`:** lost on `Llama-3-70B Attn M=1` (`0.947×`) and `Llama-3-70B FFN M=1` (`0.932×`).<br>• **Label bug in JSON:** shapes labeled "Llama-3-8B FFN" used `N=11008` (Llama-2-7B width; Llama-3-8B is `14336`). |
| **15-Operator Hermetic Subprocess Suite**<br>`A100-SXM4-80GB` (`sm_80`) | `data/a100/verified_report_nvidia_a100_sxm4_80gb.json` | • **`15/15` PASS** (18 OOD dynamic/distribution tests/task, exact FP32 oracle with TF32 OFF, 64 MB L2 flush); geomean **`2.2519×`** vs `torch.compile`, **`3.8265×`** vs eager (`mean_roofline_pct: 37.65%`). | • `exaforge/domains/gpu_kernels/verifier.py:184` compiled reference with `torch.compile(..., mode="default")` (NOT `max-autotune`); `git_commit` was `"unknown"` in that cloud run. |
| **Unattended Blind `ScalingIntelligence/KernelBench` (12 tasks, 3 gens)**<br>RTX 5060 Laptop (`sm_120`), Gemini 3 Flash/Flash-Lite | `data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json` | • **`8/9` executable PASS (`88.9%`)** (`3/12` OOM cleanly skipped on 8 GB VRAM); `5/9` custom Triton passed; `1.0273×` geomean vs eager; **`1.258×`** vs `torch.compile` on unseen L3 `1_MLP` (auto-distilled primitive). | • **`geomean_vs_compile = 0.8511×`** (`0.8387×` custom-only), only **`1/9` (`11.1%`)** beat `torch.compile`, `mean_roofline_pct = 11.42%`, and `kb_blind_l3_007` passed with `is_custom_kernel: false` (`uses_torch_compile: true`). Proves why datacenter GPU + frontier model compute is required. |

---

## 3. Grant 1 — NVIDIA Inception Program (SUBMIT FIRST · 0% Equity)

**Portal:** `https://www.nvidia.com/en-us/startups/`

- **Company Name:** EXAFORGE
- **Stage / Funding:** Bootstrapped / Pre-Seed R&D (Pre-Revenue)
- **One-Line Pitch (131 chars — max 150):**
  > Verified CUDA/PTX & Triton INT4 inference runtime and physics-guided kernel autotuner accelerating open-weight LLMs on NVIDIA GPUs.
- **Company Description (Copy-Paste Ready):**
  > EXAFORGE develops an automated, physics-guided GPU kernel synthesis and verification engine (native CUDA C++/PTX via NVRTC + Triton) paired with a 1-line HuggingFace inference runtime (`exaforge.accelerate_hf`). Our core technical focus is eliminating manual kernel porting bottlenecks for quantized LLM inference across NVIDIA architectures.
  >
  > Every candidate kernel is evaluated inside an isolated anti-cheat subprocess verifier enforcing exact FP32 numerical oracles (`allow_tf32=False`), TF32-enabled speed baselines, 64 MB L2 cache flushing between CUDA-Event iterations, and 18 out-of-distribution shape/distribution tests per operator.
  >
  > **Audited Results Across NVIDIA Ampere (`sm_80`) & Blackwell (`sm_120`):**
  > - **Real Open-Weight `Qwen/Qwen2.5-7B-Instruct` on Datacenter `A100-SXM4-40GB`:** `140.8 tok/s` (`M=1`, `7.10 ms` TPOT) inside `StaticCache` CUDA Graphs — delivering `1.182×` faster decode than `torchao INT4 + CG` (`119.1 tok/s`), `1.680×` vs `bitsandbytes NF4 + CG` (`83.83 tok/s`), `2.106×` vs `HF FP16 + CG` (`66.86 tok/s`), and `5.384×` vs `HF FP16 Eager`. At batch `M=4`, aggregate decode throughput reaches `536.5 tok/s` (`2.066×` vs `HF FP16 + CG`; FP16-only comparison at `M=4`). Runtime self-consistency is bit-exact (`cudagraph_exact_token_match: true`, identical token-for-token output between CUDA Graph and eager); directional PPL on an internal ~150-token corpus (not WikiText-2) is `26.75` with `0.9411` logit cosine vs FP16. *(Audited trade-offs under active engineering: `5,470.1 MB` VRAM vs `5,075.0 MB` `torchao`, and A100 prefill TTFT `221.03 ms` at `M=1` / `238.93 ms` at `M=4` pending A100 re-validation of our fused Triton prefill kernel already measuring `22.52 ms` on `Qwen2.5-1.5B` RTX 5060).*
  > - **Native CUDA PTX INT4 GEMV (`g029_i3` — `lop3.b32(0xEA)` + `__byte_perm` + `mma.sync.m16n8k16`, zero offline 4D repacking):** On `A100-SXM4-80GB` (4 shapes), achieves `1.351×` geomean speedup over Meta `aten::_weight_int4pack_mm` (`tinygemm`), `2.064×` over `bitsandbytes NF4`, and `2.153×` over `cuBLAS FP16` (mean graph bandwidth `597.86 GB/s`, `36.05%` empirical HBM2e). On `A100-SXM4-40GB` (7 shapes across 7B/70B-class projections), achieves `1.261×` geomean over `tinygemm` and peaks at `954.26 GB/s` (`70.81%` empirical roofline on `Llama-3-70B FFN M=4`), while currently trailing `torchao_int4_compile` on `70B M=1` (`0.932×–0.947×`, vLLM Marlin unavailable due to missing `requests` dependency and queued next). On `RTX 5060 Blackwell`, achieves `1.281×` geomean over `tinygemm` (`256.28 GB/s`, `77.42%` RF).
  > - **Hermetic 15-Operator Audit & Unattended Blind KernelBench Prototype:** `15/15` pass rate on `A100-SXM4-80GB` (`2.25×` geomean vs `torch.compile(mode="default")`, `3.83×` vs eager); initial unattended blind `ScalingIntelligence/KernelBench` run on an 8 GB RTX 5060 reached `8/9` executable pass rate (`88.9%`), `1.027×` vs eager (`0.8511×` vs `torch.compile`, `1/9` beating compile at `1.258×` on L3 `1_MLP`, `11.42%` mean RF) — confirming the immediate need for datacenter GPU compute to scale search depth.
- **How We Use NVIDIA Technology:**
  > CUDA 12.8+, NVRTC & CUDA Driver API (`sm_80`, `sm_120`; roadmap targets `sm_90a` H100 and `sm_100a` B200), PTX Tensor Core `mma.sync.aligned.m16n8k16`, `lop3.b32`, `__byte_perm`, `redux.sync`, CUDA Graphs, Triton 3.6, and PyTorch 2.11 for quantized LLM inference.
- **What We Need From NVIDIA Inception:**
  > 1. Partner cloud GPU credits & DGX Cloud eligibility to port and benchmark our CUDA PTX/Triton runtime on **NVIDIA H100 (`sm_90a`) and B200 (`sm_100a`)**, including roadmap FP4/NVFP4 kernels and head-to-head validation against vLLM Marlin, CUTLASS, and `torch.compile(mode="max-autotune")`.
  > 2. Technical alignment with NVIDIA CUTLASS/CuTe/Blackwell engineering resources and Deep Learning Institute training.
  > 3. Ecosystem introductions to enterprise AI inference design partners and infrastructure investors once H100/B200 validation completes.

---

## 4. Grant 2 — Google for Startups Cloud Program (Start Tier Now → Scale AI Track Next)

**Portal:** `https://cloud.google.com/startup`  
**Selected Tier Today:** **Start Tier ($2,000 USD / 1 year)** *(Web-verified: Scale AI Track up to $350,000 requires verifiable institutional equity funding Pre-Seed–Series A; apply to Start Tier first while bootstrapped, then upgrade to Scale AI Track upon institutional backing or accelerator acceptance).*

- **Company Name:** EXAFORGE
- **Stage:** Bootstrapped MVP, preparing for Pre-Seed/Seed institutional fundraising
- **Product Summary (Copy-Paste Ready):**
  > EXAFORGE is a physics-guided GPU kernel autotuner and 1-line quantized INT4 LLM inference runtime (`exaforge.accelerate_hf`) powered by Gemini multi-island evolutionary search and an isolated anti-cheat CUDA/Triton verification harness.
  >
  > Our working MVP is benchmarked across NVIDIA Blackwell (`sm_120`) and Datacenter A100 (`sm_80`): on real `Qwen/Qwen2.5-7B-Instruct` (`A100-SXM4-40GB`), EXAFORGE reaches `140.8 tok/s` (`M=1`, `1.182×` faster decode than `torchao INT4 + CG`, `1.680×` vs `bitsandbytes NF4 + CG`, `2.106×` vs `HF FP16 + CG`) and `536.5 tok/s` aggregate decode at `M=4` (`2.066×` vs `HF FP16 + CG`, FP16-only comparison at `M=4`), with bit-exact CUDA Graph vs eager self-consistency (`cudagraph_exact_token_match: true`) and directional ~150-token internal PPL `26.75` (`0.9411` logit cosine vs FP16, not WikiText-2). Active A100 engineering items: prefill TTFT (`221.03 ms` at `M=1` / `238.93 ms` at `M=4`) and VRAM (`5,470.1 MB` vs `5,075.0 MB` `torchao`). On pure-silicon INT4 GEMV (`A100-SXM4-80GB`), our NVRTC PTX kernel achieves `1.351×` geomean speedup over Meta `aten::tinygemm` (`597.86 GB/s` mean graph BW; peaking at `954.26 GB/s` / `70.81%` RF on `Llama-3-70B FFN M=4` on A100-40GB, while currently trailing `torchao_int4_compile` on `70B M=1` at `0.932×–0.947×` and pending vLLM Marlin comparison).
- **How We Build on Google Cloud & Gemini:**
  > 1. **Gemini-Powered Kernel Evolution (`exaforge/core/optimizer.py` & `scripts/run_autonomous_discovery.py`):** Our multi-island search loop uses the Gemini API (`gemini-3-flash-preview` / `gemini-3.1-flash-lite` validated in our initial unattended 12-task blind `ScalingIntelligence/KernelBench` run: `8/9` executable pass rate, `1.0273×` geomean vs eager, `0.8511×` vs `torch.compile`, `1/9` beating compile at `1.258×` on unseen L3 `1_MLP`, `11.42%` mean RF, with automatic primitive distillation).
  > 2. **GCE Datacenter GPU Verification (`a2`/`a3` A100 & H100 instances):** Start Tier credits ($2,000) will directly fund: (a) eliminating our 8 GB laptop OOM bottleneck on large KernelBench tasks (`3/12` tasks OOM'd locally), (b) running 10+ generation scaling sweeps with frontier Gemini models on GCE A100/H100 GPUs against `torch.compile(mode="max-autotune")` and vLLM Marlin, and (c) re-benchmarking fused Triton prefill (`≥512` token prompts) on datacenter GPUs.
  > 3. **Roadmap to Scale AI Track:** Once we secure institutional Pre-Seed/Seed funding or an approved accelerator, we plan to scale multi-GPU evolutionary search and TPU/XLA compiler target expansion on Vertex AI and Google Cloud.

---

## 5. Grant 3 — AWS Activate (Founders Tier Ready Now · Portfolio Upgradeable)

**Portal:** `https://aws.amazon.com/activate`  
**Selected Tier:** **AWS Activate Founders ($1,000 starting, expandable up to $5,000)** *(Web-verified: AWS allows later applications when requesting more credits than previously received, so submitting Founders now does not block upgrading to Portfolio once NVIDIA Inception / accelerator Provider Org ID is active).*

- **Company Name:** EXAFORGE
- **Industry / Category:** Developer Tools / AI & Machine Learning Infrastructure (GPU Compilers & Inference Runtime)
- **Stage:** Self-funded / Bootstrapped MVP (Pre-Series B, founded <10 years ago)
- **Short Product Description (Copy-Paste Ready):**
  > EXAFORGE builds a verified CUDA/PTX and Triton GPU kernel autotuner and drop-in quantized INT4 inference runtime (`exaforge.accelerate_hf`) that reduces LLM serving latency for open-weight models (validated end-to-end on `Qwen2.5`, with `Llama-3` shapes validated at the GEMV level). Every synthesized kernel passes an isolated anti-cheat verification harness (FP32 numerical oracle, 64 MB L2 flush, 18 OOD shape/distribution checks).
- **Detailed Technical Architecture & Traction (Copy-Paste Ready):**
  > Our MVP separates a domain-agnostic multi-island search core (`exaforge/core/`) from an isolated GPU verification harness (`exaforge/domains/gpu_kernels/verifier.py`) and a native NVRTC CUDA Driver launcher + Triton runtime (`exaforge/runtime/`).
  >
  > Audited benchmarks on NVIDIA `A100-SXM4` (40GB & 80GB) and `RTX 5060` (`sm_120`):
  > - Real `Qwen/Qwen2.5-7B-Instruct` on `A100-40GB`: `140.8 tok/s` (`M=1`, `1.182×` faster decode than `torchao INT4 + CG`, `1.680×` vs `bitsandbytes NF4 + CG`, `2.106×` vs `HF FP16 + CG`) and `536.5 tok/s` aggregate decode at `M=4` (`2.066×` vs `HF FP16 + CG`, FP16-only comparison at `M=4`), with bit-exact CUDA Graph vs eager self-consistency (`cudagraph_exact_token_match: true`) and directional ~150-token internal PPL `26.75` (`0.9411` logit cosine vs FP16, not WikiText-2). Active engineering items: re-validating fused Triton prefill on A100 (current A100 TTFT `221.03 ms` at `M=1` / `238.93 ms` at `M=4` vs `22.52 ms` on `Qwen2.5-1.5B` Blackwell) and trimming VRAM overhead (`5,470.1 MB` vs `5,075.0 MB` `torchao`).
  > - Native CUDA PTX INT4 GEMV (`g029_i3`, raw row-major weights): `1.351×` geomean speedup over Meta `aten::tinygemm` on `A100-80GB` (`597.86 GB/s` mean graph BW) and `1.261×` geomean across 7B/70B-class shapes on `A100-40GB` (peaking at `954.26 GB/s` / `70.81%` RF on `Llama-3-70B FFN M=4`; trailing `torchao_int4_compile` on `70B M=1` at `0.932×–0.947×`, with vLLM Marlin unavailable due to missing `requests` dependency and queued next).
- **Planned AWS Services & Compute Plan ($1,000–$5,000 Credits):**
  > - **Amazon EC2 Single-GPU Instances (`g5.xlarge` / `g6e.xlarge` Spot/On-Demand, after initial GPU vCPU quota approval):** Cost-efficient cross-architecture CI verification and automated benchmarking on NVIDIA A10G / L40S GPUs (comparing against vLLM Marlin, CUTLASS, and `torch.compile(mode="max-autotune")` with 100-replay CUDA Graph 95% confidence intervals). *(Multi-GPU `p4d`/`p5` nodes reserved for Portfolio tier expansion).*
  > - **Amazon S3:** Immutable storage of audited benchmark JSON artifacts, raw evolutionary search transcripts, and reproducible benchmark ledgers for enterprise design-partner evaluation.
  > - **Amazon Bedrock:** Multi-model candidate kernel synthesis and cross-family adversarial code auditing inside our evolutionary search pipeline.
  > - **Estimated Initial Burn (`[HIPÓTESIS]`):** ~$250–$400/month across single-GPU `g5`/`g6e` Spot runs + Bedrock synthesis + S3 artifact hosting during our 60-day design-partner pilot phase.

---

## 6. Kill Criteria & Operational Timeline (Dec 1 → Dec 7)

1. **Dec 1–2:** Martin confirms Legal Entity + Live Website + Corporate Domain Email -> **Submit NVIDIA Inception immediately** (0% equity).
2. **Dec 2–4:** **Submit Google for Startups Cloud Program (Start Tier — $2,000)** and **AWS Activate (Founders — $1,000)** (plus request AWS `g5`/`g6e` GPU vCPU quota immediately).
3. **Kill Criterion (48h):** If legal entity or live website + corporate domain email are still unresolved after 48h, **STOP all grant drafting** and resolve incorporation/domain setup first — submitting without required entity/website/domain criteria leads to automatic rejection.
4. **CI Gate:** Run `python3 scripts/audit_docs_vs_json.py GRANTS_SUBMISSION_PACK.md` before pasting into any grant portal; any non-zero exit code blocks submission.
