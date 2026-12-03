# EXAFORGE — Zero-Smoke Non-Dilutive Grants Submission Pack (2 Active Grants · Target: Dec 7, 2026)

> **STATUS: READY FOR CEO SUBMISSION (GCP START TIER $2,000 + AWS ACTIVATE FOUNDERS $1,000) — NVIDIA INCEPTION PAUSED / OMITTED (CEO RULE: NO NEW COMPANY INCORPORATION).**  
> **Live Product Page:** `https://zerionstudio.com/exaforge` (live; P0-3 A100 update **pending deploy after Bar Raiser approval**) · **Contact:** `martin@zerionstudio.com` · **Tax ID:** Ecuador RUC `1715063614001` (persona natural) · **Guardrail:** Zero external submissions without explicit OK from Martin.  
> **Zero-Smoke Guarantee:** Every numeric metric with units (`tok/s`, `ms`, `MB`, `GB/s`, `%`, `×`) in this document is verified programmatically against audited JSONs under `data/`, `data/a100/`, and `data/a100_k1_k3/` via `python3 -I scripts/audit_docs_vs_json.py`. All unverified projections are tagged `[HIPÓTESIS]`.  
> **Positioning (Post P0-3 A100 K1–K3 Audit):** **Verified Zero-Repack INT4 GPU Inference Runtime (CUDA PTX + Triton) & Hermetic Anti-Cheat Kernel Verifier**. On `NVIDIA A100-SXM4-40GB` (`commit b280269`, `source_tree_sha256` `3278cae8...`, `0` protocol violations), EXAFORGE passed **K2** (`1.0487×` vs `torch.compile(torchao, mode="max-autotune-no-cudagraphs")`, peak `1,207.8 GB/s` / `89.64%` RF), **K3** (`119.03 tok/s` symmetric `Qwen2.5-7B-Instruct`, `7.31×` faster 512t TTFT vs `torchao` running **without `torch.compile`** in `BF16`, `-324.8 MB` less VRAM vs `torchao`), and **15/15 `max-autotune-best`** (`1.9979×`), while honestly reporting **K1 KILL** (`0.9034×` vs repacked `vLLM 0.34.0` Marlin, `1/7` shapes won at `1.081×`). `g029_i3` is an **expert-written CUDA PTX kernel verified by EXAFORGE's hermetic harness** (`parent_id=null` in `data/ledger.jsonl:113`, no autonomous lineage); autonomous blind LLM kernel discovery remains an early-stage R&D prototype (`0.8511×` vs `torch.compile`, `1/9` wins on an 8 GB laptop GPU). Zero H100/H200/B200/GB200/FP4 runs exist on disk (strictly roadmap targets).

---

## 0. Verified Eligibility Matrix & Active Submission Sequence (No New Entity Required)

*CEO Permanent Rule (2026-12-02): Martin will NOT incorporate a new legal entity (no S.A.S. Ecuador, no Delaware C-Corp). Operations run under personal RUC `1715063614001`, `martin@zerionstudio.com`, and `https://zerionstudio.com/exaforge`.*

| # | Program & Official URL | Equity / Cost | Verified Credit Tier | Hard Eligibility Requirements (Web-Verified) | Strategic Action & Status |
| :-: | --- | :---: | --- | --- | --- |
| **1** | **Google for Startups Cloud Program**<br>`https://cloud.google.com/startup` *(web-verified `2026-12-01`)* | **0% / Free** | **Start Tier:** **$2,000** (1 yr)<br>**Scale AI Track:** up to **$350,000** (2 yrs: $250K Y1 + 20% up to $100K Y2) | **Start Tier:** Pre-funded/bootstrapped, working MVP, **corporate domain email explicitly required** (`martin@zerionstudio.com`), active GCP Billing ID, no prior startup credits (discretionary review; no new corporation required).<br>**Scale AI Track ($350K):** Requires institutional equity funding (Pre-Seed–Series A). | **ACTIVE — SUBMIT START TIER NOW ($2,000).** Ready for immediate copy-paste using RUC `1715063614001` + `https://zerionstudio.com/exaforge` + `martin@zerionstudio.com`. |
| **2** | **AWS Activate**<br>`https://aws.amazon.com/activate` *(web-verified `2026-12-01`)* | **0% / Free** | **Founders Tier:** **$1,000** | **Founders Tier:** Self-funded/bootstrapped, new to AWS Activate Credits (or requesting more than previously received), founded <10 yrs, pre-Series B, **live product website**, active AWS account on **Paid plan tier** (5–10 business days review; no new corporation required). | **ACTIVE — SUBMIT FOUNDERS NOW ($1,000).** Ready for immediate copy-paste + early single-GPU `g5`/`g6e` Service Quota request. |
| — | **NVIDIA Inception**<br>`https://www.nvidia.com/en-us/startups/` | **0% / Free** | Partner cloud credits + DGX Cloud + DLI | Requires legally incorporated entity (<10 yrs; pre-incorporation / sole proprietors generally rejected). | **PAUSED / OMITTED.** Out of scope under CEO rule ("no new company incorporation"); revisit only if an entity is incorporated in the future. |

---

## 1. Pre-Submission Checklist for Martin (10-Min CEO Gate)

- [x] **Live Website & Domain Email:** Live product monograph deployed at `https://zerionstudio.com/exaforge` + email `martin@zerionstudio.com`.
- [x] **Datacenter A100-40GB K1–K3 Evidence Closed (P0-3):** All 6 audited artifacts (`k1_k3_verdict`, `marlin_70b_showdown`, `hf_real_llm_k3_m1`, `hf_real_llm_k3_m4`, `verified_report_max_autotune`, `pip_freeze`) committed under `data/a100_k1_k3/` (`commit b280269`, `source_tree_sha256` `3278cae8...`, `0` protocol violations).
- [x] **Tax / Identity:** Personal Ecuador RUC `1715063614001` (no S.A.S. / C-Corp incorporation required for GCP Start Tier or AWS Activate Founders).
- [ ] **GCP Billing Account ID:** Confirm active Google Cloud Billing Account ID with no prior Google Cloud startup credits beyond free trial.
- [ ] **AWS Account ID (Paid Plan) + GPU Quota Request:** Confirm active AWS account on Paid plan tier + AWS Builder ID; submit an early Service Quota increase for single-GPU `g5`/`g6e` instances (new AWS accounts start at 0 GPU vCPU quota).

---

## 2. Canonical Audited Metrics Ledger (100% Traced to Disk JSONs)

*Every metric below matches the audited JSON files in `data/a100_k1_k3/`, `data/a100/`, and `data/` verbatim. Known limitations, losses, and hardware caveats are disclosed upfront to survive hostile technical due diligence.*

| Benchmark & GPU | Audited JSON Source | Verified Headline Numbers | Mandatory Honest Caveats / Limitations |
| --- | --- | --- | --- |
| **PRIMARY A100 K3 PASS — Symmetric Real LLM (`lm_head` excluded on both sides, 512t prompt, 10 trials): `Qwen/Qwen2.5-7B-Instruct` (`M=1` & `M=4`)**<br>Datacenter `A100-SXM4-40GB` (`sm_80`) | `data/a100_k1_k3/hf_real_llm_k3_m1_nvidia_a100_sxm4_40gb.json`<br>`data/a100_k1_k3/hf_real_llm_k3_m4_nvidia_a100_sxm4_40gb.json` | • **Decode (`M=1`, CG, 95% CI):** EXAFORGE **`119.03 tok/s`** `[119.00, 119.06]` (`8.401 ms` TPOT) vs `torchao 0.18 + CG` **`99.06 tok/s`** `[99.03, 99.08]` = **`1.202×`**; **`1.648×`** vs `bnb NF4 + CG` (`72.23 tok/s`); **`1.955×`** vs `HF FP16 + CG` (`60.90 tok/s`, `4.606×` vs FP16 eager `25.84 tok/s`).<br>• **512t Prefill TTFT (K3 PASS):** EXAFORGE **`56.83 ms`** `[56.59, 57.95]` vs `torchao` **`415.50 ms`** (`7.31×` faster, `ratio = 0.1368×`) and `HF FP16` `44.34 ms` (`1.2817×` / `+28.2%`).<br>• **Symmetric VRAM:** EXAFORGE **`5,463.1 MB`** (`2.67×` vs FP16 `14,576.8 MB`) vs `torchao` **`5,787.9 MB`** (`-324.8 MB` less), `bnb NF4` `5,352.7 MB` (`+110.4 MB`).<br>• **Batch `M=4` Decode (CG, 512t):** **`362.53 tok/s`** `[362.44, 362.72]` vs `HF FP16 + CG` `212.03 tok/s` (`1.710×`), TTFT `157.89 ms` vs `154.18 ms`. | • **`torchao` ran without `torch.compile`** inside the HF CUDA Graph runner (`BF16` vs EXAFORGE `FP16`; compiled `torchao` is tested in K2).<br>• **Provenance:** Recorded on Colab A100 with `git_dirty: true` (`.venv`/untracked files), `source_tree_sha256` (`3278cae8...`) verified bit-for-bit against commit `b280269`.<br>• **M=4 scope:** FP16-only comparison.<br>• **Quality:** Internal ~150-token PPL `26.7543` vs FP16 `27.3892` is small-sample noise (NOT superior quality; logit cosine `0.941333` vs `torchao` `0.950762`, `bnb` `0.971872`). |
| **PRIMARY A100 K2 PASS & K1 KILL — 7-Shape Interleaved Cold-L2 Showdown (`g029_i3` CUDA PTX, 100 replays × 200 samples)**<br>Datacenter `A100-SXM4-40GB` (`sm_80`) | `data/a100_k1_k3/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json`<br>`data/a100_k1_k3/k1_k3_verdict_nvidia_a100_sxm4_40gb.json` | • **K2 PASS vs `torch.compile(torchao, mode="max-autotune-no-cudagraphs")`:** **`1.0487×`** (`95%` CI `[1.0481, 1.0488]`), `0` protocol violations.<br>• **Other geomeans:** **`1.2377×`** vs `aten::tinygemm`, **`2.0936×`** vs `bnb NF4`, **`2.8045×`** vs `cuBLAS FP16`.<br>• **Peak BW:** **`1,207.8 GB/s`** (`89.64%` of `1,347.37 GB/s` empirical HBM2e) on `Llama-3-70B FFN M=1`.<br>• **K1 KILL vs Real `vLLM 0.34.0` `marlin_gemm`:** **`0.9034×`** (`95%` CI `[0.9031, 0.9035]`, `1/7` shapes won: shape 1 `Qwen2.5-7B QKV` at `1.081×`; `1,207.8` vs `1,265.6 GB/s` on 70B FFN M=1; `1,141.0` vs `1,269.29 GB/s` on 70B FFN M=4). | • **K1 KILL — No Marlin-Win Claim:** EXAFORGE does **not** beat repacked `vLLM Marlin` overall (`0.9034×`, `1/7` shapes). Positioned honestly as zero-repack INT4 reaching `~90.3%` of repacked Marlin while beating `FP16`/`bnb`/`torchao` on CUDA Graph `M=1` decode throughput (`119.03` vs `60.90` / `72.23` / `99.06 tok/s`, while FP16 prefill TTFT is faster at `44.34 ms` vs `56.83 ms` and `bnb` VRAM is `5,352.7 MB` vs `5,463.1 MB`).<br>• **Per-shape losses vs `torchao`:** lost 2/7 shapes (`0.931×` Llama-3-8B FFN M=1, `0.838×` Llama-3-70B Attn M=1).<br>• **Provenance (`data/ledger.jsonl:113`):** `g029_i3` has `parent_id: null` (expert-written, verified by EXAFORGE; no autonomous lineage). |
| **PRIMARY A100 15-Op `max-autotune-best` Audit**<br>Datacenter `A100-SXM4-40GB` (`sm_80`) | `data/a100_k1_k3/verified_report_max_autotune_nvidia_a100_sxm4_40gb.json` | • **`15/15` PASS** (18 OOD tests/task, FP32 oracle TF32 OFF, 64 MB L2 flush): **`1.9979×`** geomean vs `max-autotune-best`, **`4.1369×`** vs eager, **`42.82%`** mean RF.<br>• **`KernelBench 10/10`:** **`1.7028×`** vs `max-autotune-best`, **`2.6601×`** vs eager, `42.68%` mean RF. | • Commit `b280269`, `git_dirty: true` (Colab `.venv`/untracked), `source_tree_sha256` `3278cae8...` verified bit-for-bit. Supersedes historical `mode="default"` A100-80GB run. |
| **Symmetric Real LLM (`lm_head` excluded on both sides, 512t prompt, 10 trials): `Qwen/Qwen2.5-1.5B-Instruct` (`M=1`)**<br>RTX 5060 Laptop Blackwell (`sm_120`) | `data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json` | • **Decode (`M=1`, CG, 95% CI):** **`114.27 tok/s`** `[114.13, 114.44]` vs `torchao + CG` **`95.18 tok/s`** = **`1.201×`** (`1.361×` vs `bnb` `83.97 tok/s`; `2.111×` vs `HF FP16` `54.12 tok/s`).<br>• **512t TTFT (K3 PASS):** **`101.87 ms`** vs `HF FP16` **`95.17 ms`** (`+7.0%` parity) and **`3.16×`** faster than `torchao` **`321.88 ms`**.<br>• **Weight-Only VRAM:** **`1,171.7 MB`** vs `torchao` **`1,340.0 MB`** (`-168.3 MB`), `HF FP16` `2,953.4 MB` (`2.52×`). | • `torchao 0.18` `find_multiple(K, 1024)` adds `+24.4%` INT4 bytes (`~1.15×` of `1.201×`, leaving `~1.05×` kernel+fusion gain); `torchao` ran **without `torch.compile`** in `BF16` vs `FP16`; post-load weight-only `memory_allocated`; `git_dirty: true` pre-commit anchored to `14183b7`. |
| **Unattended Blind `ScalingIntelligence/KernelBench` Prototype (12 tasks, 3 gens)**<br>RTX 5060 Laptop (`sm_120`), Gemini 3 Flash/Flash-Lite | `data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json` | • **`8/9` executable PASS (`88.9%`)** (`3/12` OOM skipped on 8 GB VRAM); `1.0273×` geomean vs eager; **`1.258×`** vs `torch.compile` on unseen L3 `1_MLP`. | • **`geomean_vs_compile = 0.8511×`** (`1/9` beating compile, `11.42%` mean RF). Early R&D prototype; proves why datacenter GPU credits are needed for scaling. |

---

## 3. Active Grant 1 — Google for Startups Cloud Program (Start Tier $2,000 · Ready to Submit)

**Portal:** `https://cloud.google.com/startup`  
**Selected Tier Today:** **Start Tier ($2,000 USD / 1 year)** *(No new company incorporation required; Scale AI Track up to $350,000 requires institutional Pre-Seed–Series A equity funding).*

- **Product / Project Name:** EXAFORGE (Zerion Studio)
- **Website:** `https://zerionstudio.com/exaforge`
- **Corporate Domain Email:** `martin@zerionstudio.com`
- **Stage:** Bootstrapped working MVP (RUC `1715063614001`)
- **Product Summary (Copy-Paste Ready):**
  > EXAFORGE builds a verified, zero-repack quantized INT4 LLM inference runtime (`exaforge.accelerate_hf`, native CUDA PTX via NVRTC + Triton) and an isolated anti-cheat GPU kernel verification harness (`exaforge/domains/gpu_kernels/verifier.py`), paired with an early-stage Gemini-powered multi-island kernel autotuner.
  >
  > **Audited Datacenter A100-SXM4-40GB Results (`commit b280269`, `git_dirty: true` Colab `.venv` with `source_tree_sha256` `3278cae8...` verified bit-for-bit, `0` protocol violations):**
  > - **Symmetric End-to-End `Qwen/Qwen2.5-7B-Instruct` (K3 PASS, `lm_head` excluded in both, 512-tok prompt, 10 trials):** EXAFORGE reaches `119.03 tok/s` (`95%` CI `[119.00, 119.06]`) vs `torchao 0.18 INT4 + CG` (`BF16`, without `torch.compile`) `99.06 tok/s` (`1.202×`), `1.648×` vs `bnb NF4 + CG` (`72.23 tok/s`), and `1.955×` vs `HF FP16 + CG` (`60.90 tok/s`). 512-tok prefill TTFT is `56.83 ms` vs `torchao` `415.50 ms` (`7.31×` faster, ratio `0.1368×`; FP16 `44.34 ms`), using `5,463.1 MB` VRAM vs `torchao` `5,787.9 MB` (`-324.8 MB` less). At `M=4`, EXAFORGE reaches `362.53 tok/s` vs `HF FP16 + CG` `212.03 tok/s` (`1.710×`, TTFT `157.89 ms` vs `154.18 ms`).
  > - **Pure-Silicon INT4 GEMV (K2 PASS / K1 KILL, `g029_i3` expert-written CUDA PTX kernel with `parent_id=null` in `data/ledger.jsonl:113`, verified by EXAFORGE, 100 replays × 200 interleaved cold-L2 samples):** Beats `torch.compile(torchao, mode="max-autotune-no-cudagraphs")` across 7 LLM shapes at `1.0487×` (`95%` CI `[1.0481, 1.0488]`), `1.2377×` vs `tinygemm`, `2.0936×` vs `bnb NF4`, and `2.8045×` vs `cuBLAS FP16`, peaking at `1,207.8 GB/s` (`89.64%` RF). Against repacked `vLLM 0.34.0` `marlin_gemm`, EXAFORGE logs an honest K1 KILL at `0.9034×` (`[0.9031, 0.9035]`, `1/7` shapes won at `1.081×` on shape 1 `Qwen2.5-7B QKV`; `1,207.8` vs `1,265.6 GB/s` on 70B FFN M=1) — reaching `~90.3%` of repacked Marlin with zero offline weight repacking.
  > - **15-Operator `max-autotune-best` Verification:** `15/15` PASS (`1.9979×` geomean vs `max-autotune-best`, `4.1369×` vs eager, `42.82%` mean RF; `KernelBench 10/10`: `1.7028×` compile / `2.6601×` eager).
  > - **Cross-Silicon Blackwell RTX 5060 (`sm_120`, `Qwen2.5-1.5B-Instruct`, 512t, `git_dirty: true` anchored to `14183b7`):** `114.27 tok/s` vs `torchao` (`BF16`, without `torch.compile`) `95.18 tok/s` (`1.201×`; `torchao` `find_multiple(K, 1024)` adds `+24.4%` INT4 bytes explaining `~1.15×`, leaving `~1.05×` kernel+fusion gain; weight-only `memory_allocated` `1,171.7 MB` vs `1,340.0 MB`), 512t TTFT `101.87 ms` (`+7.0%` parity vs FP16 `95.17 ms`, `3.16×` faster than `torchao` `321.88 ms`).
- **How We Build on Google Cloud & Gemini:**
  > 1. **Gemini-Powered Kernel Search Prototype (`exaforge/core/optimizer.py`):** Our multi-island search loop uses the Gemini API (`gemini-3-flash-preview` / `gemini-3.1-flash-lite` tested on 12 blind `ScalingIntelligence/KernelBench` tasks on 8 GB RTX 5060: `8/9` executable pass, `1.0273×` vs eager, `0.8511×` vs `torch.compile`, `1/9` beating compile at `1.258×` on L3 `1_MLP`, `11.42%` mean RF).
  > 2. **GCE Datacenter GPU Expansion (`a2`/`a3` A100 & H100 roadmap instances — zero H100/B200 runs on disk yet):** Start Tier credits ($2,000) will fund: (a) extending our verified K1–K3 suite (`scripts/k1_k3_cloud_suite.sh`) to NVIDIA H100 (`sm_90a`) and closing the ~9.7% gap to repacked Marlin on A100/H100, (b) eliminating our 8 GB laptop OOM bottleneck on large blind KernelBench tasks (`3/12` OOM'd locally), and (c) scaling frontier Gemini multi-generation sweeps against `torch.compile(mode="max-autotune-best")`.

---

## 4. Active Grant 2 — AWS Activate Founders ($1,000 · Ready to Submit)

**Portal:** `https://aws.amazon.com/activate` *(web-verified `2026-12-01`)*  
**Selected Tier:** **AWS Activate Founders ($1,000)** *(No new company incorporation required; standard Founders Tier credit allocation).*

- **Product / Project Name:** EXAFORGE (Zerion Studio)
- **Website:** `https://zerionstudio.com/exaforge`
- **Founder Email:** `martin@zerionstudio.com`
- **Industry / Category:** Developer Tools / AI & Machine Learning Infrastructure (GPU Compilers & Inference Runtime)
- **Stage:** Self-funded / Bootstrapped working MVP (RUC `1715063614001`)
- **Short Product Description (Copy-Paste Ready):**
  > EXAFORGE builds a verified, zero-repack CUDA PTX & Triton INT4 GPU inference runtime (`exaforge.accelerate_hf`) and an isolated anti-cheat verification harness (FP32 numerical oracle, 64 MB L2 flush, 18 OOD checks) for open-weight LLMs (`Qwen2.5` validated end-to-end on A100 & Blackwell; `Llama-3` 8B/70B shapes audited at GEMV level).
- **Detailed Technical Architecture & Traction (Copy-Paste Ready):**
  > Our MVP separates an isolated GPU anti-cheat verification harness (`exaforge/domains/gpu_kernels/verifier.py`), a native NVRTC CUDA Driver launcher + Triton runtime (`exaforge/runtime/`), and an early-stage multi-island search core (`exaforge/core/`).
  >
  > **Audited Datacenter A100-SXM4-40GB Results (`commit b280269`, `git_dirty: true` Colab `.venv` with `source_tree_sha256` `3278cae8...` verified bit-for-bit, `0` protocol violations):**
  > - **K3 PASS Symmetric `Qwen/Qwen2.5-7B-Instruct` (`lm_head` excluded in both, 512t prompt, 10 trials):** `119.03 tok/s` `[119.00, 119.06]` vs `torchao 0.18 + CG` (`BF16`, without `torch.compile`) `99.06 tok/s` (`1.202×`), `1.648×` vs `bnb NF4 + CG` (`72.23 tok/s`), `1.955×` vs `HF FP16 + CG` (`60.90 tok/s`). 512t TTFT `56.83 ms` vs `torchao` `415.50 ms` (`7.31×` faster, ratio `0.1368×`; FP16 `44.34 ms`); symmetric VRAM `5,463.1 MB` vs `torchao` `5,787.9 MB` (`-324.8 MB`). `M=4` decode `362.53 tok/s` vs FP16 `212.03 tok/s` (`1.710×`, TTFT `157.89 ms` vs `154.18 ms`).
  > - **K2 PASS / K1 KILL 7-Shape Interleaved Cold-L2 GEMV (`g029_i3` expert-written CUDA PTX, `parent_id=null` in `data/ledger.jsonl:113`, verified by EXAFORGE, 100 replays × 200 samples):** `1.0487×` `[1.0481, 1.0488]` vs `torch.compile(torchao, mode="max-autotune-no-cudagraphs")`, `1.2377×` vs `tinygemm`, `2.0936×` vs `bnb NF4`, `2.8045×` vs `cuBLAS FP16`, peaking at `1,207.8 GB/s` (`89.64%` RF). Honest K1 KILL vs repacked `vLLM 0.34.0` `marlin_gemm`: `0.9034×` `[0.9031, 0.9035]` (`1/7` shapes won at `1.081×` on shape 1 `Qwen2.5-7B QKV`).
  > - **15-Operator `max-autotune-best` Audit:** `15/15` PASS, `1.9979×` geomean vs `max-autotune-best`, `4.1369×` vs eager, `42.82%` mean RF (`KernelBench 10/10`: `1.7028×` compile / `2.6601×` eager).
  > - **RTX 5060 Blackwell (`sm_120`, `Qwen2.5-1.5B-Instruct`, 512t, `git_dirty: true` anchored to `14183b7`):** `114.27 tok/s` vs `torchao` (`BF16`, without `torch.compile`) `95.18 tok/s` (`1.201×`; `find_multiple(K, 1024)` adds `+24.4%` INT4 bytes explaining `~1.15×`, leaving `~1.05×` kernel+fusion gain; weight-only `memory_allocated` `1,171.7 MB` vs `1,340.0 MB`), 512t TTFT `101.87 ms` (`+7.0%` vs FP16 `95.17 ms`, `3.16×` vs `torchao` `321.88 ms`).
- **Planned AWS Services & Compute Plan ($1,000 Credits):**
  > - **Amazon EC2 Single-GPU Instances (`g5.xlarge` / `g6e.xlarge` Spot/On-Demand, after initial GPU vCPU quota approval):** Cross-architecture CI verification on NVIDIA A10G / L40S GPUs (`scripts/k1_k3_cloud_suite.sh`, `max-autotune-best`, and zero-repack INT4 kernel optimization).
  > - **Amazon S3:** Immutable storage of audited benchmark JSON artifacts, cryptographic `source_tree_sha256` manifests, and reproducible ledgers for design-partner evaluation.
  > - **Amazon Bedrock:** Cross-family adversarial code auditing and multi-model kernel synthesis in our R&D search pipeline.
  > - **Estimated Initial Burn (`[HIPÓTESIS]`):** ~$250–$400/month across single-GPU `g5`/`g6e` Spot runs + Bedrock auditing + S3 artifact hosting during our 60-day pilot phase.

---

## 5. Paused / Omitted Program — NVIDIA Inception

- **Status:** **PAUSED / OMITTED** under CEO permanent rule (2026-12-02: no new company incorporation — neither S.A.S. Ecuador nor Delaware C-Corp).
- **Reason:** NVIDIA Inception requires a legally incorporated corporate entity. If Martin decides to incorporate in the future, the audited A100 K1–K3 pack above can be reused immediately.

---

## 6. Operational Timeline (Dec 2 → Dec 7)

1. **Dec 2 (DONE):** Closed P0-1, P0-1b, P0-2, and **P0-3 on `NVIDIA A100-SXM4-40GB`** (`K2 PASS`, `K3 PASS`, `15/15 max-autotune-best`, honest `K1 KILL` `0.9034×` vs vLLM Marlin; `0` protocol violations, $0 extra cloud spend via Colab Pro+ Ultra). Monograph live at `https://zerionstudio.com/exaforge` (P0-3 A100 update **pending deploy after Bar Raiser approval**).
2. **Dec 2–4 (NEXT — CEO Action):** Submit **Google for Startups Cloud Program — Start Tier ($2,000)** and **AWS Activate Founders ($1,000)** using `https://zerionstudio.com/exaforge` + `martin@zerionstudio.com` + RUC `1715063614001` (and request AWS `g5`/`g6e` GPU vCPU quota).
3. **CI Gate:** Run `python3 -I scripts/audit_docs_vs_json.py` (all 9 root docs PASS, 0 violations) before pasting into any portal.
