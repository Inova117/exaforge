# EXAFORGE — Seed Investment Memo (Zero-Smoke Verified Edition)

**Category:** AI Systems Infrastructure — Verified Quantized GPU Inference Runtime & Hermetic Kernel Verification  
**Product Today:** Zero-Repack INT4 LLM Inference Runtime (`exaforge.accelerate_hf`, native CUDA PTX + Triton) + Incorruptible Anti-Cheat Kernel Verifier (`exaforge/domains/gpu_kernels/verifier.py`)  
**Audited Silicon Today:** Datacenter Ampere (`sm_80`, `A100-SXM4` 40GB & 80GB) & NVIDIA Blackwell (`sm_120`, RTX 5060 Laptop) · *Roadmap targets (zero runs on disk):* Hopper (`sm_90a` H100), Blackwell Datacenter (`sm_100a` B200), FP4/NVFP4, AMD ROCm  
**Live Product & Audit:** `https://zerionstudio.com/exaforge` · `Inova117/exaforge` *(every metric below verified programmatically via `python3 -I scripts/audit_docs_vs_json.py`)*

---

## 1. The Thesis: Verified Silicon Efficiency Without Repacking or Benchmark Smoke

AI inference teams running open-weight LLMs (`Qwen`, `Llama`, `DeepSeek`, `Mistral`) lose material GPU throughput on memory-bound quantized decode (`INT4`) and non-standard fusions, while vendor libraries impose rigid offline 4D weight repacking (`vLLM Marlin`, `torchao`), padding penalties (`torchao` `find_multiple(K, 1024)`), or opaque architecture lock-in (`mslk` / `cutlass_90a` extensions failing on new `sm_120` silicon).

At the same time, public LLM-generated GPU kernels struggle under strict verification: the external reference baseline recorded in `data/a100_k1_k3/verified_report_max_autotune_nvidia_a100_sxm4_40gb.json` (`public_reference_sota` for `KernelBench-Verified`, external summary `[HIPÓTESIS]`) cites **`23.5%` hardware roofline** and **`0.88×` geomean speedup** vs properly configured PyTorch.

**EXAFORGE** attacks this from the ground up with two defensible, immediately verifiable engineering pillars — and zero premature hype:
1. **Zero-Repack Verified INT4 Runtime (`exaforge/runtime/`):** Native CUDA C++/PTX compiled directly via NVRTC + CUDA Driver API (zero system `nvcc`), operating on standard row-major `(N, K/2)` weights with optional fused bias, fused Triton RMSNorm, fused Triton INT4→FP16 prefill, and `StaticCache` CUDA Graph capture via a 1-line API (`exaforge.accelerate_hf(model)`).
2. **Incorruptible Hermetic Anti-Cheat Verifier (`exaforge/domains/gpu_kernels/verifier.py` + `scripts/k1_k3_cloud_suite.sh`):** Isolated subprocess per candidate, exact FP32 numerical oracle (`allow_tf32=False`), fair speed baselines (`allow_tf32=True`, `max-autotune-best`), physical 64 MB L2 cache flushing, 18 OOD shape/distribution checks per operator, cryptographic `source_tree_sha256` provenance, and round-robin interleaved 95% CI gates.
3. **Long-Term Option Value (Early R&D Prototype, Not Current Moat):** A domain-agnostic MAP-Elites multi-island search core (`exaforge/core/optimizer.py`) plugged into our hermetic verifier to automate cross-silicon kernel adaptation as datacenter compute scales.

---

## 2. Audited Technical Evidence (100% Traced to `data/a100_k1_k3/`, `data/a100/`, and `data/`)

### 2.1 Primary Datacenter A100-40GB K1–K3 Audit (P0-3 · Commit `b280269`, `0` Protocol Violations)
Audited in `data/a100_k1_k3/k1_k3_verdict_nvidia_a100_sxm4_40gb.json` (`NVIDIA A100-SXM4-40GB`, empirical `1,347.37 GB/s` HBM2e, `git_dirty: true` Colab `.venv` with `source_tree_sha256` `3278cae8...` verified bit-for-bit against commit `b280269`):

- **K2 PASS (`data/a100_k1_k3/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json`, `100` replays × `200` interleaved cold-L2 samples):**
  - Geomean **`1.0487×`** (`95%` CI `[1.0481, 1.0488]`) vs `torch.compile(torchao, mode="max-autotune-no-cudagraphs")` across 7 LLM shapes; **`1.2377×`** vs `aten::tinygemm`, **`2.0936×`** vs `bnb NF4`, **`2.8045×`** vs `cuBLAS FP16`. Peak bandwidth **`1,207.8 GB/s`** (`89.64%` RF on `Llama-3-70B FFN M=1`). *(Lost 2/7 shapes vs `torchao`: `0.931×` Llama-3-8B FFN M=1, `0.838×` Llama-3-70B Attn M=1.)*
  - *Kernel provenance (`data/ledger.jsonl:113`):* `g029_i3` has `parent_id: null` and `0` transcripts — it is an **expert-written CUDA PTX kernel verified by EXAFORGE** (no autonomous lineage).
- **K1 KILL (Real `vLLM 0.34.0` `marlin_gemm`, same 7 shapes):**
  - Geomean **`0.9034×`** (`95%` CI `[0.9031, 0.9035]`, **`1/7` shapes won** — beats Marlin only on shape 1 `Qwen2.5-7B QKV` at `1.081×`; `1,207.8` vs `1,265.6 GB/s` on 70B FFN M=1; `1,141.0` vs `1,269.29 GB/s` on 70B FFN M=4).
  - *Honest positioning:* We retired all Marlin-win claims. EXAFORGE is a zero-repack INT4 runtime reaching **`~90.3%`** of repacked vLLM Marlin while beating `FP16`/`bnb`/`torchao` on CUDA Graph `M=1` decode throughput (`119.03` vs `60.90` / `72.23` / `99.06 tok/s`, while FP16 prefill TTFT is faster at `44.34 ms` vs `56.83 ms` and `bnb` VRAM is `5,352.7 MB` vs `5,463.1 MB`).
- **K3 PASS (`data/a100_k1_k3/hf_real_llm_k3_m1_nvidia_a100_sxm4_40gb.json` & `hf_real_llm_k3_m4_nvidia_a100_sxm4_40gb.json`, symmetric `Qwen/Qwen2.5-7B-Instruct`, `lm_head` excluded in both, 512t prompt, 10 trials):**
  - `M=1` CG Decode: EXAFORGE **`119.03 tok/s`** `[119.00, 119.06]` vs `torchao 0.18 + CG` (`BF16`, **without `torch.compile`**) **`99.06 tok/s`** = **`1.202×`**; **`1.648×`** vs `bnb NF4 + CG` (`72.23 tok/s`); **`1.955×`** vs `HF FP16 + CG` (`60.90 tok/s`, `4.606×` vs FP16 eager `25.84 tok/s`).
  - 512t Prefill TTFT: EXAFORGE **`56.83 ms`** vs `torchao` **`415.50 ms`** (**`7.31×`** faster, `ratio = 0.1368×`; FP16 `44.34 ms`, `+28.2%`).
  - Symmetric VRAM: **`5,463.1 MB`** (`2.67×` vs FP16 `14,576.8 MB`) vs `torchao` **`5,787.9 MB`** (`-324.8 MB` less), `bnb NF4` `5,352.7 MB` (`+110.4 MB`).
  - `M=4` CG Decode (512t, FP16-only): **`362.53 tok/s`** vs `HF FP16 + CG` `212.03 tok/s` (**`1.710×`**), TTFT **`157.89 ms`** vs FP16 `154.18 ms`.
  - *Quality caveat:* Internal ~150-token PPL (`26.7543` vs FP16 `27.3892`) is small-sample noise, NOT superior quality (logit cosine `0.941333` vs `torchao` `0.950762`, `bnb` `0.971872`).
- **15-Op `max-autotune-best` Audit (`data/a100_k1_k3/verified_report_max_autotune_nvidia_a100_sxm4_40gb.json`):**
  - **`15/15 PASS`**, **`1.9979×`** geomean vs `max-autotune-best`, **`4.1369×`** vs eager, **`42.82%`** mean RF (`KernelBench 10/10`: **`1.7028×`** compile / **`2.6601×`** eager).

### 2.2 Cross-Silicon RTX 5060 Blackwell (`sm_120`) & Early Blind KernelBench Prototype
- **Symmetric `Qwen/Qwen2.5-1.5B-Instruct` on RTX 5060 (`data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json`, 512t, 10 trials, `git_dirty: true` anchored to `14183b7`):**
  - Decode `M=1` CG: **`114.27 tok/s`** `[114.13, 114.44]` vs `torchao 0.18 + CG` (`BF16`, **without `torch.compile`**) **`95.18 tok/s`** = **`1.201×`** (`1.361×` vs `bnb` `83.97 tok/s`; `2.111×` vs `HF FP16` `54.12 tok/s`). *Decomposition:* `torchao` `find_multiple(K, 1024)` adds `+24.4%` INT4 bytes (`~1.15×` of `1.201×`), leaving `~1.05×` kernel+fusion gain. 512t TTFT **`101.87 ms`** (`+7.0%` parity vs FP16 `95.17 ms`, `3.16×` faster than `torchao` `321.88 ms`); post-load weight-only `memory_allocated` **`1,171.7 MB`** vs `torchao` **`1,340.0 MB`** (`-168.3 MB`).
- **Synthetic 1.66B MoE + INT4 Decoder:** A100-80GB (`data/a100/e2e_cg_nvidia_a100_sxm4_80gb.json`) `M=1` **`522.79 tok/s`** (`5.489×` vs `compile_cudagraph`), `M=4` **`1,819.42 tok/s`** (`5.319×`); RTX 5060 (`data/e2e_benchmark_v1.json`) `M=1` CG **`259.23 tok/s`** (`11.159×`).
- **Early Blind `ScalingIntelligence/KernelBench` Prototype (`data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json`, 8 GB RTX 5060, 3 gens):** **`8/9` executable PASS (`88.9%`)**, `1.0273×` vs eager, **`0.8511×` vs `torch.compile`** (`1/9` = `11.1%` beating compile at `1.258×` on L3 `1_MLP`, `11.42%` mean RF). Autonomous discovery remains an R&D line gated on datacenter compute.

---

## 3. Next Technical Milestones (Post-P0-3)

With A100-40GB K2 PASS, K3 PASS, and 15/15 `max-autotune-best` closed, our next engineering milestones are:
1. **Close the ~9.7% K1 Gap to Repacked Marlin (A100/H100 roadmap):** Investigate warp-level async `cp.async` pipelining and persistent Split-K tuning while preserving zero offline weight repacking.
2. **Hopper (`sm_90a` H100) & Blackwell Datacenter (`sm_100a` B200) Bring-Up (roadmap targets, zero runs on disk yet):** Execute `scripts/k1_k3_cloud_suite.sh` on H100/B200 using non-dilutive cloud credits, plus roadmap FP4/NVFP4 kernels.
3. **Datacenter Blind KernelBench Scaling:** Remove the 8 GB VRAM OOM bottleneck (`3/12` tasks) and measure multi-generation scaling against `max-autotune-best`.

---

## 4. Go-To-Market & Capital Plan (`[HIPÓTESIS]`)

1. **Wedge Product (Months 1–12 `[HIPÓTESIS]`):** Enterprise zero-repack INT4 inference runtime (`exaforge.accelerate_hf` + custom kernel bring-up) and hermetic CI verification suite for AI inference teams running open-weight LLMs on NVIDIA Ampere/Hopper/Blackwell.
2. **Non-Dilutive Compute First (0% Equity, No New Incorporation Required):** **Google for Startups Cloud Program — Start Tier ($2,000)** and **AWS Activate Founders ($1,000)** — see `GRANTS_SUBMISSION_PACK.md` *(NVIDIA Inception paused/omitted under CEO rule against new company incorporation)*.
3. **Institutional Equity / Pre-Seed Raise — OUT OF SCOPE / FROZEN UNDER CEO NO-INCORPORATION RULE (`[HIPÓTESIS]`):** Under Martin's permanent no-incorporation rule (2026-12-02: no S.A.S. Ecuador or Delaware C-Corp), institutional equity rounds requiring a new corporate entity are out of scope; active focus is non-dilutive cloud credits (GCP Start Tier `$2,000`, AWS Activate Founders `$1,000`) and direct technical design-partner pilots.

**Contact:** Martin · `martin@zerionstudio.com` · `https://zerionstudio.com/exaforge` · `github.com/Inova117/exaforge`
