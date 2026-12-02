# EXAFORGE — Seed Investment Memo (Zero-Smoke Verified Edition)

**Category:** AI Systems Infrastructure — Verified Quantized GPU Inference Runtime & Hermetic Kernel Verification  
**Product Today:** Zero-Repack INT4 LLM Inference Runtime (`exaforge.accelerate_hf`, native CUDA PTX + Triton) + Incorruptible Anti-Cheat Kernel Verifier (`exaforge/domains/gpu_kernels/verifier.py`)  
**Audited Silicon Today:** NVIDIA Blackwell (`sm_120`, RTX 5060 Laptop) & Datacenter Ampere (`sm_80`, `A100-SXM4` 80GB & 40GB) · *Roadmap targets (not yet benchmarked):* Hopper (`sm_90a` H100), Blackwell Datacenter (`sm_100a` B200), AMD ROCm  
**Repository & Reproducible Audit:** `Inova117/exaforge` *(private until datacenter K1–K3 suite closes; every metric below verified programmatically via `python3 -I scripts/audit_docs_vs_json.py`)*

---

## 1. The Thesis: Verified Silicon Efficiency Without Repacking or Benchmark Smoke

AI inference teams running open-weight LLMs (`Qwen`, `Llama`, `DeepSeek`, `Mistral`) lose material GPU throughput on memory-bound quantized decode (`INT4`) and non-standard fusions, while vendor libraries impose rigid offline 4D weight repacking, padding penalties (`torchao` `find_multiple(K, 1024)`), or opaque architecture lock-in (`mslk` / `cutlass_90a` extensions failing on new `sm_120` silicon).

At the same time, public LLM-generated GPU kernels struggle under strict verification: the external reference baseline recorded in `data/verified_report_v1.json` (`public_reference_sota` for `KernelBench-Verified`, external summary `[HIPÓTESIS]`) cites **`23.5%` hardware roofline** and **`0.88×` geomean speedup** vs properly configured PyTorch.

**EXAFORGE** attacks this from the ground up with two defensible, immediately verifiable engineering pillars — and zero premature hype:
1. **Zero-Repack Verified INT4 Runtime (`exaforge/runtime/`):** Native CUDA C++/PTX compiled directly via NVRTC + CUDA Driver API (zero system `nvcc`), operating on standard row-major `(N, K/2)` weights with optional fused bias, fused Triton RMSNorm, fused Triton INT4→FP16 prefill, and `StaticCache` CUDA Graph capture via a 1-line API (`exaforge.accelerate_hf(model)`).
2. **Incorruptible Hermetic Anti-Cheat Verifier (`exaforge/domains/gpu_kernels/verifier.py` + `scripts/k1_k3_cloud_suite.sh`):** Isolated subprocess per candidate, exact FP32 numerical oracle (`allow_tf32=False`), fair speed baselines (`allow_tf32=True`, patched to `max-autotune-best` in commit `14183b7`), physical 64 MB L2 cache flushing, 18 OOD shape/distribution checks per operator, cryptographic `source_tree_sha256` provenance, and round-robin interleaved 95% CI gates.
3. **Long-Term Option Value (Early R&D Prototype, Not Current Moat):** A domain-agnostic MAP-Elites multi-island search core (`exaforge/core/optimizer.py`) plugged into our hermetic verifier to automate cross-silicon kernel adaptation as datacenter compute scales.

---

## 2. Audited Technical Evidence (100% Traced to `data/` and `data/a100/`, All Caveats Disclosed)

### 2.1 Symmetric `lm_head` + 512-Token Prefill Benchmark (RTX 5060 Blackwell `sm_120`, Commit `14183b7`)
Audited in `data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json` (`Qwen/Qwen2.5-1.5B-Instruct`, `M=1`, 512-token prompt, 128 new tokens, 10 trials in 1 process, `lm_head` excluded symmetrically on both EXAFORGE and `torchao`; recorded pre-commit with `git_dirty: true`, `source_tree_sha256` `ea611f3b...` anchored to commit `14183b7`):

- **Decode (`M=1`, CUDA Graph, `95%` CI):** EXAFORGE **`114.27 tok/s`** `[114.13, 114.44]` vs `torchao 0.18 INT4 + CG` (`BF16`, **without `torch.compile`**) **`95.18 tok/s`** `[95.05, 95.35]` = **`1.201×`** (non-overlapping CI; `1.361×` vs `bnb NF4 + CG` `83.97 tok/s`; `2.111×` vs `HF FP16 + CG` `54.12 tok/s`).
  - *Decomposition caveat (Bar Raiser audit):* `torchao 0.18` applies `find_multiple(K, 1024)` (`1536→2048`, `8960→9216`), adding **`+24.4%` INT4 weight bytes** (`~1.146×` / `~1.15×` total byte ratio including tied `445.1 MB` `lm_head`). Roughly `~1.15×` of the `1.201×` speedup comes from avoiding K-padding; residual kernel+fusion advantage is **`~1.05×`** and does not extrapolate to `K % 1024 == 0` models.
- **512-Token Prefill TTFT:** EXAFORGE **`101.87 ms`** (`+7.0%` / `1.0704×` vs `HF FP16 + CG` **`95.17 ms`** — dequantize + cuBLAS parity, NOT accelerated prefill) and **`3.16×`** faster than `torchao` tinygemm prefill **`321.88 ms`** (`ratio = 0.3165×`).
- **Weight-Only VRAM & Quality:** Post-load weight-only `memory_allocated` (excluding KV cache/activations) is **`1,171.7 MB`** vs `torchao` **`1,340.0 MB`** (`-168.3 MB`), `bnb NF4` `1,137.6 MB`, `HF FP16` `2,953.4 MB` (`2.52×`). Directional ~150-token PPL (not WikiText-2): EXAFORGE `45.338` (`ΔPPL +6.28` / `+16.1%` vs FP16 `39.0585`), `torchao` `46.0435`, `bnb` `43.8719`.

### 2.2 Historical Datacenter A100 Benchmarks & Full Honest Accounting
- **Real `Qwen/Qwen2.5-7B-Instruct` on `A100-SXM4-40GB` (commit `69ae2e3`, `data/a100/hf_real_llm_qwen25_7b_m1_nvidia_a100_sxm4_40gb.json` & `data/a100/hf_real_llm_qwen25_7b_m4_nvidia_a100_sxm4_40gb.json`):**
  - `M=1` CG: **`140.8 tok/s`** (`7.102 ms` TPOT) = `1.182×` vs `torchao INT4 + CG` (`119.1 tok/s`), `1.680×` vs `bnb NF4 + CG` (`83.83 tok/s`), `2.106×` vs `HF FP16 + CG` (`66.86 tok/s`), `5.384×` vs `HF FP16 Eager`. `M=4` CG: **`536.51 tok/s`** (`2.066×` vs `HF FP16 + CG`, FP16-only comparison).
  - *Mandatory caveats:* (1) In commit `69ae2e3`, `torchao` quantized `lm_head` while EXAFORGE did not — an **`lm_head` asymmetry** biasing `1.182×`, VRAM (`5,470.1 MB` EXAFORGE vs `5,075.0 MB` `torchao` = `+395.1 MB`, and `5,338.7 MB` `bnb`), and PPL; (2) internal ~150-token PPL (`26.749` vs FP16 `27.3892`) is **small-sample noise** (logit cosine `0.9411` matches `torchao` `0.9395`/`0.940` and trails `bnb` `0.9719`); (3) historical A100 TTFT was **`221.03 ms`** (`M=1`, `3.86×` slower than `torchao` `57.23 ms`) and **`238.93 ms`** (`M=4`) prior to fused Triton prefill.
- **Expert-Written CUDA PTX INT4 GEMV (`g029_i3`, `parent_id=null` in `data/ledger.jsonl:113`, verified by EXAFORGE — NOT autonomously discovered):**
  - `A100-SXM4-80GB` (`data/a100/datacenter_int4_sweep_nvidia_a100_sxm4_80gb.json`): **`1.351×`** vs Meta `aten::tinygemm`, **`1.067×`** vs `torchao_int4_compile`, **`2.064×`** vs `bnb_nf4`, **`2.153×`** vs `cuBLAS FP16`; mean graph BW **`597.86 GB/s`** (`36.05%` of `1,658.72 GB/s`).
  - `A100-SXM4-40GB` 7-shape sweep (`data/a100/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json`): **`1.261×`** vs `tinygemm`, **`1.065×`** vs `torchao_int4_compile`, peaking at **`954.26 GB/s`** (`70.81%` of `1,347.65 GB/s` on `Llama-3-70B FFN M=4`). *Losses & gaps:* lost vs `torchao_int4_compile` on `70B M=1` (`0.947×` Attn, `0.932×` FFN); **`vllm_marlin_int4` was `available: false`** (`ModuleNotFoundError: requests`); single-replay timing (`1.024 µs` tick, no 95% CI yet).
- **End-to-End 8-Layer MoE + INT4 Synthetic Decoder (`1.66B`, `865.6 MB`):**
  - `A100-SXM4-80GB` (`data/a100/e2e_cg_nvidia_a100_sxm4_80gb.json`): `M=1` **`522.79 tok/s`** (`5.489×` vs `compile_cudagraph`), `M=4` **`1,819.42 tok/s`** (`5.319×` vs `compile_cudagraph`), `cos = 1.0`.
  - `RTX 5060` (`data/e2e_benchmark_v1.json`): `M=1` CG **`259.23 tok/s`** (`11.159×` vs `compile_cudagraph`), `M=4` eager **`738.98 tok/s`** (`9.621×` vs compile; CG `387.94 tok/s` = `4.727×`), `cos = 1.0`.
- **15-Operator Audit & Early Blind KernelBench Prototype:**
  - `A100-80GB` (`data/a100/verified_report_nvidia_a100_sxm4_80gb.json`, `torch.compile(mode="default")`): `15/15 PASS`, **`2.2519×`** vs `torch.compile(mode="default")`, **`3.8265×`** vs eager (`37.65%` mean RF).
  - Blind `ScalingIntelligence/KernelBench` (`data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json`, 8 GB RTX 5060, 3 gens): **`8/9` executable PASS (`88.9%`)**, `1.0273×` vs eager, **`0.8511×` vs `torch.compile`** (`1/9` = `11.1%` beating compile at `1.258×` on L3 `1_MLP`, `11.42%` mean RF). This proves autonomous search is currently an R&D prototype that requires datacenter GPUs and frontier models before making discovery-platform claims.

---

## 3. Immediate Technical Milestones (Before Institutional Outreach)

We are gating public launch and institutional VC outreach behind hard, automated Kill Criteria executed via `scripts/k1_k3_cloud_suite.sh` on datacenter A100/H100 (budget approved by CEO):
- **K1 (vLLM Marlin Head-to-Head):** Run real `vllm._custom_ops.gptq_marlin_gemm` on 7B/8B (`N=14336`)/70B shapes; if we lose to Marlin at `M=1`, retire all Marlin-parity positioning.
- **K2 (Cold-L2 Interleaved 95% CI):** 100 replays × 200 randomized round-robin rounds with physical cold-L2 verification and paired bootstrap 95% CI against `torch.compile(torchao, mode="max-autotune")`.
- **K3 (Symmetric 7B 512-Token Prefill & Decode on Datacenter A100/H100):** Verify symmetric `lm_head` exclusion (`> 1.05×` non-overlapping CI vs `torchao`) and 512-token TTFT (`<= 1.50×` `torchao`, targeting parity with FP16).

---

## 4. Go-To-Market & Capital Plan (`[HIPÓTESIS]`)

1. **Wedge Product (Months 1–12 `[HIPÓTESIS]`):** Enterprise INT4 inference runtime (`exaforge.accelerate_hf` + custom kernel bring-up) and hermetic CI verification suite for AI inference teams running open-weight LLMs on NVIDIA Ampere/Hopper/Blackwell (pricing: annual enterprise license + verified compute-savings share `[HIPÓTESIS]`).
2. **Hardware Portability Expansion (Months 12–24 `[HIPÓTESIS]`):** Extend the NVRTC/Triton + hermetic verifier stack to H100/B200 (roadmap FP4/NVFP4 kernels) and non-NVIDIA accelerators (AMD ROCm / custom ASICs).
3. **Capital Roadmap (`[HIPÓTESIS]`):**
   - **Immediate (Non-Dilutive Grants, 0% equity):** NVIDIA Inception, Google for Startups Cloud Program (Start Tier `$2,000` -> Scale AI Track post-funding), AWS Activate Founders (`$1,000`–`$5,000`) — see `GRANTS_SUBMISSION_PACK.md`.
   - **Pre-Seed / Seed Raise (`[HIPÓTESIS]`):** Size calibrated to datacenter K1–K3 results and initial design-partner LOIs, allocated across dedicated H100/B200 verification compute (half), founding CUDA/compiler systems engineers (roughly one-third), and design-partner deployment infrastructure (remainder).

**Contact:** Martin · `github.com/Inova117/exaforge` *(audited JSON bundle, `scripts/audit_docs_vs_json.py`, and 1-command reproduction available upon request).*
