# EXAFORGE v2.2 — Cross-Silicon Technical Audit, P0-3 A100 K1–K3 Results & Honest Limitations Report

> **Audited Provenance (Zero-Smoke / Hostile-Diligence Ready):** Every numeric metric with units (`tok/s`, `ms`, `MB`, `GB/s`, `%`, `×`) in this report is reproduced verbatim from audited JSON artifacts under [`data/a100_k1_k3/`](data/a100_k1_k3/), [`data/a100/`](data/a100/), and [`data/`](data/) and verified automatically via `python3 -I scripts/audit_docs_vs_json.py`:
> - **PRIMARY P0-3 Datacenter A100-40GB K1–K3 Suite (`commit b280269`, `0` protocol violations):** [`data/a100_k1_k3/k1_k3_verdict_nvidia_a100_sxm4_40gb.json`](data/a100_k1_k3/k1_k3_verdict_nvidia_a100_sxm4_40gb.json), [`data/a100_k1_k3/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json`](data/a100_k1_k3/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json), [`data/a100_k1_k3/hf_real_llm_k3_m1_nvidia_a100_sxm4_40gb.json`](data/a100_k1_k3/hf_real_llm_k3_m1_nvidia_a100_sxm4_40gb.json), [`data/a100_k1_k3/hf_real_llm_k3_m4_nvidia_a100_sxm4_40gb.json`](data/a100_k1_k3/hf_real_llm_k3_m4_nvidia_a100_sxm4_40gb.json), [`data/a100_k1_k3/verified_report_max_autotune_nvidia_a100_sxm4_40gb.json`](data/a100_k1_k3/verified_report_max_autotune_nvidia_a100_sxm4_40gb.json)
> - **P0-2 Symmetric `lm_head` + 512-Token Prefill Audit (RTX 5060 `sm_120`):** [`data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json`](data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json) (10 trials, `95%` CI, `git_dirty: true` pre-commit anchored to `14183b7`)
> - **Cross-Silicon Sweeps & Synthetic MoE:** [`data/a100/datacenter_int4_sweep_nvidia_a100_sxm4_80gb.json`](data/a100/datacenter_int4_sweep_nvidia_a100_sxm4_80gb.json), [`data/datacenter_int4_sweep_nvidia_geforce_rtx_5060_laptop_gpu.json`](data/datacenter_int4_sweep_nvidia_geforce_rtx_5060_laptop_gpu.json), [`data/production_int4_comparison.json`](data/production_int4_comparison.json), [`data/a100/production_int4_nvidia_a100_sxm4_80gb.json`](data/a100/production_int4_nvidia_a100_sxm4_80gb.json), [`data/a100/e2e_cg_nvidia_a100_sxm4_80gb.json`](data/a100/e2e_cg_nvidia_a100_sxm4_80gb.json), [`data/e2e_benchmark_v1.json`](data/e2e_benchmark_v1.json)
> - **Early Unattended Blind `ScalingIntelligence/KernelBench` Prototype & Local Optimizer:** [`data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json`](data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json), [`data/optimize_opt_unseen_gemma3_softcap_attn_report.json`](data/optimize_opt_unseen_gemma3_softcap_attn_report.json)

---

## 1. Executive Summary & Provenance Disclosures

EXAFORGE is a **Verified Zero-Repack INT4 GPU Inference Runtime (`exaforge.accelerate_hf`, native CUDA PTX via NVRTC + Triton) & Hermetic Anti-Cheat Kernel Verifier**, paired with an early-stage multi-island search prototype (`exaforge/core/optimizer.py`).

**Upfront Provenance & Methodological Disclosures:**
1. **`g029_i3` Kernel Provenance (`data/ledger.jsonl:113`):** `fused_int4_dequant_gemv_g029_i3` has `parent_id: null`, `primitives_used: []`, and `0` LLM transcripts. `g029_i3` is an **expert-written CUDA PTX kernel verified by EXAFORGE's hermetic harness** (no autonomous lineage).
2. **P0-3 A100-40GB Verdict (`commit b280269`, `0` protocol violations):** **K2 PASS** (`1.0487×` vs `torch.compile(torchao, mode="max-autotune-no-cudagraphs")`), **K3 PASS** (`119.03 tok/s` symmetric `Qwen2.5-7B-Instruct`, `56.83 ms` vs `415.50 ms` `torchao` TTFT, `-324.8 MB` less VRAM), **15/15 `max-autotune-best` PASS** (`1.9979×`), and **honest K1 KILL** (`0.9034×` vs real repacked `vLLM 0.34.0` `marlin_gemm`, `1/7` shapes won at `1.081×`). Recorded on Colab A100 with `git_dirty: true` (`.venv`/untracked files) and `source_tree_sha256` (`3278cae8...`) verified bit-for-bit against `b280269`.
3. **Roadmap Hardware Scope:** Zero H100/H200/B200/GB200 or FP4/NVFP4 JSON runs exist on disk; all remain strictly roadmap targets.

---

## 2. Primary P0-3 Datacenter A100-SXM4-40GB K1–K3 Audit (`commit b280269`)

### 2.1 K2 PASS & K1 KILL — 7-Shape Interleaved Cold-L2 Showdown (`100` replays × `200` samples)
Audited in [`data/a100_k1_k3/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json`](data/a100_k1_k3/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json) (`NVIDIA A100-SXM4-40GB`, empirical `1,347.37 GB/s` HBM2e, `128 MB` cold-L2 eviction vs `40 MB` L2, `0` protocol violations, `vllm 0.34.0`, `torchao 0.18.0`, `bitsandbytes 0.50.2`):

| Baseline (7 LLM Shapes, Interleaved Cold-L2, `g29.run_kernel`) | EXAFORGE Geomean (`95%` Paired CI) | Verdict / Notes |
| --- | :---: | --- |
| **`torch.compile(torchao 0.18.0, mode="max-autotune-no-cudagraphs")`** | **`1.0487×`** `[1.0481, 1.0488]` | **K2 PASS** (won 5/7 shapes; peak `1.296×` on 70B FFN M=4; lost 2/7: `0.931×` 8B FFN M=1, `0.838×` 70B Attn M=1) |
| **Meta `aten::_weight_int4pack_mm` (`tinygemm`)** | **`1.2377×`** | Won 7/7 shapes |
| **`bitsandbytes 0.50.2` NF4** | **`2.0936×`** | Won 7/7 shapes |
| **NVIDIA `cuBLAS FP16 F.linear`** | **`2.8045×`** | Won 7/7 shapes |
| **Real `vLLM 0.34.0` `marlin_gemm` (offline-repacked)** | **`0.9034×`** `[0.9031, 0.9035]` | **K1 KILL** (`1/7` shapes won: beats Marlin only on shape 1 `Qwen2.5-7B QKV` at `1.081×`; `1,207.8` vs `1,265.6 GB/s` on 70B FFN M=1; `1,141.0` vs `1,269.29 GB/s` on 70B FFN M=4) |

- **Peak EXAFORGE Bandwidth:** **`1,207.8 GB/s`** (**`89.64%`** of empirical `1,347.37 GB/s` HBM2e roofline) on `Llama-3-70B FFN M=1` (`N=28672, K=8192`).
- **Positioning Decision:** Zero-repack INT4 reaches **`~90.3%`** of repacked vLLM Marlin without offline weight repacking while beating `torchao_int4_compile`, `tinygemm`, `bitsandbytes`, and `cuBLAS FP16`. All Marlin-win claims are retired.

### 2.2 K3 PASS — Symmetric `Qwen/Qwen2.5-7B-Instruct` (`lm_head` Excluded in Both, 512t Prompt, 10 Trials)
Audited in [`data/a100_k1_k3/hf_real_llm_k3_m1_nvidia_a100_sxm4_40gb.json`](data/a100_k1_k3/hf_real_llm_k3_m1_nvidia_a100_sxm4_40gb.json) & [`data/a100_k1_k3/hf_real_llm_k3_m4_nvidia_a100_sxm4_40gb.json`](data/a100_k1_k3/hf_real_llm_k3_m4_nvidia_a100_sxm4_40gb.json):

| Backend (`Qwen2.5-7B-Instruct`, A100-40GB, `M=1`, 512t) | Dtype | Symmetric VRAM | 512t Prefill TTFT (`95%` CI) | Decode (`95%` CI) | EXAFORGE Speedup |
| --- | :---: | ---: | ---: | ---: | --- |
| **EXAFORGE INT4 + CG** (`lm_head` excluded) | `FP16` | **`5,463.1 MB`** (`2.67×` vs FP16) | **`56.83 ms`** `[56.59, 57.95]` | **`119.03 tok/s`** `[119.00, 119.06]` (`8.401 ms`) | `cudagraph_exact_token_match: true` |
| `torchao 0.18 INT4 + CG` (`lm_head` excluded, **without `torch.compile`**) | `BF16` | `5,787.9 MB` (`+324.8 MB`) | `415.50 ms` `[415.44, 415.80]` | `99.06 tok/s` `[99.03, 99.08]` | **`1.202×`** (`7.31×` faster TTFT, ratio `0.1368×`) |
| `bitsandbytes NF4 + CG` | `FP16` | `5,352.7 MB` (`-110.4 MB`) | `83.77 ms` `[82.87, 85.83]` | `72.23 tok/s` `[72.19, 72.23]` | **`1.648×`** |
| `HF FP16 + CG` | `FP16` | `14,576.8 MB` | `44.34 ms` `[44.30, 44.38]` | `60.90 tok/s` `[60.90, 60.90]` | **`1.955×`** (`4.606×` vs Eager `25.84 tok/s`) |

- **Batch `M=4` Decode (`512t`, FP16-only):** EXAFORGE **`362.53 tok/s`** `[362.44, 362.72]` (`11.033 ms` TPOT) vs `HF FP16 + CG` `212.03 tok/s` (**`1.710×`**, `3.446×` vs eager `105.2 tok/s`), TTFT **`157.89 ms`** vs FP16 `154.18 ms`.
- **Mandatory Caveats:** (a) `torchao` ran inside the HF CUDA Graph runner **without `torch.compile`** (`BF16` vs EXAFORGE `FP16`; compiled `torchao` is tested in K2); (b) `M=4` is FP16-only; (c) internal ~150-token PPL (`26.7543` vs FP16 `27.3892`) is small-sample noise, NOT superior quality (logit cosine `0.941333` vs `torchao` `0.950762`, `bnb` `0.971872`); (d) recorded with `git_dirty: true` (Colab `.venv`/untracked) and `source_tree_sha256` `3278cae8...` verified bit-for-bit against commit `b280269`.

### 2.3 15-Operator Hermetic Audit (`max-autotune-best` on A100-40GB)
Audited in [`data/a100_k1_k3/verified_report_max_autotune_nvidia_a100_sxm4_40gb.json`](data/a100_k1_k3/verified_report_max_autotune_nvidia_a100_sxm4_40gb.json) (18 OOD tests/task, exact FP32 oracle with TF32 OFF, 64 MB L2 flush, `compile_modes_observed: ["max-autotune-best"]`):
- **All 15 Operators:** **`15/15 PASS`**, **`1.9979×`** geomean vs `max-autotune-best`, **`4.1369×`** vs eager, **`42.82%`** mean RF (`47.62%` median RF).
- **KernelBench 10/10:** **`10/10 PASS`**, **`1.7028×`** geomean vs `max-autotune-best`, **`2.6601×`** vs eager, `42.68%` mean RF *(vs public reference `0.88×` / `23.5%` RF)*.

---

## 3. P0-2 Symmetric `lm_head` + 512-Token Prefill Benchmark (RTX 5060 `sm_120`, Commit `14183b7`)

Audited in [`data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json`](data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json) (`Qwen/Qwen2.5-1.5B-Instruct`, `M=1`, 512-token prompt, 128 new tokens, 10 trials, `lm_head` symmetrically excluded; `git_dirty: true` pre-commit anchored to commit `14183b7`):

| Backend (`Qwen2.5-1.5B-Instruct`, RTX 5060, `M=1`, 512t) | Compute Dtype | Weight-Only VRAM (`memory_allocated`) | 512t Prefill TTFT (`95%` CI) | Decode (`95%` CI) | ~150t PPL (`ΔPPL`) | EXAFORGE Decode Ratio |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| **EXAFORGE INT4 + CG** (`lm_head` excluded) | `FP16` | **`1,171.7 MB`** (`2.52×` vs FP16) | **`101.87 ms`** `[100.15, 103.42]` | **`114.27 tok/s`** `[114.13, 114.44]` | `45.338` (`+6.28`) | `cudagraph_exact_token_match: true` |
| `torchao 0.18 INT4 + CG` (`lm_head` excluded, **without `torch.compile`**) | `BF16` | `1,340.0 MB` (`+168.3 MB`) | `321.88 ms` `[320.08, 323.76]` | `95.18 tok/s` `[95.05, 95.35]` | `46.0435` (`+6.985`) | **`1.201×`** *(K-padding caveat below)* |
| `bitsandbytes NF4 + CG` | `FP16` | `1,137.6 MB` | `118.82 ms` `[116.48, 121.24]` | `83.97 tok/s` `[83.92, 84.04]` | `43.8719` (`+4.8134`) | **`1.361×`** |
| `HF FP16 + CG` | `FP16` | `2,953.4 MB` | `95.17 ms` `[94.38, 95.58]` | `54.12 tok/s` `[54.0, 54.16]` | `39.0585` (`0.0`) | **`2.111×`** (`2.152×` vs Eager `53.11 tok/s`) |

*RTX 5060 Caveats:* `torchao 0.18` applies `find_multiple(K, 1024)` adding `+24.4%` INT4 bytes (`~1.146×` / `~1.15×` total byte ratio including tied `445.1 MB` `lm_head`), explaining `~1.15×` of `1.201×` and leaving `~1.05×` kernel+fusion gain; `torchao` ran **without `torch.compile`** (`BF16` vs `FP16`); `101.87 ms` TTFT is `+7.0%` (`1.0704×`) parity vs FP16 `95.17 ms` (`3.16×` faster than `torchao` `321.88 ms`); post-load weight-only `memory_allocated`; ~150-token PPL `ΔPPL +6.28` (`+16.1%`, comparable to `torchao`, NOT lossless).

---

## 4. Additional Cross-Silicon Sweeps & Synthetic MoE Decode

- **4-Shape CUDAGraph INT4 GEMV (`g029_i3`, single-replay `1.024 µs` tick):**
  - `A100-SXM4-80GB` ([`datacenter_int4_sweep`](data/a100/datacenter_int4_sweep_nvidia_a100_sxm4_80gb.json)): **`1.351×`** vs `tinygemm`, **`1.067×`** vs `torchao_int4_compile`, **`2.064×`** vs `bnb NF4`, **`2.153×`** vs `cuBLAS FP16`; mean graph BW **`597.86 GB/s`** (`36.05%` of `1,658.72 GB/s`).
  - `RTX 5060` ([`datacenter_int4_sweep`](data/datacenter_int4_sweep_nvidia_geforce_rtx_5060_laptop_gpu.json)): **`1.281×`** vs `tinygemm`, **`1.048×`** vs `torchao_int4_compile`, **`2.338×`** vs `bnb NF4`, **`3.105×`** vs `cuBLAS FP16`; mean graph BW **`256.28 GB/s`** (`77.42%` RF).
- **Cross-Silicon Transfer (`g025_i3`):** Untouched 26-SM `g025_i3` ([`production_int4`](data/a100/production_int4_nvidia_a100_sxm4_80gb.json)) averaged `271.57 GB/s` (`16.4%` HBM2e, `0.566×` vs `tinygemm`) on 108-SM `A100-80GB` until target-native `g029_i3` inverted it to `1.351×`.
- **Synthetic 8-Layer MoE + INT4 Decoder (`1.66B`, `865.6 MB`):**
  - `A100-80GB` ([`e2e_cg`](data/a100/e2e_cg_nvidia_a100_sxm4_80gb.json)): `M=1` **`522.79 tok/s`** (`5.489×` vs `compile_cudagraph`) · `M=4` **`1,819.42 tok/s`** (`5.319×`) · `cos = 1.0`.
  - `RTX 5060` ([`e2e_benchmark_v1`](data/e2e_benchmark_v1.json)): `M=1` CG **`259.23 tok/s`** (`11.159×` vs `compile_cudagraph`, `94.287×` vs eager) · `M=4` eager **`738.98 tok/s`** (`9.621×` vs compile; CG `387.94 tok/s` = `4.727×`) · `cos = 1.0`.

---

## 5. Early Unattended Blind `ScalingIntelligence/KernelBench` & Local Optimizer Prototypes

- **Blind `ScalingIntelligence/KernelBench` (`12` tasks, `3` gens, 8 GB RTX 5060, `gemini-3-flash-preview` / `gemini-3.1-flash-lite`, [`summary.json`](data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json)):**
  - `9/12` executable (`3/12` giant-tensor OOM skipped); Pass rate `55.6%` → `55.6%` → **`88.9%` (`8/9`)**; `1.0273×` vs eager; **`geomean_vs_compile = 0.8511×`** (`0.8387×` custom-only); **`mean_roofline_pct = 11.42%`**; **`1/9` (`11.1%`)** beat `torch.compile` (`1.258×` on unseen L3 `1_MLP`, `185.0 GB/s`).
- **Local Zero-Hardcoding Optimizer (`--backend local`, [`optimize_opt_unseen_gemma3_softcap_attn_report.json`](data/optimize_opt_unseen_gemma3_softcap_attn_report.json)):** Passed 18/18 OOD checks (`0.4398 ms` vs `0.5004 ms` compile = `1.2473×` / `4.4711×` eager).

---

## 6. Next Datacenter Roadmap (`H100` / `B200` Targets — Zero Runs on Disk Yet)

```bash
# Single-command anti-cheat datacenter validation (A100 completed; H100 / B200 roadmap)
bash scripts/k1_k3_cloud_suite.sh
```
Next engineering steps: close the ~9.7% K1 gap to repacked Marlin on A100/H100 while preserving zero offline weight repacking, run `scripts/k1_k3_cloud_suite.sh` on H100 (`sm_90a`) and B200 (`sm_100a`), and evaluate roadmap FP4/NVFP4 kernels.
