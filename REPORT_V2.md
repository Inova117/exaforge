# EXAFORGE v2.1 — Cross-Silicon Technical Audit, Verified INT4 Runtime & Honest Limitations Report

> **Audited Provenance (Zero-Smoke / Hostile-Diligence Ready):** Every numeric metric with units (`tok/s`, `ms`, `MB`, `GB/s`, `%`, `×`) in this report is reproduced verbatim from audited JSON artifacts under [`data/`](data/) and [`data/a100/`](data/a100/) and verified automatically via `python3 -I scripts/audit_docs_vs_json.py`:
> - **NEW Symmetric `lm_head` + 512-Token Prefill Audit (P0-2, RTX 5060 `sm_120`):** [`data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json`](data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json) (10 trials, `95%` CI, `git_dirty: true` pre-commit with `source_tree_sha256` `ea611f3b...` anchored to commit `14183b7`)
> - **Historical Real LLM `Qwen/Qwen2.5-7B-Instruct` (A100-40GB, commit `69ae2e3`):** [`data/a100/hf_real_llm_qwen25_7b_m1_nvidia_a100_sxm4_40gb.json`](data/a100/hf_real_llm_qwen25_7b_m1_nvidia_a100_sxm4_40gb.json) & [`data/a100/hf_real_llm_qwen25_7b_m4_nvidia_a100_sxm4_40gb.json`](data/a100/hf_real_llm_qwen25_7b_m4_nvidia_a100_sxm4_40gb.json)
> - **Pure-Silicon INT4 Sweeps (`g029_i3` & `g025_i3`):** [`data/a100/datacenter_int4_sweep_nvidia_a100_sxm4_80gb.json`](data/a100/datacenter_int4_sweep_nvidia_a100_sxm4_80gb.json), [`data/datacenter_int4_sweep_nvidia_geforce_rtx_5060_laptop_gpu.json`](data/datacenter_int4_sweep_nvidia_geforce_rtx_5060_laptop_gpu.json), [`data/a100/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json`](data/a100/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json), [`data/production_int4_comparison.json`](data/production_int4_comparison.json), [`data/a100/production_int4_nvidia_a100_sxm4_80gb.json`](data/a100/production_int4_nvidia_a100_sxm4_80gb.json)
> - **End-to-End 8-Layer MoE + INT4 Synthetic Decode:** [`data/e2e_benchmark_v1.json`](data/e2e_benchmark_v1.json) (RTX 5060) & [`data/a100/e2e_cg_nvidia_a100_sxm4_80gb.json`](data/a100/e2e_cg_nvidia_a100_sxm4_80gb.json) / [`data/a100/e2e_benchmark_nvidia_a100_sxm4_80gb.json`](data/a100/e2e_benchmark_nvidia_a100_sxm4_80gb.json) (A100-80GB)
> - **Historical 15-Kernel Hermetic Audits (`mode="default"`):** [`data/verified_report_v1.json`](data/verified_report_v1.json) (RTX 5060) & [`data/a100/verified_report_nvidia_a100_sxm4_80gb.json`](data/a100/verified_report_nvidia_a100_sxm4_80gb.json) (A100-80GB)
> - **Early Unattended Blind `ScalingIntelligence/KernelBench` Prototype:** [`data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json`](data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json)
> - **Local Optimizer Run (`--backend local`):** [`data/optimize_opt_unseen_gemma3_softcap_attn_report.json`](data/optimize_opt_unseen_gemma3_softcap_attn_report.json)

---

## 1. Executive Summary & Provenance Disclosures

EXAFORGE is a **Verified Zero-Repack INT4 GPU Inference Runtime (`exaforge.accelerate_hf`, native CUDA PTX via NVRTC + Triton) & Hermetic Anti-Cheat Kernel Verifier**, paired with an early-stage multi-island search prototype (`exaforge/core/optimizer.py`).

**Upfront Provenance & Methodological Disclosures (War-Room 2026-12-02):**
1. **`g029_i3` Kernel Provenance:** In `data/ledger.jsonl` (line 113), `fused_int4_dequant_gemv_g029_i3` has `parent_id: null`, `primitives_used: []`, and `0` LLM transcripts. `g029_i3` is an **expert-written CUDA PTX kernel verified by EXAFORGE's hermetic harness** (no autonomous lineage).
2. **Historical `lm_head` Asymmetry on A100-40GB (`69ae2e3`):** Our earlier `Qwen/Qwen2.5-7B-Instruct` A100 run quantized `lm_head` in `torchao` while leaving `lm_head` unquantized in EXAFORGE, biasing `1.182×`, VRAM (`5,075.0 MB` vs `5,470.1 MB`), and PPL. This was fixed in commit `14183b7` (`torchao_skip_lm_head_filter`), verified locally on RTX 5060 (Section 2), and queued for datacenter A100/H100 via `scripts/k1_k3_cloud_suite.sh`.
3. **Historical `torch.compile(mode="default")`:** Historical 15-operator reports (`data/verified_report_v1.json` and `data/a100/verified_report_nvidia_a100_sxm4_80gb.json`) used `torch.compile(..., mode="default")` in `verifier.py:184` (patched to `max-autotune-best` in commit `14183b7`).
4. **Pending Datacenter Gates:** Zero H100/B200 JSONs exist on disk yet, and `vllm_marlin_int4` was `available: false` (`ModuleNotFoundError: requests`) in the historical A100-40GB 70B sweep. Both are queued in `scripts/k1_k3_cloud_suite.sh`.

---

## 2. P0-2 Symmetric `lm_head` + 512-Token Prefill Benchmark (RTX 5060 `sm_120`, Commit `14183b7`)

Audited in [`data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json`](data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json) (`Qwen/Qwen2.5-1.5B-Instruct`, `M=1`, 512-token prompt, 128 new tokens, 10 trials in 1 process, `lm_head` symmetrically excluded and verified tied to `embed_tokens` on both EXAFORGE and `torchao`; recorded pre-commit with `git_dirty: true`, `source_tree_sha256` `ea611f3b...` anchored to commit `14183b7`):

| Backend (`Qwen2.5-1.5B-Instruct`, RTX 5060, `M=1`, 512t) | Compute Dtype | Weight-Only VRAM (`memory_allocated`) | 512t Prefill TTFT (`95%` CI) | Decode (`95%` CI) | ~150t PPL (`ΔPPL`) | EXAFORGE Decode Ratio |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| **EXAFORGE INT4 + CG** (`lm_head` excluded) | `FP16` | **`1,171.7 MB`** (`2.52×` vs FP16) | **`101.87 ms`** `[100.15, 103.42]` | **`114.27 tok/s`** `[114.13, 114.44]` | `45.338` (`+6.28`) | `cudagraph_exact_token_match: true` |
| `torchao 0.18 INT4 + CG` (`lm_head` excluded, **without `torch.compile`**) | `BF16` | `1,340.0 MB` (`+168.3 MB`) | `321.88 ms` `[320.08, 323.76]` | `95.18 tok/s` `[95.05, 95.35]` | `46.0435` (`+6.985`) | **`1.201×`** *(K-padding caveat below)* |
| `bitsandbytes NF4 + CG` | `FP16` | `1,137.6 MB` | `118.82 ms` `[116.48, 121.24]` | `83.97 tok/s` `[83.92, 84.04]` | `43.8719` (`+4.8134`) | **`1.361×`** |
| `HF FP16 + CG` | `FP16` | `2,953.4 MB` | `95.17 ms` `[94.38, 95.58]` | `54.12 tok/s` `[54.0, 54.16]` | `39.0585` (`0.0`) | **`2.111×`** (`2.152×` vs Eager `53.11 tok/s`) |

**Mandatory Bar Raiser Salvedades (All 8 Disclosed):**
1. **`torchao 0.18` K-Padding (`find_multiple(K, 1024)`):** On `Qwen2.5-1.5B` (`K=1536→2048`, `8960→9216`), `torchao` pads INT4 weights by **`+24.4%` bytes** (`~1.146×` / `~1.15×` total byte ratio including tied `445.1 MB` `lm_head`). Roughly `~1.15×` of the `1.201×` decode win is explained by avoiding K-padding; residual kernel+fusion advantage is **`~1.05×`** and does not generalize to `K % 1024 == 0` shapes.
2. **Without `torch.compile`:** `torchao` ran inside `ExaforgeStaticDecodeRunner` CUDA Graph **without `torch.compile`**; compiled `torchao` (`max-autotune`) is evaluated in K2 (`scripts/k1_k3_cloud_suite.sh`).
3. **Compute Dtype:** `torchao` uses `BF16` (`tile_packed_to_4d` requirement); EXAFORGE and `HF FP16` use `FP16`.
4. **K-C Prefill Interpretation:** `101.87 ms` TTFT is **`+7.0%` (`1.0704×`) slower than FP16 (`95.17 ms`)** — parity via fused Triton dequantize + cuBLAS, NOT accelerated prefill — and **`3.16×`** faster than `torchao` tinygemm prefill (`321.88 ms`, `ratio = 0.3165×`).
5. **Scope:** Single RTX 5060 Laptop GPU, `M=1`, 1.5B, 512 prompt / 128 new tokens, 10 trials in 1 single process (confidence intervals do not capture cross-run variance).
6. **Quality:** ~150-token single-passage PPL (not WikiText-2): EXAFORGE `ΔPPL +6.28` (`+16.1%`), `torchao` `+6.985`, `bnb NF4` `+4.8134` (comparable quality to `torchao`, NOT lossless).
7. **VRAM Definition:** `torch.cuda.memory_allocated` immediately post-load — weight-only, excluding peak allocations, KV cache, and activations.
8. **Provenance:** `git_dirty: true` at capture time; `source_tree_sha256` (`ea611f3b...`) matches commit `14183b7` bit-for-bit.

---

## 3. Historical Real LLM `Qwen/Qwen2.5-7B-Instruct` on `A100-SXM4-40GB` (Commit `69ae2e3`)

Reproduced verbatim from [`data/a100/hf_real_llm_qwen25_7b_m1_nvidia_a100_sxm4_40gb.json`](data/a100/hf_real_llm_qwen25_7b_m1_nvidia_a100_sxm4_40gb.json) & [`data/a100/hf_real_llm_qwen25_7b_m4_nvidia_a100_sxm4_40gb.json`](data/a100/hf_real_llm_qwen25_7b_m4_nvidia_a100_sxm4_40gb.json):

| Backend (`Qwen/Qwen2.5-7B-Instruct`, A100-40GB, commit `69ae2e3`) | VRAM | ~150t PPL *(noise caveat)* | Logit Cos vs FP16 | Prefill TTFT (`M=1` CG) | `M=1` Decode (CG / Eager) | `M=4` Decode (CG / Eager) | EXAFORGE Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **EXAFORGE INT4 + CG** (`lm_head` unquantized) | `5,470.1 MB` (`2.66×` vs FP16) | `26.749` | `0.9411` | **`221.03 ms`** (`M=4`: `238.93 ms`) | **`140.8 tok/s`** (`7.102 ms`) / `24.16 tok/s` | **`536.51 tok/s`** (`7.456 ms`) / `96.77 tok/s` | `cudagraph_exact_token_match: true` |
| `torchao 0.18 INT4 + CG` *(quantized `lm_head`)* | **`5,075.0 MB`** (`-395.1 MB`) | `29.4658` | `0.9395` | `57.23 ms` | `119.1 tok/s` / `17.87 tok/s` | — | `1.182×` CG *(asymmetric `lm_head`)* |
| `bitsandbytes 0.50 NF4 + CG` | `5,338.7 MB` (`-131.4 MB`) | `28.678` | `0.9719` | `70.3 ms` | `83.83 tok/s` / `16.7 tok/s` | — | `1.680×` CG / `8.431×` Eager |
| HuggingFace FP16 | `14,568.6 MB` | `27.3892` | `1.0000` | `37.35 ms` | `66.86 tok/s` / `26.15 tok/s` | `259.73 tok/s` / `102.07 tok/s` | `2.106×` CG / `5.384×` Eager (`M=4`: `2.066×` / `5.256×`, FP16-only) |

*Historical Caveats:* (a) **Methodological `lm_head` asymmetry:** `torchao` quantized `lm_head` while EXAFORGE kept it unquantized in commit `69ae2e3`, biasing `1.182×`, VRAM (`5,470.1` vs `5,075.0 MB`), and PPL; (b) **Small-sample PPL noise:** INT4 PPL (`26.749`) < FP16 (`27.3892`) on a single ~150-token passage is **noise**, NOT quality superiority (logit cosine `0.9411` matches `torchao` `0.9395`/`0.940`); (c) **Prefill TTFT** on A100 was `221.03 ms` (`3.86×` slower than `torchao` `57.23 ms`) and `238.93 ms` (`M=4`) prior to fused Triton prefill on A100; (d) `M=4` compared against FP16 only.

*(Historical 28-token RTX 5060 run [`data/hf_real_llm_qwen_qwen2_5_1_5b_instruct_nvidia_geforce_rtx_5060_laptop_gpu.json`](data/hf_real_llm_qwen_qwen2_5_1_5b_instruct_nvidia_geforce_rtx_5060_laptop_gpu.json): `135.24 tok/s`, `22.52 ms` TTFT vs `22.32 ms` `torchao` / `20.35 ms` FP16, `1,172.2 MB` VRAM vs `1,496.6 MB` `torchao`, `1.016×` vs `torchao + CG` — subject to the same pre-`14183b7` `lm_head` asymmetry and superseded by the symmetric 512-tok 10-trial audit in Section 2).*

---

## 4. Pure-Silicon INT4 GEMV (`g029_i3` & `g025_i3` — Zero Offline 4D Repacking)

### 4.1 `g029_i3` CUDA PTX (`parent_id=null` in `data/ledger.jsonl:113`, Expert-Written & Verified by EXAFORGE)
- **Datacenter `A100-SXM4-80GB` (`1,658.72 GB/s`, 4 shapes, [`data/a100/datacenter_int4_sweep_nvidia_a100_sxm4_80gb.json`](data/a100/datacenter_int4_sweep_nvidia_a100_sxm4_80gb.json)):**
  - CUDAGraph geomean: **`1.351×`** vs Meta `aten::tinygemm`, **`1.067×`** vs `torchao_int4_compile` (`6.664×` eager), **`1.201×`** vs `torchao` eager, **`2.064×`** vs `bitsandbytes NF4`, **`2.153×`** vs `cuBLAS FP16`; mean graph bandwidth **`597.86 GB/s`** (`36.05%` empirical HBM2e).
- **RTX 5060 Blackwell (`sm_120`, 4 shapes, [`data/datacenter_int4_sweep_nvidia_geforce_rtx_5060_laptop_gpu.json`](data/datacenter_int4_sweep_nvidia_geforce_rtx_5060_laptop_gpu.json)):**
  - CUDAGraph geomean: **`1.281×`** vs `aten::tinygemm`, **`1.048×`** vs `torchao_int4_compile`, **`2.338×`** vs `bitsandbytes NF4`, **`3.105×`** vs `cuBLAS FP16`; mean graph bandwidth **`256.28 GB/s`** (`77.42%` RF).
- **Datacenter `A100-SXM4-40GB` 7B/70B-Class Sweep (7 shapes, [`data/a100/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json`](data/a100/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json)):**
  - Geomean: **`1.261×`** vs `aten::tinygemm`, **`1.065×`** vs `torchao_int4_compile`, **`1.784×`** vs `bitsandbytes NF4`, **`2.513×`** vs `cuBLAS FP16`; peak bandwidth **`954.26 GB/s`** (`70.81%` of `1,347.65 GB/s` on `Llama-3-70B FFN M=4`).
  - *Honest losses & gaps:* lost vs `torchao_int4_compile` on `Llama-3-70B Attn M=1` (`0.947×`) and `Llama-3-70B FFN M=1` (`0.932×`); **`vllm_marlin_int4` = `available: false`** (`ModuleNotFoundError: requests`); historical JSON mislabelled `N=11008` as Llama-3-8B (fixed to `N=14336` in commit `14183b7`); single-replay timing (`1.024 µs` granularity, no `95%` CI yet — 100-replay interleaved cold-L2 K2 queued).

### 4.2 Earlier `g025_i3` Cross-Silicon Transfer Study (Why Target-Native Tuning Matters)
- **RTX 5060 Blackwell ([`data/production_int4_comparison.json`](data/production_int4_comparison.json)):** `241.63 GB/s` mean (`72.99%` RF), `1.111×` vs `aten::tinygemm`, `0.971×` vs `torchao_int4_compile`, `2.214×` vs `bnb NF4`, `3.083×` vs `cuBLAS FP16`.
- **Untouched 26-SM `g025_i3` on 108-SM `A100-80GB` ([`data/a100/production_int4_nvidia_a100_sxm4_80gb.json`](data/a100/production_int4_nvidia_a100_sxm4_80gb.json)):** averaged `271.57 GB/s` (`16.4%` HBM2e) and trailed `aten::tinygemm` (`0.566×`) until target-native `g029_i3` inverted it to `1.351×`.

---

## 5. End-to-End 8-Layer Synthetic MoE + INT4 Transformer Decode

1.66B INT4 parameters (`865.6 MB` VRAM, `KV=256`, `E=128` top-8, 104 accelerated modules):
- **`A100-SXM4-80GB` + CUDA Graph ([`data/a100/e2e_cg_nvidia_a100_sxm4_80gb.json`](data/a100/e2e_cg_nvidia_a100_sxm4_80gb.json)):** `M=1` **`522.79 tok/s`** (`1.9128 ms`, **`5.489×`** vs `compile_cudagraph` `95.24 tok/s`) · `M=4` **`1,819.42 tok/s`** (`2.1985 ms`, **`5.319×`** vs `compile_cudagraph` `342.04 tok/s`) · `cos = 1.0`. *(Earlier non-CG `g025_i3` run [`data/a100/e2e_benchmark_nvidia_a100_sxm4_80gb.json`](data/a100/e2e_benchmark_nvidia_a100_sxm4_80gb.json): `79.94 tok/s` M=1 `0.938×` compile, `312.65 tok/s` M=4 `1.023×` compile).*
- **`RTX 5060 Blackwell` ([`data/e2e_benchmark_v1.json`](data/e2e_benchmark_v1.json)):** `M=1` CG **`259.23 tok/s`** (`3.8576 ms`, **`11.159×`** vs `compile_cudagraph` `23.23 tok/s`, **`94.287×`** vs eager `2.75 tok/s`) · `M=4` eager **`738.98 tok/s`** (`5.4129 ms`, **`9.621×`** vs compile `76.81 tok/s`; CG `387.94 tok/s`, `4.727×` vs `compile_cudagraph` `82.07 tok/s`) · `cos = 1.0`.

---

## 6. Historical 15-Kernel Hermetic Audit (`torch.compile(mode="default")`)

*Caveat:* Both runs below executed `verifier.py:184` with `torch.compile(..., mode="default")` (NOT `max-autotune`); `git_commit` was `"unknown"` on A100-80GB. Both are fixed in commit `14183b7` (`max-autotune-best` + `source_tree_sha256`).

| Suite | **RTX 5060 Blackwell** ([`data/verified_report_v1.json`](data/verified_report_v1.json)) | **A100-SXM4-80GB** ([`data/a100/verified_report_nvidia_a100_sxm4_80gb.json`](data/a100/verified_report_nvidia_a100_sxm4_80gb.json)) |
| --- | --- | --- |
| **Core LLM / MoE (5)** | `5/5 PASS` · `2.8014×` compile · `16.3428×` eager · `79.49%` mean RF | `5/5 PASS` · `3.1194×` compile · `8.7964×` eager · `38.58%` mean RF (`RMSNorm+SwiGLU: 1,030.96 GB/s`, `CrossEntropy: 980.1 GB/s`) |
| **KernelBench L2 (6)** | `6/6 PASS` (`3/6` beat compile) · `1.5312×` compile · `2.0198×` eager · `99.7%` RF | `6/6 PASS` · `1.6857×` compile · `1.6797×` eager · `39.11%` RF |
| **KernelBench L3 (4)** | `4/4 PASS` · `2.1487×` compile · `5.8862×` eager · `91.02%` RF | `4/4 PASS` · `2.3134×` compile · `4.6483×` eager · `34.3%` RF |
| **KernelBench All (10)** | `10/10 PASS` · `1.7534×` compile · `3.0983×` eager · `96.23%` RF *(public reference: `0.88×` / `23.5%` RF)* | `10/10 PASS` · `1.9133×` compile · `2.5238×` eager · `37.18%` RF |
| **All 15 Operators** | `15/15 PASS` (`12/15` beat compile) · `2.0498×` compile · `5.3933×` eager · `90.65%` RF | `15/15 PASS` · `2.2519×` compile · `3.8265×` eager · `37.65%` RF |

---

## 7. Early Unattended Blind `ScalingIntelligence/KernelBench` & Local Optimizer Prototypes

- **Blind `ScalingIntelligence/KernelBench` (`12` tasks, `3` gens, 8 GB RTX 5060, `gemini-3-flash-preview` / `gemini-3.1-flash-lite`, [`data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json`](data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json)):**
  - `9/12` executable (`3/12` giant-tensor OOM cleanly skipped before burning tokens).
  - Curve (`Gen 1 → Gen 2 → Gen 3`): Pass rate `55.6%` → `55.6%` → **`88.9%` (`8/9`)**; `geomean_vs_eager` `0.9727×` → `1.0754×` → `1.0273×`; **`geomean_vs_compile`** `0.8223×` → `0.9158×` → **`0.8511×`** (`0.8387×` custom-only); **`mean_roofline_pct = 11.42%`**.
  - Only **`1/9` (`11.1%`)** beat `torch.compile`: unseen L3 `1_MLP` achieved **`1.258×`** vs `torch.compile` (`1.234×` eager, `185.0 GB/s`) and auto-distilled `auto_kb_blind_l3_001_kb_blind_l3_001_g002_i1`. `kb_blind_l3_007` passed with `is_custom_kernel: false` (`uses_torch_compile: true`), and `kb_blind_l2_011` failed `tl.tanh` API hallucination.
- **Local Zero-Hardcoding Optimizer (`--backend local`, [`data/optimize_opt_unseen_gemma3_softcap_attn_report.json`](data/optimize_opt_unseen_gemma3_softcap_attn_report.json)):** Passed 18/18 OOD checks on `exaforge/demos/unseen_gemma3_softcap_attn.py` (`0.4398 ms` vs `0.5004 ms` compile = `1.2473×` / `4.4711×` eager).

---

## 8. Queued Datacenter Validation (`scripts/k1_k3_cloud_suite.sh`)

```bash
# Single-command anti-cheat datacenter validation (A100 / H100 / B200)
bash scripts/k1_k3_cloud_suite.sh
```

Executes `pytest -v` (102 unit + anti-cheat + adversarial docs-audit tests), `K1` (vLLM Marlin real head-to-head), `K2` (100 replays × 200 interleaved cold-L2 rounds + paired bootstrap `95%` CI, Llama-3-8B `N=14336`), `K3` (symmetric `lm_head` + 512-tok prefill × 10 trials on `Qwen2.5-7B-Instruct`), and `scripts/reproduce_all.py` with `max-autotune-best`.
