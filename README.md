# EXAFORGE

**Verified Zero-Repack INT4 GPU Inference Runtime (CUDA PTX + Triton) & Hermetic Anti-Cheat Kernel Verifier.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

EXAFORGE ships a 1-line quantized INT4 HuggingFace inference runtime (`exaforge.accelerate_hf(model)` / `exaforge.accelerate(model)` — operating directly on standard row-major `(N, K/2)` weights with zero offline 4D weight repacking) backed by an incorruptible anti-cheat subprocess verifier (`exaforge/domains/gpu_kernels/verifier.py`: exact FP32 oracle with TF32 OFF, fair TF32-ON speed baselines, 64 MB L2 cache flush before every timed iteration, and 18 out-of-distribution dynamic-shape / extreme-distribution checks per task), plus an early-stage multi-island LLM kernel search prototype (`exaforge/core/optimizer.py`).

> **Zero-Smoke Policy:** Every metric below is reproduced verbatim from audited JSON artifacts under [`data/`](data/) and [`data/a100/`](data/a100/) and verified automatically via `python3 -I scripts/audit_docs_vs_json.py`. Provenance, methodological caveats, and losses are disclosed upfront.

---

## Verified Headline Results (RTX 5060 Blackwell `sm_120` + Datacenter A100-SXM4 80GB & 40GB `sm_80`)

### 1. Symmetric `lm_head` + 512-Token Prefill Benchmark (P0-2 · RTX 5060 Blackwell `sm_120`)
Audited in [`data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json`](data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json) (`Qwen/Qwen2.5-1.5B-Instruct`, `M=1`, 512-token prompt, 128 generated tokens, 10 trials in 1 process, `lm_head` excluded symmetrically on both EXAFORGE and `torchao`, `StaticCache` CUDA Graphs; recorded with `git_dirty: true` pre-commit and `source_tree_sha256` `ea611f3b...` anchored to commit `14183b7`):

| Backend (`Qwen2.5-1.5B-Instruct`, RTX 5060, `M=1`, 512t) | Compute Dtype | Weight-Only VRAM (`memory_allocated`) | 512t Prefill TTFT (`95%` CI) | Decode Throughput (`95%` CI) | EXAFORGE Decode Speedup |
| --- | :---: | ---: | ---: | ---: | --- |
| **EXAFORGE INT4 + CG** (`lm_head` excluded) | `FP16` | **`1,171.7 MB`** (`2.52×` vs FP16) | **`101.87 ms`** `[100.15, 103.42]` | **`114.27 tok/s`** `[114.13, 114.44]` | `cudagraph_exact_token_match: true` |
| `torchao 0.18 INT4 + CG` (`lm_head` excluded, **without `torch.compile`**) | `BF16` | `1,340.0 MB` (`+168.3 MB`) | `321.88 ms` `[320.08, 323.76]` | `95.18 tok/s` `[95.05, 95.35]` | **`1.201×`** *(see K-padding caveat below)* |
| `bitsandbytes NF4 + CG` | `FP16` | `1,137.6 MB` | `118.82 ms` `[116.48, 121.24]` | `83.97 tok/s` `[83.92, 84.04]` | **`1.361×`** |
| `HF FP16 + CG` | `FP16` | `2,953.4 MB` | `95.17 ms` `[94.38, 95.58]` | `54.12 tok/s` `[54.0, 54.16]` | **`2.111×`** (`2.152×` vs FP16 Eager) |

**Mandatory Technical Caveats (Bar Raiser Audit 2026-12-02):**
1. **`torchao 0.18` K-Padding (`find_multiple(K, 1024)`):** On `Qwen2.5-1.5B` (`K=1536→2048`, `8960→9216`), `torchao` pads weights by **`+24.4%` INT4 bytes** (`~1.146×` / `~1.15×` total byte ratio including tied `445.1 MB` `lm_head`), explaining `~1.15×` of the `1.201×` decode win; residual kernel+fusion advantage is **`~1.05×`** and does not extrapolate to `K % 1024 == 0` models.
2. **Baseline Scope:** `torchao` ran with CUDA Graph **without `torch.compile`** (`BF16` vs EXAFORGE `FP16`); compiled `torchao` (`max-autotune`) is evaluated separately in K2 (`scripts/k1_k3_cloud_suite.sh`).
3. **Prefill Interpretation:** `101.87 ms` TTFT is **`+7.0%` (`1.0704×`) slower than FP16 (`95.17 ms`)** (dequantize + cuBLAS parity, NOT accelerated prefill) and **`3.16×`** faster than `torchao` tinygemm prefill (`321.88 ms`, `ratio = 0.3165×`).
4. **Quality, VRAM & Scope:** Single RTX 5060 Laptop, `M=1`, 1.5B, 10 single-process trials; ~150-token internal PPL (not WikiText-2) is `45.338` (`ΔPPL +6.28` / `+16.1%` vs FP16 `39.0585`; `torchao` `46.0435`; `bnb` `43.8719`, logit cosine `0.9754`); VRAM is post-load weight-only `memory_allocated` (excluding KV cache and activations).

### 2. Historical Datacenter `Qwen/Qwen2.5-7B-Instruct` on `A100-SXM4-40GB` (Commit `69ae2e3` — Pre-Symmetric Filter)
Audited in [`data/a100/hf_real_llm_qwen25_7b_m1_nvidia_a100_sxm4_40gb.json`](data/a100/hf_real_llm_qwen25_7b_m1_nvidia_a100_sxm4_40gb.json) & [`data/a100/hf_real_llm_qwen25_7b_m4_nvidia_a100_sxm4_40gb.json`](data/a100/hf_real_llm_qwen25_7b_m4_nvidia_a100_sxm4_40gb.json):

| Backend (`Qwen/Qwen2.5-7B-Instruct`, A100-40GB, commit `69ae2e3`) | VRAM | ~150t PPL *(noise caveat)* | Logit Cos vs FP16 | Prefill TTFT (`M=1` CG) | Decode (`M=1` / `M=4` CG) | EXAFORGE Decode Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **EXAFORGE INT4 + CG** (`lm_head` unquantized) | `5,470.1 MB` (`2.66×` vs FP16) | `26.749` | `0.9411` | **`221.03 ms`** (`M=4`: `238.93 ms`) | **`140.8 tok/s`** (`7.102 ms`) / **`536.51 tok/s`** (`7.456 ms`) | `cudagraph_exact_token_match: true` |
| `torchao 0.18 INT4 + CG` *(quantized `lm_head`)* | **`5,075.0 MB`** (`-395.1 MB`) | `29.4658` | `0.9395` | `57.23 ms` | `119.1 tok/s` (`M=1`) | `1.182×` *(asymmetric `lm_head`)* |
| `bitsandbytes NF4 + CG` | `5,338.7 MB` (`-131.4 MB`) | `28.678` | `0.9719` | `70.3 ms` | `83.83 tok/s` (`M=1`) | `1.680×` CG / `8.431×` Eager |
| `HF FP16 + CG` / Eager | `14,568.6 MB` | `27.3892` | `1.0000` | `37.35 ms` | `66.86` / `26.15 tok/s` (`M=4`: `259.73` / `102.07 tok/s`) | `2.106×` CG / `5.384×` Eager (`M=4`: `2.066×` / `5.256×`, FP16-only) |

*Historical Caveats:* (a) **Methodological `lm_head` asymmetry:** in commit `69ae2e3`, `torchao` quantized `lm_head` while EXAFORGE kept `lm_head` unquantized — biasing `1.182×`, VRAM (`5,470.1` vs `5,075.0 MB`), and PPL; (b) **Small-sample PPL noise:** INT4 PPL (`26.749`) < FP16 (`27.3892`) on a single ~150-token passage is **noise**, NOT quality superiority (logit cosine `0.9411` matches `torchao` `0.9395`/`0.940`); (c) **A100 prefill TTFT** was `221.03 ms` (`3.86×` slower than `torchao` `57.23 ms`) prior to fused Triton prefill; symmetric 512-tok A100/H100 re-run is queued in `scripts/k1_k3_cloud_suite.sh`.

### 3. Pure-Silicon INT4 GEMV (`g029_i3` CUDA PTX — Zero Offline 4D Weight Repacking)
> **Provenance Disclosure (`data/ledger.jsonl:113`):** `g029_i3` (`lop3.b32(0xEA)` + `__byte_perm` commutative-K `mma.sync.m16n8k16`, `64 regs`, `0 B` spill, raw row-major `(N, K/2)` weights) has `parent_id: null`, `primitives_used: []`, and `0` LLM transcripts. It is an **expert-written kernel verified by EXAFORGE's hermetic harness** (no autonomous lineage).

| Production Baseline | **Datacenter A100-80GB** (`4` 7B shapes, [`datacenter_int4_sweep`](data/a100/datacenter_int4_sweep_nvidia_a100_sxm4_80gb.json)) | **Datacenter A100-40GB** (`7` 7B/70B-class shapes, [`marlin_70b_showdown`](data/a100/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json)) | **Blackwell RTX 5060** (`4` 7B shapes, [`datacenter_int4_sweep`](data/datacenter_int4_sweep_nvidia_geforce_rtx_5060_laptop_gpu.json)) | Audited Bandwidth & Caveats |
| --- | :---: | :---: | :---: | --- |
| **Meta `aten::_weight_int4pack_mm` (`tinygemm`)** | **`1.351×`** | **`1.261×`** | **`1.281×`** | A100-80GB mean graph BW **`597.86 GB/s`** (`36.05%` of `1,658.72 GB/s`) |
| **`torch.compile(torchao 0.18.0)`** | **`1.067×`** (`6.664×` eager) | **`1.065×`** *(lost on 70B M=1: `0.947×` Attn, `0.932×` FFN)* | **`1.048×`** | A100-40GB peak **`954.26 GB/s`** (`70.81%` of `1,347.65 GB/s` on `Llama-3-70B FFN M=4`) |
| **`bitsandbytes 0.50.2` (`Linear4bit` NF4)** | **`2.064×`** | **`1.784×`** | **`2.338×`** | Single-replay timing (`1.024 µs` tick, no 95% CI yet; 100-replay K2 queued) |
| **NVIDIA `cuBLAS FP16 F.linear`** | **`2.153×`** | **`2.513×`** | **`3.105×`** | **`vllm_marlin_int4` = `available: false`** (`ModuleNotFoundError: requests`; K1 queued); historical JSON mislabelled `N=11008` as Llama-3-8B (fixed to `14336` in commit `14183b7`) |

### 4. End-to-End 8-Layer MoE + INT4 Transformer + CUDA Graph (`exaforge.accelerate(model, cudagraph=True)`)
1.66B INT4 parameter synthetic Qwen3/DeepSeek-mini decoder (`865.6 MB` VRAM, `KV=256`, `E=128` top-8, 104 accelerated modules), compared against `torch.compile(mode="reduce-overhead")`:
- **Datacenter A100-SXM4-80GB (`sm_80`, [`data/a100/e2e_cg_nvidia_a100_sxm4_80gb.json`](data/a100/e2e_cg_nvidia_a100_sxm4_80gb.json)):** `M=1`: **`522.79 tok/s`** (`1.9128 ms`) = **`5.489×`** vs `compile_cudagraph` (`95.24 tok/s`) · `M=4`: **`1,819.42 tok/s`** (`2.1985 ms`) = **`5.319×`** vs `compile_cudagraph` (`342.04 tok/s`) · `cos = 1.0`.
- **RTX 5060 Blackwell (`sm_120`, [`data/e2e_benchmark_v1.json`](data/e2e_benchmark_v1.json)):** `M=1`: **`259.23 tok/s`** (`3.8576 ms` CG) = **`11.159×`** vs `compile_cudagraph` (`23.23 tok/s`) / **`94.287×`** vs eager (`2.75 tok/s`) · `M=4`: **`738.98 tok/s`** (`5.4129 ms` eager, **`9.621×`** vs compile `76.81 tok/s`; CG `387.94 tok/s` = `4.727×` vs `compile_cudagraph` `82.07 tok/s`) · `cos = 1.0`.

### 5. Historical 15-Operator Hermetic Audit & Early Blind KernelBench Prototype
- **15-Operator Suite (`torch.compile(..., mode="default")` in historical `verifier.py:184`, NOT `max-autotune`; patched to `max-autotune-best` in commit `14183b7`):**
  - **A100-SXM4-80GB ([`data/a100/verified_report_nvidia_a100_sxm4_80gb.json`](data/a100/verified_report_nvidia_a100_sxm4_80gb.json), `git_commit: "unknown"`):** `15/15 PASS` (18 OOD tests/task), **`2.2519×`** vs `torch.compile(mode="default")`, **`3.8265×`** vs eager, `37.65%` mean RF (`RMSNorm+SwiGLU: 1,030.96 GB/s`, `CrossEntropy: 980.1 GB/s`).
  - **RTX 5060 Blackwell ([`data/verified_report_v1.json`](data/verified_report_v1.json)):** `15/15 PASS`, **`2.0498×`** vs `torch.compile(mode="default")`, **`5.3933×`** vs eager, `90.65%` mean RF (`96.23%` on KB-10 vs public Frontier LLM reference `0.88×` / `23.5%` RF).
- **Early Unattended Blind `ScalingIntelligence/KernelBench` Prototype ([`data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json`](data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json)):** 12 unseen tasks on 8 GB RTX 5060 (`gemini-3-flash-preview` / `gemini-3.1-flash-lite`, 3 gens, 27 raw transcripts): **`8/9` executable PASS (`88.9%`)** (`3/12` OOM skipped), `5/9` custom Triton passed, `1.0273×` vs eager, **`geomean_vs_compile = 0.8511×`** (`0.8387×` custom-only), only **`1/9` (`11.1%`)** beat `torch.compile` (`1.258×` on unseen L3 `1_MLP`, auto-distilled primitive), `mean_roofline_pct = 11.42%`.

---

## Quickstart & Reproducibility

```bash
# Install editable into your CUDA 12.8+ Python environment
pip install --no-build-isolation --no-deps -e .

# 1. Run all 16 unit + anti-cheat tests
pytest -v

# 2. Run automated Zero-Smoke docs-vs-JSON audit (all 6 flagship docs)
python3 -I scripts/audit_docs_vs_json.py

# 3. Symmetric lm_head + 512-token real HuggingFace LLM benchmark (K3)
python exaforge/demos/hf_real_llm_benchmark.py --model Qwen/Qwen2.5-1.5B-Instruct --prompt-tokens 512 --trials 10

# 4. Datacenter A100/H100 1-command anti-cheat suite (K1 Marlin + K2 IC95 + K3 7B + max-autotune-best)
bash scripts/k1_k3_cloud_suite.sh
```

## Documentation & Artifacts

- [REPORT_V2.md](REPORT_V2.md) — Audited cross-silicon technical report with complete caveats
- [INVESTOR_MEMO.md](INVESTOR_MEMO.md) — Seed Investment Memo (Zero-Smoke verified positioning)
- [GRANTS_SUBMISSION_PACK.md](GRANTS_SUBMISSION_PACK.md) — 3 non-dilutive GPU grants submission pack
- [ENGINE_ARCHITECTURE.md](ENGINE_ARCHITECTURE.md) — Hermetic verifier, NVRTC runtime & MAP-Elites architecture
- [`data/dashboard.html`](data/dashboard.html) — Standalone zero-CDN interactive dashboard
- [LICENSE](LICENSE) — Apache License 2.0
