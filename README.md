# EXAFORGE

**Verified Zero-Repack INT4 GPU Inference Runtime (CUDA PTX + Triton) & Hermetic Anti-Cheat Kernel Verifier.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

EXAFORGE ships a 1-line quantized INT4 HuggingFace inference runtime (`exaforge.accelerate_hf(model)` / `exaforge.accelerate(model)` — operating directly on standard row-major `(N, K/2)` weights with zero offline 4D weight repacking) backed by an incorruptible anti-cheat subprocess verifier (`exaforge/domains/gpu_kernels/verifier.py`: exact FP32 oracle with TF32 OFF, fair TF32-ON speed baselines, 64 MB L2 cache flush before every timed iteration, and 18 out-of-distribution dynamic-shape / extreme-distribution checks per task), plus an early-stage multi-island LLM kernel search prototype (`exaforge/core/optimizer.py`).

> **Zero-Smoke Policy:** Every metric below is reproduced verbatim from audited JSON artifacts under [`data/a100_k1_k3/`](data/a100_k1_k3/), [`data/a100/`](data/a100/), and [`data/`](data/) and verified automatically via `python3 -I scripts/audit_docs_vs_json.py`. Provenance, methodological caveats, and losses (including K1 KILL vs repacked vLLM Marlin) are disclosed upfront.

---

## Verified Headline Results (Datacenter A100-SXM4-40GB `sm_80` + Blackwell RTX 5060 `sm_120`)

### 1. Primary Datacenter A100-40GB K1–K3 Audit (P0-3 · Commit `b280269`, `0` Protocol Violations)
Audited in [`data/a100_k1_k3/k1_k3_verdict_nvidia_a100_sxm4_40gb.json`](data/a100_k1_k3/k1_k3_verdict_nvidia_a100_sxm4_40gb.json) (`NVIDIA A100-SXM4-40GB`, empirical `1,347.37 GB/s` HBM2e, `git_dirty: true` due to Colab `.venv`/untracked files with `source_tree_sha256` `3278cae8...` verified bit-for-bit against commit `b280269`):

- **K2 PASS (Interleaved Cold-L2 7-Shape GEMV, `100` replays × `200` samples, [`marlin_70b_showdown`](data/a100_k1_k3/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json)):** **`1.0487×`** (`95%` CI `[1.0481, 1.0488]`) vs `torch.compile(torchao, mode="max-autotune-no-cudagraphs")`, peaking at **`1,207.8 GB/s`** (`89.64%` RF on `Llama-3-70B FFN M=1`); **`1.2377×`** vs `aten::tinygemm`, **`2.0936×`** vs `bitsandbytes NF4`, **`2.8045×`** vs `cuBLAS FP16`. *(Lost 2/7 shapes vs `torchao`: `0.931×` Llama-3-8B FFN M=1, `0.838×` Llama-3-70B Attn M=1.)*
- **K1 KILL (Real `vLLM 0.34.0` `marlin_gemm`, same 7 shapes):** **`0.9034×`** (`95%` CI `[0.9031, 0.9035]`, **`1/7` shapes won** — beats Marlin only on shape 1 `Qwen2.5-7B QKV` at `1.081×`; `1,207.8` vs `1,265.6 GB/s` on 70B FFN M=1; `1,141.0` vs `1,269.29 GB/s` on 70B FFN M=4). **Zero-repack INT4 reaches `~90.3%` of repacked Marlin** while beating `FP16`/`bnb`/`torchao` on CUDA Graph `M=1` decode throughput (`119.03` vs `60.90` / `72.23` / `99.06 tok/s`; FP16 prefill TTFT is faster at `44.34 ms` vs `56.83 ms`, and `bnb` VRAM is `5,352.7 MB` vs `5,463.1 MB`).
- **K3 PASS (Symmetric `Qwen/Qwen2.5-7B-Instruct`, `lm_head` excluded in both, 512-tok prompt, 10 trials, [`hf_real_llm_k3_m1`](data/a100_k1_k3/hf_real_llm_k3_m1_nvidia_a100_sxm4_40gb.json) & [`hf_real_llm_k3_m4`](data/a100_k1_k3/hf_real_llm_k3_m4_nvidia_a100_sxm4_40gb.json)):**

| Backend (`Qwen2.5-7B-Instruct`, A100-40GB, `M=1`, 512t) | Compute Dtype | Symmetric VRAM | 512t Prefill TTFT (`95%` CI) | Decode Throughput (`95%` CI) | EXAFORGE Decode Speedup |
| --- | :---: | ---: | ---: | ---: | --- |
| **EXAFORGE INT4 + CG** (`lm_head` excluded) | `FP16` | **`5,463.1 MB`** (`2.67×` vs FP16) | **`56.83 ms`** `[56.59, 57.95]` | **`119.03 tok/s`** `[119.00, 119.06]` | `cudagraph_exact_token_match: true` |
| `torchao 0.18 INT4 + CG` (`lm_head` excluded, **without `torch.compile`**) | `BF16` | `5,787.9 MB` (`+324.8 MB`) | `415.50 ms` `[415.44, 415.80]` | `99.06 tok/s` `[99.03, 99.08]` | **`1.202×`** (`7.31×` faster TTFT, ratio `0.1368×`) |
| `bitsandbytes NF4 + CG` | `FP16` | `5,352.7 MB` (`-110.4 MB`) | `83.77 ms` `[82.87, 85.83]` | `72.23 tok/s` `[72.19, 72.23]` | **`1.648×`** |
| `HF FP16 + CG` | `FP16` | `14,576.8 MB` | `44.34 ms` `[44.30, 44.38]` | `60.90 tok/s` `[60.90, 60.90]` | **`1.955×`** (`4.606×` vs FP16 Eager `25.84 tok/s`) |

- **A100-40GB Batch `M=4` (512t, FP16-only):** EXAFORGE **`362.53 tok/s`** `[362.44, 362.72]` vs `HF FP16 + CG` `212.03 tok/s` (**`1.710×`**, `3.446×` vs eager `105.2 tok/s`), TTFT **`157.89 ms`** vs FP16 `154.18 ms`.
- **15-Op `max-autotune-best` Audit ([`verified_report_max_autotune`](data/a100_k1_k3/verified_report_max_autotune_nvidia_a100_sxm4_40gb.json)):** **`15/15 PASS`**, **`1.9979×`** geomean vs `max-autotune-best`, **`4.1369×`** vs eager, **`42.82%`** mean RF (`KernelBench 10/10`: **`1.7028×`** compile / **`2.6601×`** eager).

*Mandatory P0-3 Caveats:* `torchao` ran inside the HF CUDA Graph runner **without `torch.compile`** (`BF16` vs EXAFORGE `FP16`; compiled `torchao` is tested in K2); `M=4` is FP16-only; internal ~150-token PPL (`26.7543` vs FP16 `27.3892`) is small-sample noise (logit cosine `0.941333` vs `torchao` `0.950762`, `bnb` `0.971872`); recorded on Colab A100 with `git_dirty: true` (`.venv`/untracked) and `source_tree_sha256` `3278cae8...` anchored bit-for-bit to `b280269`.

### 2. Symmetric `lm_head` + 512-Token Prefill Benchmark (P0-2 · RTX 5060 Blackwell `sm_120`)
Audited in [`data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json`](data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json) (`Qwen/Qwen2.5-1.5B-Instruct`, `M=1`, 512-token prompt, 128 generated tokens, 10 trials, `lm_head` excluded symmetrically, `git_dirty: true` pre-commit with `source_tree_sha256` `ea611f3b...` anchored to commit `14183b7`):

| Backend (`Qwen2.5-1.5B-Instruct`, RTX 5060, `M=1`, 512t) | Compute Dtype | Weight-Only VRAM (`memory_allocated`) | 512t Prefill TTFT (`95%` CI) | Decode Throughput (`95%` CI) | EXAFORGE Decode Speedup |
| --- | :---: | ---: | ---: | ---: | --- |
| **EXAFORGE INT4 + CG** (`lm_head` excluded) | `FP16` | **`1,171.7 MB`** (`2.52×` vs FP16) | **`101.87 ms`** `[100.15, 103.42]` | **`114.27 tok/s`** `[114.13, 114.44]` | `cudagraph_exact_token_match: true` |
| `torchao 0.18 INT4 + CG` (`lm_head` excluded, **without `torch.compile`**) | `BF16` | `1,340.0 MB` (`+168.3 MB`) | `321.88 ms` `[320.08, 323.76]` | `95.18 tok/s` `[95.05, 95.35]` | **`1.201×`** *(K-padding caveat below)* |
| `bitsandbytes NF4 + CG` | `FP16` | `1,137.6 MB` | `118.82 ms` `[116.48, 121.24]` | `83.97 tok/s` `[83.92, 84.04]` | **`1.361×`** |
| `HF FP16 + CG` | `FP16` | `2,953.4 MB` | `95.17 ms` `[94.38, 95.58]` | `54.12 tok/s` `[54.0, 54.16]` | **`2.111×`** (`2.152×` vs FP16 Eager) |

*RTX 5060 Caveats:* `torchao 0.18` applies `find_multiple(K, 1024)` adding `+24.4%` INT4 bytes (`~1.15×` of the `1.201×` win, leaving `~1.05×` kernel+fusion gain; does not extrapolate to `K % 1024 == 0`); `torchao` ran **without `torch.compile`** (`BF16` vs `FP16`); `101.87 ms` TTFT is `+7.0%` parity vs FP16 `95.17 ms` (`3.16×` faster than `torchao` `321.88 ms`); post-load weight-only `memory_allocated`; ~150-token PPL `45.338` (`ΔPPL +6.28` / `+16.1%` vs FP16 `39.0585`).

### 3. Pure-Silicon INT4 GEMV Provenance (`g029_i3` CUDA PTX — Zero Offline 4D Repacking)
> **Provenance Disclosure (`data/ledger.jsonl:113`):** `g029_i3` (`lop3.b32(0xEA)` + `__byte_perm` commutative-K `mma.sync.m16n8k16`, `64 regs`, `0 B` spill, raw row-major `(N, K/2)` weights) has `parent_id: null`, `primitives_used: []`, and `0` LLM transcripts. It is an **expert-written kernel verified by EXAFORGE's hermetic harness** (no autonomous lineage).

Cross-silicon 4-shape CUDAGraph sweeps (single-replay `1.024 µs` tick):
- **A100-SXM4-80GB ([`datacenter_int4_sweep`](data/a100/datacenter_int4_sweep_nvidia_a100_sxm4_80gb.json)):** `1.351×` vs `tinygemm`, `1.067×` vs `torchao_int4_compile`, `2.064×` vs `bnb_nf4`, `2.153×` vs `cuBLAS FP16` (mean graph BW `597.86 GB/s`, `36.05%` of `1,658.72 GB/s`).
- **RTX 5060 Blackwell ([`datacenter_int4_sweep`](data/datacenter_int4_sweep_nvidia_geforce_rtx_5060_laptop_gpu.json)):** `1.281×` vs `tinygemm`, `1.048×` vs `torchao_int4_compile`, `2.338×` vs `bnb_nf4`, `3.105×` vs `cuBLAS FP16` (`256.28 GB/s`, `77.42%` RF).

### 4. End-to-End 8-Layer MoE + INT4 Synthetic Decoder & Early Blind KernelBench Prototype
- **Synthetic 1.66B MoE + INT4 (`865.6 MB` VRAM, `E=128` top-8, vs `torch.compile(mode="reduce-overhead")`):**
  - **A100-80GB ([`e2e_cg`](data/a100/e2e_cg_nvidia_a100_sxm4_80gb.json)):** `M=1` **`522.79 tok/s`** (`5.489×` vs `compile_cudagraph`) · `M=4` **`1,819.42 tok/s`** (`5.319×`) · `cos = 1.0`.
  - **RTX 5060 ([`e2e_benchmark_v1`](data/e2e_benchmark_v1.json)):** `M=1` CG **`259.23 tok/s`** (`11.159×` vs `compile_cudagraph`) · `M=4` eager **`738.98 tok/s`** (`9.621×` vs compile; CG `387.94 tok/s` = `4.727×`) · `cos = 1.0`.
- **Early Unattended Blind `ScalingIntelligence/KernelBench` Prototype ([`summary.json`](data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json)):** 12 unseen tasks on 8 GB RTX 5060 (`gemini-3-flash-preview` / `gemini-3.1-flash-lite`, 3 gens): **`8/9` executable PASS (`88.9%`)** (`3/12` OOM skipped), `1.0273×` vs eager, **`geomean_vs_compile = 0.8511×`** (`1/9` = `11.1%` beating compile at `1.258×` on unseen L3 `1_MLP`, `11.42%` mean RF). Zero H100/H200/B200/GB200/FP4 runs exist on disk (strictly roadmap targets).

---

## Quickstart & Reproducibility

```bash
# Install editable into your CUDA 12.8+ Python environment
pip install --no-build-isolation --no-deps -e .

# 1. Run unit + anti-cheat + adversarial docs-audit tests
pytest -v

# 2. Run automated Zero-Smoke docs-vs-JSON CI gate (all 9 root *.md docs)
python3 -I scripts/audit_docs_vs_json.py

# 3. Symmetric lm_head + 512-token real HuggingFace LLM benchmark (K3)
python exaforge/demos/hf_real_llm_benchmark.py --model Qwen/Qwen2.5-7B-Instruct --prompt-tokens 512 --trials 10

# 4. Datacenter A100/H100 1-command anti-cheat suite (K1 Marlin + K2 IC95 + K3 7B + max-autotune-best)
bash scripts/k1_k3_cloud_suite.sh
```

## Documentation & Artifacts

- [REPORT_V2.md](REPORT_V2.md) — Audited cross-silicon technical report with complete P0-3 A100 K1–K3 results & caveats
- [INVESTOR_MEMO.md](INVESTOR_MEMO.md) — Seed Investment Memo (Zero-Smoke verified positioning)
- [GRANTS_SUBMISSION_PACK.md](GRANTS_SUBMISSION_PACK.md) — Non-dilutive GPU grants submission pack (GCP Start Tier + AWS Activate Founders)
- [ENGINE_ARCHITECTURE.md](ENGINE_ARCHITECTURE.md) — Hermetic verifier, NVRTC runtime & MAP-Elites architecture
- [LICENSE](LICENSE) — Apache License 2.0
