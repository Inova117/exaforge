# EXAFORGE

**Autonomous Physics-Guided GPU Kernel Discovery Engine & Production LLM Runtime (Triton + Native CUDA C++/PTX via NVRTC).**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

EXAFORGE evolves verified **Triton** and **native CUDA C++/PTX (NVRTC — zero system `nvcc` required)** GPU kernels under a strict, anti-cheat hermetic subprocess verifier (exact FP32 oracle with TF32 OFF, fair TF32-ON baselines, 64 MB L2 cache flush before every timed iteration, and 18 out-of-distribution dynamic-shape / extreme-distribution tests per task), and ships them in a 1-line production runtime (`exaforge.accelerate_hf(model)` / `exaforge.accelerate(model)`).

---

## Verified Headline Results (Cross-Silicon: RTX 5060 Blackwell `sm_120` + Datacenter A100-SXM4 80GB & 40GB `sm_80`)

*Every metric below is reproduced verbatim from audited JSON artifacts in [`data/`](data/) and [`data/a100/`](data/a100/).*

### 1. Real Open-Weight HuggingFace LLM Acceleration (`exaforge.accelerate_hf`)
Drop-in INT4 quantization + `g029_i3` CUDA PTX LOP3-MMA decode + single-kernel Triton RMSNorm + single-pass fused Triton INT4→FP16 prefill + `StaticCache` CUDA Graph capture (`exaforge/demos/hf_real_llm_benchmark.py`):

| Real HuggingFace Model & Silicon | Backend | VRAM | Perplexity (↓) | Prefill TTFT | Decode Throughput (`M=1` / `M=4`) | Speedup vs Baseline |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`Qwen/Qwen2.5-7B-Instruct`**<br>Datacenter `A100-SXM4-40GB` | **EXAFORGE INT4 + CG** | **5,470 MB** *(2.66× smaller)* | **26.75** *(best!)* | *(fused Triton prefill added in v3)* | **`140.8 tok/s`** (`7.10 ms`) / **`536.5 tok/s`** (`M=4`) | **`1.182×`** vs `torchao + CG` · **`1.680×`** vs `bnb NF4 + CG` · **`2.106×`** vs `HF FP16 + CG` · **`5.384×`** vs `HF FP16 Eager` · **`8.431×`** vs `bnb Eager` |
| *Baselines (`Qwen2.5-7B-Instruct`, A100-40GB)* | `torchao INT4 + CG` | 5,976 MB | 29.47 | 57.3 ms | `119.1 tok/s` (`M=1`) | EXAFORGE is **`1.182×` faster**, **506 MB smaller**, and **2.72 PPL better** |
| | `bitsandbytes NF4 + CG` | 5,551 MB | 28.68 | 74.1 ms | `83.8 tok/s` (`M=1`) | EXAFORGE is **`1.680×` faster** and **1.93 PPL better** |
| | `HF FP16 + CG` / Eager | 14,569 MB | 27.39 | 24.4 ms | `66.9` / `26.2 tok/s` (`259.7` / `102.1` `M=4`) | EXAFORGE is **`2.106×` CG / `5.384×` Eager** (`M=1`) & **`2.066×` / `5.256×`** (`M=4`) |
| **`Qwen/Qwen2.5-1.5B-Instruct`**<br>RTX 5060 Blackwell `sm_120` | **EXAFORGE INT4 + CG** | **1,172 MB** *(2.51× smaller)* | **45.34** | **22.52 ms** *(11.93× fused Triton prefill)* | **`135.2 tok/s`** (`7.39 ms`) | **`1.016×`** vs `torchao + CG` (`22.32 ms` TTFT, `51.58` PPL) · **`1.432×`** vs `bnb NF4 + CG` (`31.63 ms` TTFT) · **`2.368×`** vs `HF FP16 + CG` (`20.35 ms` TTFT) |

*Exact greedy token parity (`exact=True` between eager & CUDA Graph decode) and coherent generated text logged in [`data/a100/hf_real_llm_qwen25_7b_m1_nvidia_a100_sxm4_40gb.json`](data/a100/hf_real_llm_qwen25_7b_m1_nvidia_a100_sxm4_40gb.json) & [`data/hf_real_llm_qwen_qwen2_5_1_5b_instruct_nvidia_geforce_rtx_5060_laptop_gpu.json`](data/hf_real_llm_qwen_qwen2_5_1_5b_instruct_nvidia_geforce_rtx_5060_laptop_gpu.json).*

### 2. Pure-Silicon Datacenter INT4 Showdown (7B / 8B / 70B — Zero Offline 4D Weight Repacking)
EXAFORGE's `g029_i3` CUDA PTX kernel (`lop3.b32(0xEA)` + `__byte_perm` commutative-K `mma.sync.m16n8k16`, `64 regs`, `0 B spill`, raw row-major `(N, K/2)` weights) timed inside `CUDAGraph` with 64 MB L2 flushes:

| Production Baseline | **Datacenter A100-80GB** (`4× 7B shapes`) | **Datacenter A100-40GB** (`7× 7B/8B/70B shapes`) | **Blackwell RTX 5060** (`4× 7B shapes`) | Peak Empirical Bandwidth |
| --- | :---: | :---: | :---: | --- |
| **Meta `aten::_weight_int4pack_mm` (`tinygemm`)** | **`1.351×` faster** *(4/4 sweep)* | **`1.261×` faster** *(7/7 sweep)* | **`1.281×` faster** *(4/4 sweep)* | **`1,135 GB/s`** marginal (`68.4%` HBM2e, A100-80GB) |
| **`torch.compile(torchao 0.18.0)`** | **`1.067×` faster** *(6.664× eager)* | **`1.065×` faster** | **`1.048×` faster** | **`954.3 GB/s`** (`70.8%` RF on `Llama-3-70B FFN M=4`, A100-40GB) |
| **`bitsandbytes 0.50.2` (`Linear4bit` NF4)** | **`2.064×` faster** | **`1.784×` faster** | **`2.338×` faster** | Beats NF4 across every shape on both Ampere & Blackwell |
| **NVIDIA `cuBLAS FP16 F.linear`** | **`2.153×` faster** | **`2.513×` faster** | **`3.105×` faster** | 4× smaller weight footprint vs FP16 |

### 3. End-to-End 8-Layer MoE + INT4 Transformer + CUDA Graph (`exaforge.accelerate(model, cudagraph=True)`)
1.66B INT4 parameter Qwen3/DeepSeek-mini decoder (`865.6 MB` VRAM, `KV=256`, `E=128` top-8, **104 modules automatically accelerated**), compared fairly against **`torch.compile(mode="reduce-overhead")`**:
- **Datacenter A100-SXM4-80GB (`sm_80`):** `M=1`: **`522.8 tok/s` (`1.91 ms`) = `5.49×`** vs `torch.compile(reduce-overhead)` (`95.2 tok/s`) · `M=4`: **`1,819.4 tok/s` (`2.20 ms`) = `5.32×`** vs `torch.compile(reduce-overhead)` (`342.0 tok/s`) · `cos = 1.000000` ([`data/a100/e2e_cg_nvidia_a100_sxm4_80gb.json`](data/a100/e2e_cg_nvidia_a100_sxm4_80gb.json))
- **RTX 5060 Blackwell (`sm_120`):** `M=1`: **`263.8 tok/s`** (**`12.22×`** compile / **`97.13×`** eager) · `M=4`: **`782.7 tok/s`** (**`10.57×`** compile / **`71.52×`** eager) · `cos = 1.000000`

### 4. Full 15-Operator Hermetic Audit (`scripts/reproduce_all.py` & `scripts/cloud_run.sh`)
| Benchmark Suite | Pass Rate (18 OOD / task) | **Blackwell `sm_120`** (vs Compile / Eager / RF) | **Datacenter A100-SXM4-80GB `sm_80`** *(zero-edit transfer)* | Reference |
| --- | :---: | :---: | :---: | --- |
| **Core LLM / MoE Operators (5)** | **5 / 5 (100%)** | **`2.80–3.17×`** / `16.34–18.54×` / **`79.5–86.3%` RF** | **`3.12×`** / `8.80×` (**`5/5` beat compile**, up to **`1,031 GB/s`**) | `RMSNorm+SwiGLU: 1,031 GB/s` · `CrossEntropy: 980 GB/s` on A100 |
| **KernelBench-Verified L2 + L3 (10)** | **10 / 10 (100%)** | **`1.75×`** / `3.10×` / **`96.2%` RF** | **`1.91×`** / `2.52×` (**`10/10` clean sweep**, `L3: 2.31×`) | Public Frontier LLMs: `0.88×` / `23.5%` RF |
| **All Verified Operators (15)** | **15 / 15 (100%)** | **`2.05×`** / `5.39×` / **`90.7%` RF** (`12/15` beat compile) | **`2.25×`** / `3.83×` (**`15/15` clean sweep over compile!**) | Zero-edit cross-architecture transfer (`sm_120` → `sm_80`) |

### 5. 100% Unattended Blind `ScalingIntelligence/KernelBench` Discovery (`scripts/run_autonomous_discovery.py`)
Completely unattended `--backend llm` run (`gemini-3-flash-preview` → `gemini-3.1-flash-lite` Free Tier, **$0.00 API cost**, `628.4 s`, `27` raw unedited transcripts in [`data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/`](data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json)) on **12 deterministic verbatim unseen tasks** (`4 L1 + 4 L2 + 4 L3`, `seed=2026`, excluding all 10 known tasks):
- **Executable on 8 GB RTX 5060:** `9 / 12` (`3` tasks with 6 GB activations cleanly flagged `oom_on_gpu` before spending a token).
- **Verified Pass Rate & Generation Curve (`Gen 1 → Gen 2 → Gen 3`):**
  - `Gen 1`: `55.6%` pass (`5/9`) · `44.4%` `fast_1` · `0.822×` compile
  - `Gen 2`: `55.6%` pass (`5/9`) · `44.4%` `fast_1` · **`0.916×` compile** (`1.075×` eager)
  - `Gen 3`: **`88.9%` pass (`8/9`)** · **`55.6%` `fast_1` (`5/9`)** · **`5/9` Custom Triton Kernels PASS** · `1.027×` geomean vs Eager (`L2: 1.127×`, `L3: 1.179×`)
- **Autonomous Breakthrough & Self-Growing Primitive Graph:** On unseen Level 3 `1_MLP` (`2.56 GB`), EXAFORGE autonomously synthesized a fused Triton Bias+ReLU kernel beating **`torch.compile` by `1.258×`** (`1.234×` Eager, `185.0 GB/s`) and **auto-distilled** it into `primitives.json` (`auto_kb_blind_l3_001_kb_blind_l3_001_g002_i1`), which was automatically retrieved by all subsequent unseen tasks.

---

## Quickstart

```bash
# Install editable into your CUDA 12.8+ Python environment
pip install --no-build-isolation --no-deps -e .

# 1. Accelerate any real HuggingFace CausalLM (Qwen2.5, Llama-3, Mistral, DeepSeek, Gemma)
python exaforge/demos/hf_real_llm_benchmark.py --model Qwen/Qwen2.5-1.5B-Instruct

# 2. Verify all 15 elite kernels sequentially (generates data/verified_report_v1.json + data/dashboard.html)
python scripts/reproduce_all.py

# 3. Run 7B/8B/70B Pure-Silicon INT4 Showdown (vs Meta tinygemm, torchao, bitsandbytes, cuBLAS FP16)
python scripts/benchmark_70b_and_marlin.py

# 4. Run End-to-End 8-layer MoE + INT4 Transformer decode benchmark (with CUDA Graphs)
python exaforge/demos/e2e_moe_llm.py --cudagraph

# 5. Fetch & run 100% unattended blind discovery on official ScalingIntelligence/KernelBench
python scripts/fetch_blind_kernelbench.py
python scripts/run_autonomous_discovery.py --backend llm --generations 3 --max-tasks 12

# 6. Run full unit test suite (8/8 tests)
pytest -v
```

## Documentation & Artifacts

- [REPORT_V2.md](REPORT_V2.md) — Complete audited technical report (Phases 0–3: 15-kernel audit, A100/Blackwell INT4 showdown, real `Qwen2.5-7B-Instruct` LLM results, blind autonomous KernelBench evolution curve)
- [INVESTOR_MEMO.md](INVESTOR_MEMO.md) — Seed Investment Memo with full cross-silicon proof and business model
- [ENGINE_ARCHITECTURE.md](ENGINE_ARCHITECTURE.md) — Domain-agnostic MAP-Elites + Hermetic Verifier + NVRTC Dual-Backend architecture
- [THESIS.md](THESIS.md) — Core thesis and recursive discovery flywheel
- [`data/dashboard.html`](data/dashboard.html) — Standalone zero-CDN interactive investor & engineering dashboard
- [LICENSE](LICENSE) — Apache License 2.0
