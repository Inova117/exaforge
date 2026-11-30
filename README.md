# EXAFORGE

**Autonomous Physics-Guided GPU Kernel Discovery Engine & Production Runtime (Triton + Native CUDA C++/PTX via NVRTC).**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

EXAFORGE evolves verified **Triton** and **native CUDA C++/PTX (NVRTC — no system `nvcc` required)** GPU kernels under a strict, anti-cheat hermetic subprocess verifier (exact FP32 oracle with TF32 OFF, fair TF32-ON baselines, 64 MB L2 cache flush before every timed iteration, and 18 out-of-distribution dynamic-shape / extreme-distribution tests per task).

---

## Verified Headline Results (Cross-Silicon: RTX 5060 Blackwell `sm_120` + Datacenter `A100-SXM4-80GB` `sm_80`)

*All numbers reproduced verbatim from [`data/verified_report_v1.json`](data/verified_report_v1.json), [`data/production_int4_comparison.json`](data/production_int4_comparison.json), [`data/e2e_benchmark_v1.json`](data/e2e_benchmark_v1.json), and [`data/a100/cloud_comparison_nvidia_a100_sxm4_80gb.json`](data/a100/cloud_comparison_nvidia_a100_sxm4_80gb.json).*

### 1. Full 15-Operator Hermetic Audit (`scripts/reproduce_all.py` & `scripts/cloud_run.sh`)
| Benchmark Suite | Pass Rate (18 OOD / task) | **Blackwell `sm_120`** (vs Compile / Eager / RF) | **Datacenter A100-SXM4-80GB `sm_80`** *(zero-edit transfer)* | Reference |
| --- | :---: | :---: | :---: | --- |
| **Core LLM / MoE Operators (5)** | **5 / 5 (100%)** | **`2.80–3.17×`** / `16.34–18.54×` / **`79.5–86.3%` RF** | **`3.12×`** / `8.80×` (**`5/5` beat compile**, up to **`1,031 GB/s`**) | `RMSNorm+SwiGLU: 1,031 GB/s` · `CrossEntropy: 980 GB/s` on A100 |
| **KernelBench-Verified L2 + L3 (10)** | **10 / 10 (100%)** | **`1.75×`** / `3.10×` / **`96.2%` RF** | **`1.91×`** / `2.52×` (**`10/10` clean sweep**, `L3: 2.31×`) | Public Frontier LLMs: `0.88×` / `23.5%` RF |
| **All Verified Operators (15)** | **15 / 15 (100%)** | **`2.05×`** / `5.39×` / **`90.7%` RF** (`12/15` beat compile) | **`2.25×`** / `3.83×` (**`15/15` clean sweep over compile!**) | Zero-edit cross-architecture transfer (`sm_120` → `sm_80`) |

### 2. Anti-Strawman INT4 Decode Head-to-Head (`scripts/benchmark_vs_production_int4.py`)
Same 64 MB L2 flush every iteration, CUDA Events, `M ∈ {1, 4}`, `N ∈ {4096, 11008}`, `K = 4096`, `G = 128`:

| Baseline Library (Production Binary) | **Blackwell `sm_120`** *(evolved here)* | **A100-SXM4-80GB `sm_80`** *(zero-edit)* | Notes |
| --- | :---: | :---: | --- |
| **PyTorch/Meta `aten::_weight_int4pack_mm` (`tinygemm`)** | **1.11× faster** | **0.57×** *(26-SM vs 108-SM tiles)* | EXAFORGE uses raw row-major `(N, K/2)` without offline 4D repacking; A100 gap proves why per-silicon evolution matters |
| **`torchao 0.18.0` `Int4WeightOnlyConfig` (Eager)** | **1.10× faster** | **2.46× faster** | `tile_packed_to_4d`, `group_size=128` |
| **`torch.compile(torchao 0.18.0)`** | **0.97× (parity)** | **3.72× faster** | Up to **`4.72×` faster** on A100 (`M=4, N=4096`) and `1.16×` on Blackwell (`M=1, N=4096`) |
| **`bitsandbytes 0.50.2` (`Linear4bit` NF4 / FP4)** | **2.21× / 2.24× faster** | **2.64× / 2.51× faster** | Up to **`3.95×`** on Blackwell and **`3.20×`** on A100 |
| **NVIDIA `cuBLAS FP16 F.linear`** | **3.08× faster** | **1.16× faster** | 4× smaller weight footprint vs FP16; up to **`3.84×`** on Blackwell and **`1.33×`** on A100 (`369 GB/s`) |
| **`torch.compile` INT4 Reference** | **7.44×–13.64× faster** | **3.92× faster** | Up to **`14.14×`** (`300.2 GB/s` = `90.7%` GDDR7 RF) on Blackwell; **`5.68×`** on A100 |

### 3. End-to-End 8-Layer MoE + INT4 Transformer Decode (`exaforge/demos/e2e_moe_llm.py`)
1.66B INT4 parameter Qwen3/DeepSeek-mini decoder (`865.6 MB` VRAM, `KV=256`, `E=128` top-8, **104 modules automatically accelerated** via `exaforge.accelerate(model)`):
- **Blackwell `sm_120`:** `M=1`: **`263.8 tok/s`** (**`12.22×`** compile / **`97.13×`** eager) · `M=4`: **`782.7 tok/s`** (**`10.57×`** compile / **`71.52×`** eager) · `cos = 1.000000`
- **Datacenter A100-SXM4-80GB `sm_80` *(zero-edit)*:** `M=1`: **`79.9 tok/s`** (`0.94×` compile / **`6.18×`** eager) · `M=4`: **`312.6 tok/s`** (**`1.02×`** compile / **`6.15×`** eager) · `cos = 1.000000`

---

## Quickstart

```bash
# Install editable into your CUDA 12.8+ Python environment
pip install --no-build-isolation --no-deps -e .

# 1. Verify all 15 elite kernels sequentially (generates data/verified_report_v1.json + data/dashboard.html)
python scripts/reproduce_all.py

# 2. Run anti-strawman INT4 head-to-head vs torchao, tinygemm, bitsandbytes, cuBLAS FP16
python scripts/benchmark_vs_production_int4.py

# 3. Run End-to-End 8-layer MoE + INT4 Transformer decode benchmark
python exaforge/demos/e2e_moe_llm.py

# 4. Optimize any arbitrary KernelBench-format PyTorch Model file:
#    - With API key (GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY): closed-loop LLM evolution + transcripts
#    - Without API key (--backend local): general runtime + TorchInductor sweep + silicon-physics prompt emission
python -m exaforge optimize exaforge/demos/unseen_gemma3_softcap_attn.py --backend auto --generations 3

# 5. One-click cloud deployment & cross-GPU comparison on fresh H100 / B200 / L4 Linux VMs
bash scripts/cloud_run.sh
```

## Documentation & Artifacts

- [REPORT_V2.md](REPORT_V2.md) — Complete audited V2 technical report (15-kernel table, production INT4 comparison, E2E tokens/sec, silicon physics lessons)
- [ENGINE_ARCHITECTURE.md](ENGINE_ARCHITECTURE.md) — Domain-agnostic MAP-Elites + Hermetic Verifier + NVRTC Dual-Backend architecture
- [THESIS.md](THESIS.md) — Core thesis and recursive discovery flywheel
- [`data/dashboard.html`](data/dashboard.html) — Standalone zero-CDN interactive investor & engineering dashboard
- [LICENSE](LICENSE) — Apache License 2.0
