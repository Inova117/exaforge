# EXAFORGE — Seed Investment Memo

**Category:** Autonomous Recursive Scientific & Systems Discovery  
**Initial Wedge:** Self-Evolving GPU Kernel & AI Compiler Synthesis (Triton + Native CUDA C++/PTX)  
**Target Silicon:** NVIDIA Blackwell (`sm_120`, `sm_100a`), Ampere Datacenter (`sm_80` A100-SXM4-80GB), Hopper (`sm_90a`), heterogeneous accelerators  
**Repository & Reproducible Audit:** `Inova117/exaforge` *(1-command reproduction in 83s on Blackwell / 162s on A100-SXM4-80GB)*  

---

## 1. The Thesis: From Abundant Code to Autonomous Discovery

Software generation is collapsing toward zero marginal cost. Over the next decade, generational value ($100B–$1T+) will not accrue to wrapper applications—it will accrue to **Autonomous Discovery Engines** that pair multi-agent reasoning with **exact physical or mathematical verification** to invent proprietary IP that did not exist in any training set.

DeepMind's **AlphaEvolve** proved this paradigm internally on TPU circuits, matrix multiplication, and datacenter scheduling—but remains closed inside Google. **Periodic Labs ($300M Seed)** and **Lila Sciences ($550M+)** validated the capital appetite for autonomous discovery in materials and wet-labs.

**EXAFORGE** builds the domain-agnostic **Recursive Discovery Engine**—starting with the highest-leverage, zero-permission, immediately monetizable physical frontier on Earth: **silicon efficiency for AI compute.**

### The Recursive Flywheel
```text
EXAFORGE Discovery Engine (v1)
  └─▶ Synthesizes verified SOTA GPU kernels (PTX / CUDA / Triton) faster than compilers
        └─▶ Cuts AI inference & training GPU bills by 20–50%+ (immediate enterprise revenue)
              └─▶ Revenue & IP fund dedicated compute clusters + lower our own search cost
                    └─▶ EXAFORGE (v2 → vN) scales to EDA/chips, compression, materials & atoms
```

---

## 2. The Market Bottleneck (2026 Reality)

AI labs, clouds, and inference providers burn tens of billions annually on GPU hours where compilers leave massive physical performance on the table—particularly on **quantized decode (INT4/FP4)**, **Mixture-of-Experts (MoE) routing**, **non-standard attention (ReLU/Softcap)**, and **multi-operator fusions**.

Yet current autonomous coding agents fail sharply under rigorous evaluation:
- On audited benchmarks (**KernelBench-Verified**, TF32 enabled, multi-distribution OOD shapes, anti-cheat harness), frontier LLMs achieve only **21%–23.5% of physical hardware roofline** and **~0.88× geometric mean speedup** against properly configured PyTorch.
- **46.6%** of functionally correct LLM-generated kernels are slower than eager PyTorch.

**Why they fail:** They rely on one-shot generation or blind single-file hill-climbing without hardware-physics telemetry, behavioral diversity, or reusable algorithmic memory.

---

## 3. The EXAFORGE Breakthrough Architecture

EXAFORGE separates a **100% domain-agnostic recursive core** (`exaforge/core/`) from **hermetic physical verification plugins** (`exaforge/domains/`):

1. **MAP-Elites Multi-Island Archive:** Preserves elite algorithms across behavioral niches (bottleneck regime × roofline tier × complexity) and detects stagnation automatically to force structural pivots instead of trivial hyperparameter tweaks.
2. **Silicon-Physics Feedback Loop:** Empirically measures each GPU's true sustainable DRAM bandwidth and Tensor Core TFLOPs (`hardware.py`), diagnosing exact bottlenecks (L2 cache-line splitting, register spills, SM wave quantization, MIO shuffle ceilings) on every generation.
3. **Incorruptible Hermetic Verifier:** Isolated subprocess per candidate, exact FP32 oracle (`allow_tf32=False`), fair speed baselines (`allow_tf32=True`), explicit **64 MB L2 cache flush** before every CUDA-Event iteration, and **18 OOD stress tests** (including hidden prime/non-power-of-2 shapes and extreme distributions with `σ=8.0` and exact zeros).
4. **Dual Backend (Triton + Native CUDA C++/PTX via NVRTC):** Compiles native `sm_{major}{minor}` CUBIN/PTX directly through CUDA Driver API with zero system `nvcc` dependency.
5. **Persistent Primitive Knowledge Graph:** Distills verified breakthroughs into reusable hardware/algebraic motifs (`data/primitives.json`) that cross-pollinate to brand-new, unseen PyTorch modules via `exaforge optimize <module.py>` and deploy via a 1-line runtime (`model = exaforge.accelerate(model)`).

---

## 4. Audited Cross-Silicon Proof (Zero Smoke — Blackwell `sm_120` + Datacenter `A100-SXM4-80GB`)

All results below were verified sequentially under our incorruptible hermetic harness across **two completely different NVIDIA architectures**:
1. **NVIDIA RTX 5060 Blackwell (`sm_120`):** `331.04 GB/s` empirical GDDR7, `21.65 TFLOPs` FP16 (`26 SMs`) — where the 10 primitives were evolved (`107` logged generations).
2. **NVIDIA A100-SXM4-80GB Datacenter (`sm_80`):** `1,655.79 GB/s` empirical HBM2e, `258.81 TFLOPs` FP16 (`108 SMs`) — **zero-edit cross-silicon run** via `bash scripts/cloud_run.sh` ([`data/a100/cloud_comparison_nvidia_a100_sxm4_80gb.json`](data/a100/cloud_comparison_nvidia_a100_sxm4_80gb.json)).

| Proof Pillar | **RTX 5060 Blackwell (`sm_120`)** | **Datacenter A100-SXM4-80GB (`sm_80`, zero-edit)** | Baseline / SOTA Reference |
| --- | :---: | :---: | --- |
| **External `KernelBench-Verified` (10 tasks: 6 L2 + 4 L3)** | **`10/10 PASS`** · **`96.2%` RF** · **`1.75×` compile** · **`3.10×` eager** | **`10/10 PASS` (10/10 beat compile!)** · **`1.91×` compile** · **`2.52×` eager** (`L3: 2.31×`) | Frontier LLMs: **`23.5%` RF** · **`0.88×` compile** |
| **Core LLM / MoE Suite (5 operators)** | **`5/5 PASS`** · **`86.3%` RF** · **`3.17×` compile** · **`18.54×` eager** | **`5/5 PASS`** · **`3.12×` compile** · **`8.80×` eager** · up to **`1,031 GB/s`** (`RMSNorm+SwiGLU`) | `CrossEntropy: 980 GB/s (2.45×)` · `RoPE+QKNorm: 856 GB/s (2.44×)` on A100 |
| **All 15 Audited Benchmarks Combined** | **`15/15 PASS`** (`12/15` beat compile) · **`2.05×` compile** · **`5.39×` eager** · **`90.7%` RF** | **`15/15 PASS` (`15/15` clean sweep over compile!)** · **`2.25×` compile** · **`3.83×` eager** | Zero-edit cross-architecture transfer (`sm_120` → `sm_80`) |
| **Production INT4 Head-to-Head (`M∈{1,4}`, `N∈{4096,11008}`)** | Beats `aten::tinygemm` (**`1.11×`**), `torchao` eager (**`1.10×`**), `bitsandbytes` (**`2.24×`**), `cuBLAS FP16` (**`3.08×`**); matches `torch.compile(torchao)` (**`0.97×`**) | Beats **`torchao` compiled (`3.72×`)**, `torchao` eager (**`2.46×`**), **`bitsandbytes NF4` (`2.64×`)**, `cuBLAS FP16` (**`1.16×`**), `compile ref` (**`3.92×`**) | A100 `aten::tinygemm` (`0.57×`) proves why 26-SM Blackwell tiles need target-native A100/H100 evolution (4×+ more headroom!) |
| **End-to-End 8-Layer MoE + INT4 LLM (1.66B)** | **`263.8 tok/s` (`M=1`, `12.22×` compile)** · **`782.7 tok/s` (`M=4`, `10.57×` compile)** · `cos=1.000000` | **`79.9 tok/s` (`M=1`, `6.18×` eager)** · **`312.6 tok/s` (`M=4`, `1.02×` compile / `6.15×` eager)** · `cos=1.000000` | 104 modules accelerated via `exaforge.accelerate(model)` with zero code changes |

> **Why the A100 INT4 Roofline gap (`16.4%` HBM2e vs `90.7%` Blackwell GDDR7) is our strongest thesis proof:** Running our **26-SM Blackwell-evolved** persistent INT4 kernel untouched on a **108-SM A100** still crushed `torchao` (`3.72×`) and `bitsandbytes` (`2.64×`), yet only used `271.6 GB/s` of A100's `1,655.8 GB/s` HBM2e (`16.4%` RF) because its `SPLIT_K` & persistent grid constants were discovered for 26 SMs. Static kernels always decay across silicon generations—EXAFORGE's evolutionary loop re-discovers optimal tiles automatically for every new chip (A100, H100, B200, MI350).

### Selected Non-Trivial Primitives Discovered
- **`k_permuted_mma_hoisted_int4_splitk` + `occupancy_adaptive_128b_persistent_sk2_int4`:** Commutative K-permutation maps 128-bit streaming `uint4` INT4 weights directly into `mma.sync.aligned.m16n8k16` Tensor Core fragments with zero SMEM transpose, exact FP32 hoisted scale/zero-point, and occupancy-adaptive 128B full cache-line bursts (`300.2 GB/s` = `90.7%` GDDR7 Roofline on `N=11008`, matching Meta's hand-tuned `tinygemm`/`torchao`).
- **`redux_shiftsort_bitonic_moe_topk` + `partition_fn_cancellation_moe`:** Algebraic cancellation of the global softmax partition function $Z$ combined with IEEE-754 `float↔u32` bijection and hardware `redux.sync.max.u32` (`10×` fewer warp shuffles; peaks at `373.0 GB/s` / `15.98×` compile on `E=128`).
- **`algebraic_linearity_colsum_gemv`:** Rewrites $O(MNK)$ GEMM+sum into $O(NK+MK)$ fused CUDA NVRTC (`11.24×` compile, `100%` Roofline).
- **`split_causal_flash_relu_attention` & `coalesced_smem_fused_ln_transpose`:** Custom fused attention kernels where PyTorch `SDPA` cannot fuse (`2.07×–2.69×` compile, `5.72×–6.87×` eager).

---

## 5. Business Model & Go-To-Market

1. **Immediate Enterprise Wedge (Months 1–12): Autonomous Inference & Training Accelerator**
   - **Product:** `exaforge.accelerate(model)` + `exaforge optimize <model>` for AI inference labs, coding/voice/video startups, and sovereign clouds running custom PyTorch/MoE/quantized models on NVIDIA Blackwell/Hopper and AMD ROCm.
   - **Pricing:** Enterprise license + **15%–25% of verified GPU compute savings** (zero-risk ROI: if a customer spends $2M/yr on inference GPUs and EXAFORGE cuts 35%, we capture $140k–$175k/yr automatically).
2. **Multi-Hardware Compiler Moat (Months 12–24):**
   - Because EXAFORGE discovers kernels from hardware physics rather than manual vendor libraries, it unlocks rapid bring-up on **AMD MI350/MI400, custom ASICs, TPUs, and edge NPUs**—solving the #1 strategic headache of every non-NVIDIA chipmaker.
3. **Domain Expansion to Physical IP (Year 2+):**
   - Plug the exact same domain-agnostic `exaforge/core/` engine into **EDA/circuit optimization, data/video codecs, and physics-verified materials/chemistry simulators** coupled with robotic cloud labs.

---

## 6. Seed Round Ask & Use of Funds

We are raising a **Seed Round ($5M–$15M, flexible based on lead partner and compute commitment)** to scale EXAFORGE from a proven single-founder Blackwell prototype into the world's fastest autonomous silicon & scientific discovery engine:

- **50% Dedicated Multi-Silicon Compute:** H100/B200/MI300X clusters for 24/7 multi-island evolutionary discovery across full KernelBench (250+ tasks), vLLM/SGLang production graphs, and multi-GPU NVLink communication kernels.
- **35% Founding Systems & Research Team (3–5 engineers):** World-class CUDA/PTX/LLVM compiler engineers and evolutionary RL researchers.
- **15% Commercial Piloting & Infrastructure:** Design-partner deployments with high-burn AI inference teams and formal verification tooling.

**Contact:** Martin · `github.com/Inova117/exaforge` *(full interactive dashboard, ledger, and 1-command reproduction available immediately upon request).*
