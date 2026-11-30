# EXAFORGE — Seed Investment Memo

**Category:** Autonomous Recursive Scientific & Systems Discovery  
**Initial Wedge:** Self-Evolving GPU Kernel & AI Compiler Synthesis (Triton + Native CUDA C++/PTX)  
**Target Silicon:** NVIDIA Blackwell (`sm_120`, `sm_100a`), Hopper (`sm_90a`), heterogeneous accelerators  
**Repository & Reproducible Audit:** `Inova117/exaforge` *(private pre-launch; 1-command reproduction in 83s)*  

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

## 4. Audited Proof (Zero Smoke — Reproducible in 83 Seconds)

All results below were verified sequentially on **NVIDIA RTX 5060 Blackwell (`sm_120`, 331.04 GB/s empirical GDDR7 bandwidth, 21.65 TFLOPs FP16)** across **107 logged evaluations** and **10 verified silicon primitives**:

| Proof Pillar | Metric | **EXAFORGE Result** | Baseline / SOTA Reference |
| --- | --- | :---: | --- |
| **External `KernelBench-Verified` (10 tasks: 6 L2 + 4 L3)** | 10/10 PASS (18 OOD each) | **`96.2%` Mean Roofline** · **`1.75×` compile** · **`3.10×` eager** | Frontier LLMs: **`23.5%` RF** · **`0.88×` compile** (**4.1× higher Roofline**) |
| **Core LLM / MoE Suite (5 operators)** | 5/5 PASS (18 OOD each) | **`86.3%` Mean Roofline** · **`3.17×` compile** · **`18.54×` eager** | Includes `INT4 MMA` (**`13.64×`** compile) & `MoE Redux` (**`10.63×`** compile) |
| **Head-to-Head vs Production INT4 Stack** | `M∈{1,4}, N∈{4096,11008}` | **Beats Meta `aten::tinygemm` (`1.11×`), `torchao 0.18` Eager (`1.10×`), `bitsandbytes` (`2.24×`, peak `3.98×`), `cuBLAS FP16` (`3.08×`)** | Matches `torch.compile(torchao)` (`0.97×` geomean; `1.16×` on `M=1,N=4096`) **without offline 4D weight repacking** |
| **End-to-End 8-Layer MoE + INT4 LLM (1.66B)** | Real Decode `tokens/sec` | **`263.8 tok/s` (`M=1`)** · **`782.7 tok/s` (`M=4`)** | `torch.compile`: `21.6` / `74.0 tok/s` (**`12.22×`** / **`10.57×`**) · `cos=1.000000` |
| **Cross-Silicon Datacenter (H100 / B200)** | `bash scripts/cloud_run.sh` | **`[PENDING 10-MIN GCP H100/B200 RUN]`** | Auto-profiles HBM3/HBM3e Roofline & emits `cloud_comparison_<gpu>.json` |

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
