# EXAFORGE — Seed Investment Memo

**Category:** Autonomous Recursive Scientific & Systems Discovery  
**Initial Wedge:** Self-Evolving GPU Kernel & AI Compiler Synthesis (Triton + Native CUDA C++/PTX) + Production LLM Runtime  
**Target Silicon:** NVIDIA Blackwell (`sm_120`, `sm_100a`), Ampere Datacenter (`sm_80` A100-SXM4 80GB & 40GB), Hopper (`sm_90a`), heterogeneous accelerators  
**Repository & Reproducible Audit:** `Inova117/exaforge` *(1-command reproduction + full raw LLM transcripts & audited JSONs)*  

---

## 1. The Thesis: From Abundant Code to Autonomous Discovery

Software generation is collapsing toward zero marginal cost. Over the next decade, generational value ($100B–$1T+) will not accrue to wrapper applications—it will accrue to **Autonomous Discovery Engines** that pair multi-agent reasoning with **exact physical or mathematical verification** to invent proprietary IP that did not exist in any training set.

DeepMind's **AlphaEvolve** proved this paradigm internally on TPU circuits, matrix multiplication, and datacenter scheduling—but remains closed inside Google. **Periodic Labs ($300M Seed)** and **Lila Sciences ($550M+)** validated the capital appetite for autonomous discovery in materials and wet-labs.

**EXAFORGE** builds the domain-agnostic **Recursive Discovery Engine**—starting with the highest-leverage, zero-permission, immediately monetizable physical frontier on Earth: **silicon efficiency for AI compute.**

### The Recursive Flywheel
```text
EXAFORGE Discovery Engine (v1)
  └─▶ Synthesizes verified SOTA GPU kernels (PTX / CUDA / Triton) faster than Meta/NVIDIA libraries
        └─▶ Cuts real LLM & MoE inference GPU bills by 2×–5×+ (immediate enterprise revenue via exaforge.accelerate_hf)
              └─▶ Revenue & IP fund dedicated compute clusters + lower our own search cost
                    └─▶ EXAFORGE (v2 → vN) scales to AMD/ASICs, EDA/chips, codecs, materials & atoms
```

---

## 2. The Market Bottleneck (2026 Reality)

AI labs, clouds, and inference providers burn tens of billions annually on GPU hours where compilers and static vendor libraries leave massive physical performance on the table—particularly on **quantized decode (INT4/FP4)**, **Mixture-of-Experts (MoE) routing**, **non-standard attention (ReLU/Softcap)**, and **multi-operator fusions**.

Yet current autonomous coding agents fail sharply under rigorous evaluation:
- On audited benchmarks (**KernelBench-Verified**, TF32 enabled, multi-distribution OOD shapes, anti-cheat harness), frontier LLMs achieve only **21%–23.5% of physical hardware roofline** and **~0.88× geometric mean speedup** against properly configured PyTorch.
- **46.6%** of functionally correct LLM-generated kernels are slower than eager PyTorch.
- Static hand-tuned kernels decay across chip generations: running our own 26-SM Blackwell kernel untouched on a 108-SM A100 initially scored only `0.57×` vs Meta `aten::tinygemm` (`16.4%` HBM2e)—until EXAFORGE's target-native silicon evolution inverted it to **`1.351×` faster than Meta `aten::tinygemm`** (`1,135 GB/s`, `68.4%` HBM2e; `70.8%` on Llama-3-70B FFN)!

---

## 3. The EXAFORGE Breakthrough Architecture

EXAFORGE separates a **100% domain-agnostic recursive core** (`exaforge/core/`) from **hermetic physical verification plugins** (`exaforge/domains/`) and a **1-line production runtime** (`exaforge/runtime/`):

1. **MAP-Elites Multi-Island Archive:** Preserves elite algorithms across behavioral niches and detects stagnation automatically to force structural pivots instead of trivial hyperparameter tweaks.
2. **Silicon-Physics Feedback Loop:** Empirically measures each GPU's true sustainable DRAM bandwidth and Tensor Core TFLOPs (`hardware.py`), probing live shapes/parameters and diagnosing exact hardware bottlenecks on every generation.
3. **Incorruptible Hermetic Verifier:** Isolated subprocess per candidate, exact FP32 oracle (`allow_tf32=False`), fair speed baselines (`allow_tf32=True`), explicit **64 MB L2 cache flush** before every CUDA-Event iteration, and multi-distribution OOD stress tests (including structural zero-mask preservation).
4. **Dual Backend (Triton + Native CUDA C++/PTX via NVRTC):** Compiles native `sm_{major}{minor}` CUBIN/PTX directly through CUDA Driver API with zero system `nvcc` dependency and a zero-allocation reusable launcher (`CudaFunction`).
5. **Self-Growing Primitive Knowledge Graph & 1-Line Production Runtime:** Automatically distills verified breakthroughs (`≥ 1.10×` vs `torch.compile`) into `primitives.json` for downstream unseen tasks, and deploys directly on real HuggingFace LLMs via `exaforge.accelerate_hf(model)` + `ExaforgeStaticDecodeRunner` (`StaticCache` CUDA Graphs).

---

## 4. Undeniable Audited Cross-Silicon Proof (Phases 1–3 Complete, Zero Smoke)

All metrics below were verified sequentially under our incorruptible hermetic harness across **three real NVIDIA GPUs** (**RTX 5060 Blackwell `sm_120`**, **Datacenter `A100-SXM4-80GB` `sm_80`**, and **Datacenter `A100-SXM4-40GB` `sm_80`**):

| Proof Pillar | **Datacenter A100 (`sm_80`: 80GB & 40GB)** | **RTX 5060 Blackwell (`sm_120`)** | Industry Baseline / Competitor |
| --- | :---: | :---: | --- |
| **Real Open-Weight HuggingFace LLM (`exaforge.accelerate_hf`)** | **`Qwen/Qwen2.5-7B-Instruct` (A100-40GB):** **`140.8 tok/s`** (`M=1`) · **`536.5 tok/s`** (`M=4`) · **`5,470 MB`** VRAM (`2.66×` smaller) · **`PPL = 26.75`** *(better than FP16 `27.39`!)* · `exact=True` | **`Qwen/Qwen2.5-1.5B-Instruct`:** **`135.2 tok/s`** (`M=1`) · **`22.52 ms`** fused Triton prefill TTFT (`11.93×` faster dequant) · **`1,172 MB`** VRAM · `PPL = 45.34` | **Beats ALL 3 libraries on 7B:** **`1.182×`** vs `torchao INT4 + CG` (`119.1 tok/s`, `PPL 29.47`) · **`1.680×`** vs `bnb NF4 + CG` (`83.8 tok/s`) · **`2.106×`** vs `HF FP16 + CG` (`66.9 tok/s`) · **`5.384×`** vs `HF FP16 Eager` |
| **Pure-Silicon INT4 Showdown (`g029_i3` CUDA PTX, Zero 4D Repacking)** | **A100-80GB (4 shapes):** **`1.351×`** vs Meta `aten::tinygemm` · **`1.067×`** vs `torch.compile(torchao)` · **`2.064×`** vs `bnb NF4` · **`2.153×`** vs `cuBLAS FP16` (**`1,135 GB/s`** = `68.4%` HBM2e)<br>**A100-40GB (7B/8B/70B, 7/7 sweep):** **`1.261×`** vs `tinygemm` · **`954.3 GB/s` (`70.8%` RF) on `Llama-3-70B FFN`** | **4/4 clean sweep:** **`1.281×`** vs Meta `aten::tinygemm` · **`1.048×`** vs `torch.compile(torchao)` · **`2.338×`** vs `bnb NF4` · **`3.105×`** vs `cuBLAS FP16` | Operates directly on standard row-major `(N, K/2)` weights (zero offline 4D repacking, optional fused bias, `64 regs / 0 B spill`) |
| **End-to-End 8-Layer MoE + INT4 Decoder (1.66B, 104 modules + CG)** | **`M=1`: `522.8 tok/s` (`1.91 ms`) = `5.49×`** vs `torch.compile(reduce-overhead)` · **`M=4`: `1,819.4 tok/s` (`2.20 ms`) = `5.32×`** vs `torch.compile(reduce-overhead)` · `cos=1.000000` | **`M=1`: `263.8 tok/s` (`12.22×` compile)** · **`M=4`: `782.7 tok/s` (`10.57×` compile)** · `cos=1.000000` | Fair head-to-head against `torch.compile(mode="reduce-overhead")` CUDA Graphs |
| **External `KernelBench-Verified` (10 tasks: 6 L2 + 4 L3) + Core 5** | **`15/15 PASS` (`15/15` clean sweep over `torch.compile`!)** · **`2.25×` compile** (`1.91×` KB10, `2.31×` L3) · **`3.83×` eager** · **`1,031 GB/s`** (`RMSNorm+SwiGLU`) | **`15/15 PASS`** · **`90.7%` RF** (`96.2%` KB10) · **`2.05×` compile** · **`5.39×` eager** | Public Frontier LLM SOTA on KB-Verified: **`23.5%` RF** · **`0.88×` compile** |
| **100% Unattended Blind `ScalingIntelligence/KernelBench` (12 unseen L1/L2/L3 tasks)** | Harness verified & ready for 40GB/80GB A100/H100 sweeps (`scripts/run_autonomous_discovery.py`) | **`8/9` executable PASS (`88.9%`)** in 3 gens (`Gen 1: 55.6% → Gen 3: 88.9%`) · **`5/9` custom Triton** · **`5/9` `fast_1`** · **`1.258×` compile on L3 `1_MLP` (`2.56 GB`)** + **auto-distilled primitive** (`$0.00` Free Tier Flash, 27 raw transcripts) | Zero human intervention, zero cherry-picking (`seed=2026`), every failure & 8 GB OOM logged transparently |

### Selected Non-Trivial Silicon Primitives Discovered
- **`lop3_byteperm_gsk_mma_int4` (`g029_i3`):** Single-instruction `lop3.b32(0xEA)` + `__byte_perm` nibble unpack into commutative-K `mma.sync.aligned.m16n8k16` (`64 regs, 0 B spill`), optional fused bias, and occupancy-adaptive Global Split-K — beating Meta's `aten::tinygemm` by **`1.351×` on A100-80GB** and **`1.281×` on Blackwell** with zero offline 4D repacking.
- **`fused_triton_int4_fp16_u32_dequant`:** Single-pass Triton INT4→FP16 prefill dequantizer packing `(even_k, odd_k)` into coalesced 32-bit stores (`11.93×` faster than PyTorch eager, `248.1 GB/s`, cutting real LLM prefill TTFT to `22.52 ms` — parity with FP16 `20.35 ms`).
- **`redux_shiftsort_bitonic_moe_topk` + `partition_fn_cancellation_moe`:** Algebraic cancellation of the softmax partition function $Z$ + IEEE-754 `float↔u32` bijection + hardware `redux.sync.max.u32` (`10×` fewer warp shuffles; `373.0 GB/s`, `15.98×` compile on `E=128`).
- **`algebraic_linearity_colsum_gemv`:** Rewrites $O(MNK)$ GEMM+sum into $O(NK+MK)$ fused CUDA NVRTC (`11.24×` compile, `100%` Roofline).
- **`auto_kb_blind_l3_001_kb_blind_l3_001_g002_i1`:** First fully unattended self-distilled primitive from our blind KernelBench run (fused cuBLAS + vectorized 64-bit-indexed Triton Bias+ReLU achieving `1.258×` vs `torch.compile` on 2.56 GB Level 3 MLP).

---

## 5. Business Model & Go-To-Market

1. **Immediate Enterprise Wedge (Months 1–12): Autonomous LLM & MoE Inference Runtime**
   - **Product:** `exaforge.accelerate_hf(model)` + `exaforge optimize <model>` for AI inference labs, coding/voice/video startups, and sovereign clouds running open-weight LLMs (`Qwen`, `Llama`, `DeepSeek`, `Mistral`) on NVIDIA Ampere/Hopper/Blackwell and AMD ROCm.
   - **Pricing:** Enterprise license + **15%–25% of verified GPU compute savings** (zero-risk ROI: cutting 2×+ inference latency on real 7B–70B models pays for itself in week one).
2. **Multi-Hardware Compiler Moat (Months 12–24):**
   - Because EXAFORGE discovers kernels from hardware physics rather than manual vendor libraries, it unlocks rapid bring-up on **AMD MI350/MI400, custom ASICs, TPUs, and edge NPUs**—solving the #1 strategic bottleneck of every non-NVIDIA chipmaker.
3. **Domain Expansion to Physical IP (Year 2+):**
   - Plug the exact same domain-agnostic `exaforge/core/` engine into **EDA/circuit optimization, data/video codecs, and physics-verified materials/chemistry simulators** coupled with robotic cloud labs.

---

## 6. Seed Round Ask & Use of Funds

We are raising a **Seed Round ($5M–$15M, flexible based on lead partner and compute commitment)** to scale EXAFORGE from a proven, cross-silicon-audited production engine into the world's fastest autonomous silicon & scientific discovery engine:

- **50% Dedicated Multi-Silicon Compute:** H100/B200/MI300X clusters for 24/7 multi-island evolutionary discovery across full KernelBench (250+ tasks), vLLM/SGLang production serving graphs, FP4/NVFP4 kernels, and multi-GPU NVLink communication kernels.
- **35% Founding Systems & Research Team (3–5 engineers):** World-class CUDA/PTX/LLVM compiler engineers and evolutionary RL researchers.
- **15% Commercial Piloting & Infrastructure:** Design-partner deployments with high-burn AI inference teams and formal verification tooling.

**Contact:** Martin · `github.com/Inova117/exaforge` *(full interactive dashboard, raw blind discovery transcripts, real Qwen2.5-7B/1.5B benchmarks, and 1-command reproduction available immediately upon request).*
