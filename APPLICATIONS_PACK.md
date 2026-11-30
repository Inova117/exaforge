# EXAFORGE — Funding & Ecosystem Applications Pack (Copy-Paste Ready)

> **Status: READY TO SUBMIT NOW.** Verified cross-silicon results are complete on both **NVIDIA RTX 5060 Blackwell (`sm_120`)** and **Datacenter NVIDIA A100-SXM4-80GB (`sm_80`)** (`data/a100/cloud_comparison_nvidia_a100_sxm4_80gb.json`). Submit NVIDIA Inception first (0% equity, instant), then Google Cloud for Startups AI Tier & YC/Seed outreach.

---

## 1. NVIDIA Inception Program (FREE · 0% Equity · Submit First)
**URL:** `https://www.nvidia.com/en-us/startups/`  
**Why first:** Zero equity, unlocks GPU cloud credits, preferred hardware pricing, direct CUDA/Blackwell engineering channels, and warm intros to hardware-focused VCs.

- **Company Name:** EXAFORGE
- **One-Line Pitch (max 150 chars):**
  > Autonomous recursive discovery engine that synthesizes verified, roofline-grade CUDA/PTX and Triton kernels for NVIDIA Blackwell and Hopper GPUs.
- **Company Description:**
  > EXAFORGE builds a physics-guided evolutionary discovery engine for GPU systems software. Rather than relying on manual CUDA craftsmanship or one-shot LLM code generation—which stalls at ~23.5% hardware roofline under audited benchmarks—EXAFORGE pairs MAP-Elites multi-island search, native NVRTC CUDA C++/PTX compilation, a persistent Primitive Knowledge Graph, and an incorruptible anti-cheat verifier (exact FP32 oracles, 64 MB L2 cache flushing, 18 dynamic OOD stress tests per kernel). On NVIDIA Blackwell (`sm_120`), EXAFORGE reaches 96.2% mean roofline across external KernelBench-Verified tasks (1.75× geomean over `torch.compile`), beats Meta's native `aten::tinygemm` INT4 kernel (1.11×) and `bitsandbytes` (2.24×–3.98×) at up to 300.2 GB/s without offline 4D repacking, and delivers 263.8 tok/s (`12.22×` vs `torch.compile`) end-to-end on an 8-layer MoE+INT4 decoder. Ported with zero edits to datacenter **NVIDIA A100-SXM4-80GB (`sm_80`)**, EXAFORGE sweeps **15/15 tasks over `torch.compile`** (`2.25×` geomean all 15; `1.91×` KernelBench-Verified 10/10; `3.72×` faster than compiled `torchao 0.18` INT4 and `2.64×` faster than `bitsandbytes NF4`), scaling memory-bound LLM kernels past **1.03 TB/s HBM2e**. We are expanding directly to native H100/B200 datacenter evolution and multi-GPU NVLink/NVFP4 workloads.
- **How we use NVIDIA tech:**
  > Native CUDA 12.8+, NVRTC/CUDA Driver API (`sm_120`, `sm_100a`, `sm_90a`), PTX Tensor Core `mma.sync` and `redux.sync` primitives, Triton 3.6, PyTorch 2.11, and Blackwell NVFP4/INT4 inference workloads.
- **What we need from NVIDIA Inception:**
  > Cloud GPU credits for B200/H100 validation, technical alignment with NVIDIA Blackwell/CUTLASS/CuTe teams, and introductions to enterprise AI inference teams and infrastructure VCs.

---

## 2. Google Cloud for Startups — AI Tier (Up to $350,000 Non-Dilutive Credits)
**URL:** `https://cloud.google.com/startup/ai`

- **Product Summary:**
  > EXAFORGE is an autonomous AI compiler and kernel discovery engine that evolves verified CUDA/PTX and Triton kernels to approach physical GPU roofline limits, reducing LLM/MoE inference and training compute costs by 2×–12× over standard PyTorch stacks.
- **How we use Google Cloud & Gemini:**
  > 1. Multi-model evolutionary synthesis powered by Gemini frontier models driving our MAP-Elites discovery islands (`exaforge/core/evolution.py` & `optimizer.py`).
  > 2. GCE H100 / B200 / L4 GPU nodes running continuous hermetic kernel verification and multi-GPU scaling campaigns (`scripts/cloud_run.sh`).
  > 3. Target expansion to TPU / XLA kernel and compiler optimization.

---

## 3. Y Combinator Application Draft (Deep-Tech / AI Infrastructure Track)

- **Describe what your company does in 50 characters or less:**
  > Autonomous discovery engine for SOTA GPU kernels.
- **What is your company going to make? Please describe your product and what it does or will do:**
  > EXAFORGE is an autonomous recursive discovery engine—an open, commercial AlphaEvolve starting with GPU kernels and AI compilers. Given any PyTorch model or operator (`exaforge optimize <module.py>` or `model = exaforge.accelerate(model)`), EXAFORGE profiles the target silicon's empirical Roofline (DRAM bandwidth and Tensor Core TFLOPs), runs multi-island evolutionary search across Triton and native CUDA C++/PTX (via NVRTC), verifies every candidate inside an isolated anti-cheat harness (exact FP32 oracle, 64 MB L2 flush, 18 dynamic OOD shapes), and distills breakthroughs into a reusable Primitive Knowledge Graph.
  >
  > Today, EXAFORGE achieves 96.2% mean hardware roofline on external KernelBench-Verified tasks on Blackwell `sm_120` (4.1× higher than frontier LLMs' ~23.5%), beats Meta's native `aten::tinygemm` INT4 kernel by 1.11× and `bitsandbytes` by 2.24×–3.98× (matching compiled `torchao 0.18` without offline 4D weight repacking), and accelerates an 8-layer 1.66B MoE+INT4 decoder to 263.8 tok/s (`12.22×` vs `torch.compile`, `cos=1.000000`). On datacenter **NVIDIA A100-SXM4-80GB (`sm_80`)**, the exact same kernels run with zero edits and sweep **15/15 benchmarks over `torch.compile`** (`2.25×` geomean all 15; `1.91×` on KernelBench-Verified 10/10; `3.72×` faster than compiled `torchao` INT4 and `2.64×` faster than `bitsandbytes NF4`, hitting `1,031 GB/s` on fused RMSNorm+SwiGLU), while empirically showing why per-silicon evolution (26-SM vs 108-SM tiles) unlocks another 4×+ HBM2e headroom on datacenter GPUs.
- **Why did you pick this idea to work on? Do you have domain expertise in this area?**
  > Software wrappers are commoditizing to zero, while AI labs and clouds burn tens of billions on inefficient GPU kernels because writing near-speed-of-light PTX/CUDA requires rare specialists and months per chip architecture. By turning kernel engineering into a closed-loop, hardware-verified evolutionary search problem, every breakthrough lowers compute cost directly—funding more compute and extending the exact same domain-agnostic discovery core to new accelerators (AMD/ASICs), EDA/silicon design, and physical sciences.
- **How far along are you?**
  > Working v2.0 engine with 15/15 audited benchmarks passing 18 OOD tests each, 107 logged generations, 10 verified silicon primitives, head-to-head production INT4 benchmarks against `torchao`/`tinygemm`/`bitsandbytes`/`cuBLAS`, an end-to-end 1.66B MoE+INT4 runtime demo (`exaforge.accelerate`), a clean zero-template `exaforge optimize` CLI, 1-command reproduction (`scripts/reproduce_all.py`), and cross-silicon datacenter validation (`scripts/cloud_run.sh`).
- **How do or will you make money?**
  > Enterprise runtime licensing + performance share (15%–25% of verified GPU bill reduction) for high-spend AI inference/training companies, followed by multi-hardware compiler bring-up contracts for non-NVIDIA chipmakers (AMD, custom ASICs) and proprietary IP licensing as the discovery engine expands beyond compute.

---

## 4. Public Launch Blueprint (X Thread + Show HN — Cross-Silicon Verified)

### Hacker News Title (`Show HN`)
> `Show HN: EXAFORGE – Physics-guided evolutionary CUDA/PTX & Triton kernel discovery (96% RF Blackwell, 15/15 sweep on A100)`

### X / Twitter Launch Thread (Hook + Proof)
1. **Tweet 1 (Hook + Chart):**
   > Frontier LLMs average ~23.5% hardware roofline and 0.88× speedup on audited KernelBench-Verified tasks.
   >
   > We built **EXAFORGE**—an autonomous physics-guided evolutionary engine (Triton + native CUDA C++/PTX via NVRTC) with an anti-cheat verifier (64 MB L2 flush, exact FP32 oracle, 18 dynamic OOD shapes).
   >
   > Verified across **NVIDIA Blackwell `sm_120` + Datacenter `A100-SXM4-80GB` (`sm_80`)**:
   > • **10/10 external KernelBench-Verified L2+L3:** `96.2%` mean RF / `1.75×` compile on Blackwell; **10/10 clean sweep (`1.91×` compile, `2.31×` L3)** zero-edit on A100!
   > • **15/15 full suite on A100-SXM4-80GB:** **15/15 beat `torch.compile`** (`2.25×` geomean, `1,031 GB/s` RMSNorm+SwiGLU)
   > • **Autonomous INT4 PTX MMA kernel:** beats Meta `tinygemm` (`1.11×`) on Blackwell; beats compiled `torchao 0.18` (**`3.72×`**) & `bitsandbytes NF4` (**`2.64×`**) on A100 — zero offline 4D repacking
   > • **End-to-end 1.66B MoE+INT4 LLM:** **`263.8 tok/s`** (`12.22×` compile, `cos=1.000000`) on Blackwell; `312.6 tok/s` (`6.15×` eager) on A100
   >
   > Fully reproducible in 1 command. Repo + full ledger (including failures) below 🧵👇
2. **Tweet 2 (The Silicon Physics — Why It Worked):**
   > What actually broke the 23.5% wall wasn't prompt engineering—it was closing the loop with silicon physics:
   > • Found cross-warp 128B L2 cache-line splitting on `N=11008` → persistent `SPLIT_K=2` jumped bandwidth from `160 → 300.2 GB/s` (90.7% GDDR7 peak)
   > • Replaced 80 warp shuffles in MoE Top-K with IEEE-754 `float↔u32` bijection + `redux.sync.max.u32` → `373 GB/s` (`15.98×` compile on `E=128`)
   > • Every failure (32-way SMEM bank conflicts, FP16 extreme cancellation, register spills) is logged in `ledger.jsonl` so future islands never repeat dead ends.
3. **Tweet 3 (Honest Limitations — Builds Instant Hacker News Respect):**
   > Where we DON'T win (and why it proves our thesis):
   > • On pure dense FP16 GEMMs on Blackwell (`kb_l2_56/95/99`), NVIDIA's cuBLASLt SASS hits 27–32 TFLOPs boost (yet on A100 our Triton fusions beat `torch.compile` on all 3: `1.25×–1.67×`).
   > • Running our 26-SM Blackwell-evolved INT4 kernel *untouched* on a 108-SM A100 beat `torchao` `3.72×`, but hit only `16.4%` HBM2e RF (`0.57×` vs A100-tuned `tinygemm`)—empirically proving why static kernels decay across silicon and why per-chip evolution is mandatory.
4. **Tweet 4 (CTA — Design Partners & Seed):**
   > Try it in 1 command: `python scripts/reproduce_all.py` (Apache-2.0).
   > If your team spends $50k+/mo on LLM/MoE/quantized GPU inference and wants to test `exaforge.accelerate(model)` on your bottlenecks—or you invest in autonomous discovery / AI infra—DMs are open.
