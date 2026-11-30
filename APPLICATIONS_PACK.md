# EXAFORGE — Funding & Ecosystem Applications Pack (Copy-Paste Ready)

> **Order of Execution:** Complete the 10-minute Google Cloud H100/B200 run (`CLOUD_H100_RUNBOOK.md`) first so you can paste verified multi-silicon numbers into every bracketed `[H100/B200 ...]` slot below, then submit all 3 programs in the same week.

---

## 1. NVIDIA Inception Program (FREE · 0% Equity · Submit First)
**URL:** `https://www.nvidia.com/en-us/startups/`  
**Why first:** Zero equity, unlocks GPU cloud credits, preferred hardware pricing, direct CUDA/Blackwell engineering channels, and warm intros to hardware-focused VCs.

- **Company Name:** EXAFORGE
- **One-Line Pitch (max 150 chars):**
  > Autonomous recursive discovery engine that synthesizes verified, roofline-grade CUDA/PTX and Triton kernels for NVIDIA Blackwell and Hopper GPUs.
- **Company Description:**
  > EXAFORGE builds a physics-guided evolutionary discovery engine for GPU systems software. Rather than relying on manual CUDA craftsmanship or one-shot LLM code generation—which stalls at ~23.5% hardware roofline under audited benchmarks—EXAFORGE pairs MAP-Elites multi-island search, native NVRTC CUDA C++/PTX compilation, a persistent Primitive Knowledge Graph, and an incorruptible anti-cheat verifier (exact FP32 oracles, 64 MB L2 cache flushing, 18 dynamic OOD stress tests per kernel). On NVIDIA Blackwell (`sm_120`), EXAFORGE reaches 96.2% mean roofline across external KernelBench-Verified tasks (1.75× geomean over `torch.compile`), matches/beats Meta's hand-tuned `torchao`/`tinygemm` INT4 stack at up to 300.2 GB/s without offline 4D repacking, and delivers 263.8 tok/s (`12.22×` vs `torch.compile`) end-to-end on an 8-layer MoE+INT4 decoder. We are expanding directly to B200/H100 datacenter clusters and multi-GPU NVLink/NVFP4 workloads.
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
  > Today, EXAFORGE achieves 96.2% mean hardware roofline on external KernelBench-Verified tasks (4.1× higher than frontier LLMs' ~23.5%), beats Meta's native `aten::tinygemm` INT4 kernel by 1.11× and `bitsandbytes` by 2.24×–3.98× on Blackwell `sm_120` (matching compiled `torchao 0.18` without offline 4D weight repacking), and accelerates an 8-layer 1.66B MoE+INT4 decoder to 263.8 tok/s (`12.22×` vs `torch.compile`, `cos=1.000000`). `[Insert H100/B200 verified results here]`.
- **Why did you pick this idea to work on? Do you have domain expertise in this area?**
  > Software wrappers are commoditizing to zero, while AI labs and clouds burn tens of billions on inefficient GPU kernels because writing near-speed-of-light PTX/CUDA requires rare specialists and months per chip architecture. By turning kernel engineering into a closed-loop, hardware-verified evolutionary search problem, every breakthrough lowers compute cost directly—funding more compute and extending the exact same domain-agnostic discovery core to new accelerators (AMD/ASICs), EDA/silicon design, and physical sciences.
- **How far along are you?**
  > Working v2.0 engine with 15/15 audited benchmarks passing 18 OOD tests each, 107 logged generations, 10 verified silicon primitives, head-to-head production INT4 benchmarks against `torchao`/`tinygemm`/`bitsandbytes`/`cuBLAS`, an end-to-end 1.66B MoE+INT4 runtime demo (`exaforge.accelerate`), a clean zero-template `exaforge optimize` CLI, 1-command reproduction (`scripts/reproduce_all.py`), and cross-silicon datacenter validation (`scripts/cloud_run.sh`).
- **How do or will you make money?**
  > Enterprise runtime licensing + performance share (15%–25% of verified GPU bill reduction) for high-spend AI inference/training companies, followed by multi-hardware compiler bring-up contracts for non-NVIDIA chipmakers (AMD, custom ASICs) and proprietary IP licensing as the discovery engine expands beyond compute.

---

## 4. Public Launch Blueprint (X Thread + Show HN — Post ONLY After H100/B200 Verification)

### Hacker News Title (`Show HN`)
> `Show HN: EXAFORGE – Physics-guided evolutionary CUDA/PTX & Triton kernel discovery (96% Roofline on KernelBench)`

### X / Twitter Launch Thread (Hook + Proof)
1. **Tweet 1 (Hook + Chart):**
   > Frontier LLMs average ~23.5% hardware roofline and 0.88× speedup on audited KernelBench-Verified tasks.
   >
   > We built **EXAFORGE**—an autonomous physics-guided evolutionary engine (Triton + native CUDA C++/PTX via NVRTC) with an anti-cheat verifier (64 MB L2 flush, exact FP32 oracle, 18 dynamic OOD shapes).
   >
   > Results on Blackwell `sm_120` (+ `[H100/B200]`):
   > • 10/10 external KernelBench-Verified L2+L3: **96.2% mean roofline** (`1.75×` vs `torch.compile`, `3.10×` vs Eager)
   > • Autonomous INT4 PTX MMA kernel: **beats Meta `aten::tinygemm` (1.11×) & `bitsandbytes` (2.24×–3.98×)**, matches `torch.compile(torchao)` with zero offline 4D repacking
   > • End-to-end 1.66B MoE+INT4 LLM: **263.8 tok/s** (`12.22×` vs `torch.compile`, `cos=1.000000`)
   >
   > Fully reproducible in 1 command (`83s`). Repo + ledger + all 107 generations (including failures) below 🧵👇
2. **Tweet 2 (The Silicon Physics — Why It Worked):**
   > What actually broke the 23.5% wall wasn't prompt engineering—it was closing the loop with silicon physics:
   > • Found cross-warp 128B L2 cache-line splitting on `N=11008` → persistent `SPLIT_K=2` jumped bandwidth from `160 → 300.2 GB/s` (90.7% GDDR7 peak)
   > • Replaced 80 warp shuffles in MoE Top-K with IEEE-754 `float↔u32` bijection + `redux.sync.max.u32` → `373 GB/s` (`15.98×` compile on `E=128`)
   > • Every failure (32-way SMEM bank conflicts, FP16 extreme cancellation, register spills) is logged in `ledger.jsonl` so future islands never repeat dead ends.
3. **Tweet 3 (Honest Limitations — Builds Instant Hacker News Respect):**
   > Where we DON'T beat cuBLASLt: on pure dense FP16 GEMMs (`kb_l2_56/95/99`), NVIDIA's hand-written cuBLASLt SASS hits 27–32 TFLOPs on Blackwell boost clocks (already at the hardware ceiling). We publish those numbers openly alongside our wins.
4. **Tweet 4 (CTA — Design Partners & Seed):**
   > Try it in 1 command: `python scripts/reproduce_all.py` (Apache-2.0).
   > If your team spends $50k+/mo on LLM/MoE/quantized GPU inference and wants to test `exaforge.accelerate(model)` on your bottlenecks—or you invest in autonomous discovery / AI infra—DMs are open.
