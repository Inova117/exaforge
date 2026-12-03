# EXAFORGE — Technical Architecture (Verified INT4 Runtime & Hermetic Verifier)

## 1. Design Philosophy

EXAFORGE separates three concrete layers: a **1-line Zero-Repack INT4 GPU Runtime** (`exaforge/runtime/`), a **Hermetic Anti-Cheat GPU Kernel Verifier** (`exaforge/domains/gpu_kernels/`), and an **early-stage multi-island search prototype** (`exaforge/core/`).

```text
├── README.md                     # Audited overview & quickstart
├── THESIS.md                     # Technical thesis (Zero-Smoke positioning)
├── ENGINE_ARCHITECTURE.md        # This document
├── REPORT_V2.md                  # Audited cross-silicon technical report
├── INVESTOR_MEMO.md              # Seed memo (100% traced to data/*.json)
├── GRANTS_SUBMISSION_PACK.md     # Non-dilutive GPU grants submission pack
├── APPLICATIONS_PACK.md          # Ecosystem & launch drafts (frozen)
├── FUNDING_PLAYBOOK.md           # 45-day operational war plan
├── CLOUD_H100_RUNBOOK.md         # A100/H100/B200 K1-K3 cloud validation runbook
├── pyproject.toml                # Package definition
├── .github/workflows/docs-audit.yml  # Automated CI gate for docs-vs-JSON
├── data/                         # Audited benchmark JSONs & immutable ledger
│   ├── hardware_profile.json     # Empirical GPU roofline (measured BW + TFLOPs)
│   ├── ledger.jsonl              # Append-only candidate evaluation ledger
│   ├── primitives.json           # Reusable kernel primitives
│   ├── a100/                     # Earlier A100-SXM4 (40GB & 80GB) JSONs
│   └── a100_k1_k3/               # Primary P0-3 A100-40GB K1-K3 audited JSONs (commit b280269)
├── scripts/
│   ├── audit_docs_vs_json.py     # Zero-Smoke ±0.5 ULP docs-vs-JSON CI gate
│   ├── k1_k3_cloud_suite.sh      # 1-command datacenter K1-K3 validation suite
│   ├── benchmark_70b_and_marlin.py  # Interleaved cold-L2 95% CI & Marlin showdown
│   └── reproduce_all.py          # 15-operator hermetic audit runner
└── exaforge/
    ├── cli.py                    # CLI entrypoint
    ├── runtime/                  # Production 1-line INT4 runtime (CUDA PTX + Triton)
    │   ├── accelerator.py        # exaforge.accelerate(model) + CUDA Graphs
    │   ├── hf_accelerator.py     # exaforge.accelerate_hf(model) + StaticCache CG
    │   └── cuda_backend.py       # Zero-alloc NVRTC + CUDA Driver API launcher
    ├── domains/
    │   └── gpu_kernels/          # Hermetic anti-cheat verification harness
    │       ├── hardware.py       # Empirical Roofline measurement (GB/s + TFLOPs)
    │       ├── benchmarks.py     # Core LLM/MoE operators
    │       ├── kernelbench_suite.py  # KernelBench L2/L3 tasks (18 OOD checks/task)
    │       ├── verifier.py       # Isolated subprocess verifier (FP32 oracle + 64 MB L2 flush)
    │       └── seeds/            # Baseline Triton kernels
    └── core/                     # Early R&D multi-island MAP-Elites prototype
        ├── types.py              # Typed EvalResult / Candidate contracts
        ├── provenance.py         # Git + source_tree_sha256 cryptographic fingerprinting
        ├── ledger.py             # Append-only JSONL ledger & primitive store
        ├── archive.py            # Multi-island MAP-Elites archive
        ├── evaluator.py          # DomainEvaluator protocol
        └── optimizer.py          # Zero-hardcoding local/LLM search loop (prototype)
```

---

## 2. Core Components

### A. Zero-Repack INT4 Inference Runtime (`exaforge/runtime/`)
- **Native CUDA C++/PTX via NVRTC (`cuda_backend.py`):** Compiles `sm_{major}{minor}` kernels directly through NVRTC and the CUDA Driver API with zero system `nvcc` dependency and a zero-allocation `CudaFunction` launcher.
- **Row-Major `(N, K/2)` Weights (`g029_i3`):** Operates directly on packed row-major INT4 weights without offline 4D repacking or `find_multiple(K, 1024)` padding. *Provenance (`data/ledger.jsonl:113`):* `g029_i3` has `parent_id: null` and `0` transcripts — it is an **expert-written CUDA PTX kernel verified by EXAFORGE's hermetic harness** (no autonomous lineage).
- **1-Line HuggingFace Integration (`hf_accelerator.py`):** Wraps CausalLMs via `exaforge.accelerate_hf(model)` with fused Triton RMSNorm, fused Triton INT4→FP16 prefill, and `transformers.StaticCache` CUDA Graph capture (`lm_head` symmetrically excluded).

### B. Hermetic Anti-Cheat Verifier (`exaforge/domains/gpu_kernels/verifier.py`)
1. **Isolated Subprocess Execution:** Each candidate compiles and executes in an isolated child process with strict timeouts so CUDA faults or OOMs never corrupt the harness.
2. **Exact Numerical Oracle & 18 OOD Tests:** Compares outputs against an exact FP32 reference (`allow_tf32=False`) across normal, uniform, extreme, and zero-mask distributions plus non-power-of-2 dynamic shapes.
3. **Fair Benchmarking & Provenance:**
   - Explicit warmup + **`64 MB` physical L2 cache flush** before every CUDA-Event iteration.
   - Fair baselines with TF32 enabled; `verifier.py` defaults to `max-autotune-best` (`min` of `max-autotune` and `max-autotune-no-cudagraphs` per shape since commit `14183b7`; historical `data/verified_report_v1.json` and `data/a100/verified_report_nvidia_a100_sxm4_80gb.json` used `mode="default"`).
   - Cryptographic `source_tree_sha256` fingerprinting (`exaforge/core/provenance.py`) covering `exaforge/`, `scripts/`, and `data/generated/`.

### C. Early-Stage Multi-Island Search Prototype (`exaforge/core/`)
- Maintains a MAP-Elites behavioral grid (`archive.py`) and primitive store (`ledger.py`) coupled to the hermetic verifier.
- **Current Empirical Status:** In our unattended 12-task blind `ScalingIntelligence/KernelBench` run on an `8 GB` RTX 5060 (`data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json`), the prototype achieved `8/9` executable PASS (`88.9%`) and `1.0273×` vs eager, but **`0.8511×` geomean vs `torch.compile`** (`1/9` wins, `11.42%` mean RF). It is treated strictly as an R&D line gated on future datacenter compute, not a current product claim.

---

## 3. Target Operators & Roadmap

| Operator | Workload Role | Physical Regime |
|---|---|---|
| `fused_rmsnorm_swiglu` | Residual + RMSNorm + SwiGLU fusion across Transformer blocks | Memory-Bandwidth Bound |
| `fused_moe_router_topk` | Logits → Softmax → Top-K → weight renormalization for MoE routing | Launch Latency & Reduction Bound |
| `fused_int4_dequant_gemv` | Group-wise INT4 dequantization (`G=128`) fused with GEMV (`M=1..4`) | Strict Memory-Bandwidth Bound |

**Audited Datacenter Baseline & Roadmap Targets (zero H100/H200/B200/GB200/FP4 JSONs on disk):**
- **A100-SXM4-40GB Completed (`data/a100_k1_k3/`, commit `b280269`):** K2 PASS (`1.0487×` vs `torch.compile(torchao, mode="max-autotune-no-cudagraphs")`, peak `1,207.8 GB/s`), K3 PASS (`119.03 tok/s` symmetric 7B vs `torchao` `99.06 tok/s` without `torch.compile` in BF16, 512t TTFT `56.83 ms` vs `415.50 ms`), `15/15 max-autotune-best` (`1.9979×`), and honest K1 KILL (`0.9034×` vs repacked `vLLM 0.34.0` Marlin, `1/7` shapes won at `1.081×`).
- **Roadmap Targets:** H100 (`sm_90a`) and B200 (`sm_100a`) bring-up via `scripts/k1_k3_cloud_suite.sh`, FP4/NVFP4 kernels, and non-NVIDIA backends (AMD ROCm) (`[HIPÓTESIS]`).
