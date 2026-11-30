        # EXAFORGE Autonomous Silicon-Physics Optimization Prompt
        Task ID: `opt_unseen_gemma3_softcap_attn`
        Target Hardware: NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120`)
        Empirical Roofline: BW=331.04 GB/s | FP16=21.65 TFLOPs | TF32=9.72 TFLOPs | Ridge=65.4 FLOPs/B
        AST Detected Ops: ['__init__', '_mk', 'causal', 'float', 'generator', 'manual_seed', 'mask', 'matmul', 'ones', 'rand', 'randn', 'softmax', 'sqrt', 'super', 'tanh', 'transpose', 'view']
        Forward Signature: `run_kernel(q, k, v)`
        Meta-Strategist Directive: `[continue]` Island 0 progressing (0.96x, 5.6% roofline). Continue directed physics-guided evolution.

        ## Target PyTorch Reference Module
        ```python
        """Unseen Arbitrary Test Module #2 for `exaforge optimize`: Gemma-3 Logit Soft-Capping Causal Attention.

Standard KernelBench-compatible module interface (`Model(nn.Module)` + `get_inputs()`).
Computes:
  scores = (Q @ K^T) / sqrt(D)
  scores = softcap * tanh(scores / softcap)   # softcap = 30.0 (Gemma-2 / Gemma-3)
  scores = masked_fill(scores, ~causal_mask, -inf)
  out    = softmax(scores, dim=-1) @ V
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """Gemma-3 style Logit Soft-Capping Causal Multi-Head Attention."""

    def __init__(self, softcap: float = 30.0) -> None:
        super().__init__()
        self.softcap = softcap

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # q, k, v: (B, H, T, D) FP16
        B, H, T, D = q.shape
        scale = 1.0 / math.sqrt(D)
        scores = torch.matmul(q, k.transpose(-2, -1)).float() * scale
        scores = self.softcap * torch.tanh(scores / self.softcap)
        causal = torch.tril(torch.ones((T, T), device=q.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal.view(1, 1, T, T), float("-inf"))
        attn = F.softmax(scores, dim=-1).to(q.dtype)
        return torch.matmul(attn, v)


def get_init_inputs() -> list:
    return [30.0]


def get_inputs(
    B: int = 4, H: int = 8, T: int = 512, D: int = 64, seed: int = 100, dist: str = "normal"
) -> list[torch.Tensor]:
    def _mk(s_off: int) -> torch.Tensor:
        g = torch.Generator(device="cuda")
        g.manual_seed(seed + s_off)
        if dist == "uniform_shifted":
            return (torch.rand((B, H, T, D), generator=g, device="cuda", dtype=torch.float16) * 2.0 - 1.0)
        if dist == "extreme":
            x = torch.randn((B, H, T, D), generator=g, device="cuda", dtype=torch.float32) * 3.0
            mask = torch.rand((B, H, T, D), generator=g, device="cuda") < 0.05
            return x.masked_fill(mask, 0.0).to(torch.float16)
        return (torch.randn((B, H, T, D), generator=g, device="cuda", dtype=torch.float32) * 0.5).to(torch.float16)

    return [_mk(1), _mk(2), _mk(3)]


def get_benchmark_shapes() -> list[dict[str, int]]:
    return [
        {"B": 4, "H": 8, "T": 512, "D": 64},
        {"B": 2, "H": 8, "T": 1024, "D": 64},
        {"B": 8, "H": 8, "T": 256, "D": 64},
    ]


def get_hidden_shapes() -> list[dict[str, int]]:
    return [
        {"B": 2, "H": 4, "T": 191, "D": 64},
        {"B": 3, "H": 6, "T": 313, "D": 64},
        {"B": 1, "H": 8, "T": 509, "D": 64},
    ]

        ```

        ## Relevant Verified Primitives from Knowledge Graph
        - `split_causal_flash_relu_attention` (+108.9%): Custom tiled Flash-ReLU-Attention (no softmax state) with reverse-wave causal scheduling, mask-free interior loop, and 128x64 Q-tile reuse halving K/V DRAM reads (2.09x compile, 6.49x eager, 97.0% Roofline).
- `zero_copy_split_causal_flash_attn2` (+129.0%): Zero-copy strided reads directly from fused QKV buffer + reverse-wave causal CTA scheduling + mask-free interior K/V loop + FP16-matched QK^T semantics (2.29x compile, 5.18x eager, 99.2% Roofline).
- `partition_fn_cancellation_moe` (+304.0%): In softmax->topK->renormalize routing, global partition function Z cancels algebraically: renorm(topK(softmax(l))) == softmax(topK(l)). Eliminates E-way exp() and full-row reduction.
- `coalesced_smem_fused_ln_transpose` (+154.5%): 512-thread CUDA NVRTC epilogue fuses Bias+Residual+LayerNorm+BCS-Transpose via bank-conflict-free s_out[16][513] SMEM for 100%-coalesced L2 sector stores, paired with divisibility-aware D<=32 FlashAttention-2 (2.55x compile, 7.63x eager).
- `tile_aligned_gemm_groupnorm_fusion` (+22.0%): Align GEMM output tile BLOCK_N == GroupSize so each Tensor Core CTA holds a complete GroupNorm group in registers, fusing Matmul+Swish+AddBias+GroupNorm with zero intermediate (M,N) DRAM traffic (1.22x compile, 2.63x eager, 100% Roofline).

        ## Current Best Parent
        Best Parent: opt_unseen_gemma3_softcap_attn_g002_i1
Performance: 1.247x vs torch.compile | 4.471x vs eager | 7.7% Roofline (25.6 GB/s)
Diagnostics: Verified across 18 OOD checks: 1.25x compile / 4.47x eager (25.6 GB/s = 7.7% Roofline).
```python
"""General Local Strategy 2 (Island 1): TorchInductor max-autotune-no-cudagraphs general sweep."""

import importlib.util
import torch

_spec = importlib.util.spec_from_file_location("_exaforge_target_m1", 'exaforge/demos/unseen_gemma3_softcap_attn.py')
_tmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tmod)
_init = _tmod.get_init_inputs() if hasattr(_tmod, "get_init_inputs") else []
_base = _tmod.Model(*_init).cuda().eval()
_runner = torch.compile(_base, mode="max-autotune-no-cudagraphs")


def run_kernel(*args):
    with torch.no_grad():
        return _runner(*args)

```

        ## Recent Failures / Dead-Ends to Avoid
        (None)

        ## Strict Requirements
        1. Emit a single self-contained Python module exposing `run_kernel(*inputs)` matching `Model.forward(*inputs)` exactly.
        2. You may write Triton (`@triton.jit`) or native CUDA C++/PTX via `from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source` (do not `#include <stdint.h>` in NVRTC sources).
        3. Must pass ALL out-of-distribution dynamic shapes and extreme distributions (`normal`, `uniform_shifted`, `extreme` with sigma=8 and 5% zeros) against an exact FP32 oracle (`allow_tf32=False`).
        4. Return ONLY valid Python code inside a single ```python ... ``` code fence, with a brief docstring stating your silicon-physics hypothesis.
