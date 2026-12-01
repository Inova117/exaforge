"""EXAFORGE Emitted Drop-In Optimized Module for level3_1_MLP.py.

Backend: llm | Winner: kb_blind_l3_001_g002_i1 | 1.258x vs torch.compile | 1.234x vs Eager | 55.9% Roofline
"""

"""
Silicon-Physics Hypothesis: 
The model consists of three large GEMMs (16k x 16k) with ReLU activations. On Blackwell (sm_120), 
the bottleneck is DRAM traffic for weights (2.5GB) and intermediate activations. 
To optimize:
1. Use cuBLAS (via F.linear) for the heavy GEMM compute to hit Tensor Core peaks.
2. Fuse the Bias + ReLU activation of the hidden layers into a single Triton kernel to eliminate 
   intermediate DRAM round-trips.
3. Pre-transpose weights in `build_optimized` to ensure `torch.matmul(x, w_t)` or `F.linear` 
   avoids runtime transposes and utilizes the most efficient memory access patterns.
4. Use vectorized loads/stores in Triton to maximize DRAM throughput for the activation fusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def fused_bias_relu_kernel(
    x_ptr, b_ptr, out_ptr,
    M, N,
    stride_xm, stride_xn,
    stride_om, stride_on,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr
):
    # Grid is (M/BLOCK_M, N/BLOCK_N)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    rn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    # Masking for dynamic shapes
    mask = (rm[:, None] < M) & (rn[None, :] < N)

    # Load bias (vectorized load across N)
    # Bias is shape (N,), so we load it once per row block or broadcast
    bias = tl.load(b_ptr + rn, mask=rn < N, other=0.0)

    # Load input
    # Using 64-bit offsets to prevent overflow on very large tensors
    x_offsets = rm[:, None].to(tl.int64) * stride_xm + rn[None, :].to(tl.int64) * stride_xn
    x = tl.load(x_ptr + x_offsets, mask=mask, other=0.0)

    # Compute Bias + ReLU
    x = x + bias[None, :]
    x = tl.where(x > 0, x, 0.0)

    # Store output
    out_offsets = rm[:, None].to(tl.int64) * stride_om + rn[None, :].to(tl.int64) * stride_on
    tl.store(out_ptr + out_offsets, x, mask=mask)

def apply_fused_bias_relu(x, bias):
    # Ensure input is contiguous for Triton kernel
    if not x.is_contiguous():
        x = x.contiguous()
    
    M, N = x.shape
    out = torch.empty_like(x)

    # Heuristic for block sizes: 
    # Larger N blocks to maximize vectorized memory access on the width (16384)
    BLOCK_SIZE_M = 16
    BLOCK_SIZE_N = 1024

    grid = (triton.cdiv(M, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))

    fused_bias_relu_kernel[grid](
        x, bias, out,
        M, N,
        x.stride(0), x.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_SIZE_M=BLOCK_SIZE_M, BLOCK_SIZE_N=BLOCK_SIZE_N,
        num_warps=8
    )
    return out

class OptimizedModel(nn.Module):
    def __init__(self, ref_model: nn.Module):
        super().__init__()
        # Extract and pre-process weights
        # We store weights in the format expected by F.linear (N, K)
        # but ensure they are contiguous to avoid overhead.
        
        # Layer 0: Linear(16384, 16384)
        self.w0 = nn.Parameter(ref_model.network[0].weight.detach().clone().contiguous())
        self.b0 = nn.Parameter(ref_model.network[0].bias.detach().clone().contiguous())

        # Layer 1: Linear(16384, 16384)
        self.w1 = nn.Parameter(ref_model.network[2].weight.detach().clone().contiguous())
        self.b1 = nn.Parameter(ref_model.network[2].bias.detach().clone().contiguous())

        # Layer 2: Linear(16384, 8192)
        self.w2 = nn.Parameter(ref_model.network[4].weight.detach().clone().contiguous())
        self.b2 = nn.Parameter(ref_model.network[4].bias.detach().clone().contiguous())

    def forward(self, x):
        # Layer 0: GEMM (cuBLAS) -> Fused Bias/ReLU (Triton)
        # We use torch.matmul(x, w.t()) which is equivalent to F.linear(x, w) 
        # but sometimes cleaner for intermediate fusion steps.
        # Note: F.linear(x, w, None) is used to avoid the internal bias add 
        # so we can fuse it ourselves.
        x = F.linear(x, self.w0, None)
        x = apply_fused_bias_relu(x, self.b0)

        # Layer 1: GEMM -> Fused Bias/ReLU
        x = F.linear(x, self.w1, None)
        x = apply_fused_bias_relu(x, self.b1)

        # Layer 2: Final Linear (GEMM + Bias)
        # No ReLU here, so standard F.linear is optimal.
        x = F.linear(x, self.w2, self.b2)

        return x

def build_optimized(ref_model: nn.Module):
    """
    Constructs the optimized version of the model by extracting parameters
    and using fused Triton kernels for the activation stages.
    """
    return OptimizedModel(ref_model)
