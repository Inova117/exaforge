"""
Silicon-Physics Hypothesis: 
The baseline model consists of three large GEMMs (16k x 16k) with ReLU activations. 
On Blackwell (sm_120), the bottleneck is DRAM traffic for weights (2.5GB) and intermediate activations.
Optimization Strategy: 
1. Use cuBLAS (via F.linear) for the heavy GEMM compute to hit Tensor Core peaks.
2. Fuse the Bias + ReLU activation of the hidden layers into a single Triton kernel to eliminate 
   intermediate DRAM round-trips for the 128x16384 activation tensors.
3. Ensure weights are contiguous and use FP32 precision for the oracle check while allowing 
   internal cuBLAS TF32 for performance where applicable (though the oracle requires 1e-2 tolerance).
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
    bias = tl.load(b_ptr + rn, mask=rn < N, other=0.0)
    
    # Load input
    x_offsets = rm[:, None] * stride_xm + rn[None, :] * stride_xn
    x = tl.load(x_ptr + x_offsets, mask=mask, other=0.0)
    
    # Compute Bias + ReLU
    x = x + bias[None, :]
    x = tl.maximum(0.0, x)
    
    # Store output
    out_offsets = rm[:, None] * stride_om + rn[None, :] * stride_on
    tl.store(out_ptr + out_offsets, x, mask=mask)

def apply_fused_bias_relu(x, bias):
    M, N = x.shape
    out = torch.empty_like(x)
    
    # Heuristic for block sizes
    BLOCK_SIZE_M = 32
    BLOCK_SIZE_N = 128
    
    grid = (triton.cdiv(M, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))
    
    fused_bias_relu_kernel[grid](
        x, bias, out,
        M, N,
        x.stride(0), x.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_SIZE_M=BLOCK_SIZE_M, BLOCK_SIZE_N=BLOCK_SIZE_N
    )
    return out

class OptimizedModel(nn.Module):
    def __init__(self, ref_model: nn.Module):
        super().__init__()
        # Extract weights and biases from the sequential network
        # network.0 -> Linear(16384, 16384)
        # network.1 -> ReLU
        # network.2 -> Linear(16384, 16384)
        # network.3 -> ReLU
        # network.4 -> Linear(16384, 8192)
        
        self.w0 = ref_model.network[0].weight
        self.b0 = ref_model.network[0].bias
        
        self.w1 = ref_model.network[2].weight
        self.b1 = ref_model.network[2].bias
        
        self.w2 = ref_model.network[4].weight
        self.b2 = ref_model.network[4].bias

    def forward(self, x):
        # Layer 0: GEMM -> Fused Bias/ReLU
        # We use F.linear for the weight multiplication (highly optimized cuBLAS)
        # then fuse the bias addition and ReLU to save memory bandwidth.
        x = torch.matmul(x, self.w0.t())
        x = apply_fused_bias_relu(x, self.b0)
        
        # Layer 1: GEMM -> Fused Bias/ReLU
        x = torch.matmul(x, self.w1.t())
        x = apply_fused_bias_relu(x, self.b1)
        
        # Layer 2: Final Linear (GEMM + Bias)
        # No ReLU here, so we can use standard F.linear which is optimal
        x = F.linear(x, self.w2, self.b2)
        
        return x

def build_optimized(ref_model: nn.Module):
    """
    Constructs the optimized version of the model by extracting parameters
    and using fused Triton kernels for the activation stages.
    """
    ref_model.eval() # Ensure eval mode for any potential folding (none here but good practice)
    return OptimizedModel(ref_model)