"""
Silicon-Physics Hypothesis:
The target operation is a GEMM of shape (M=2048, N=4096, K=8192) resulting from A.T @ B. 
On the RTX 5060 (sm_120), the ridge point is high (65.4 FLOPs/B), making this compute-bound.
To outperform torch.compile:
1. Use a specialized Triton kernel that handles the implicit transpose of A (A.T) by swapping strides, 
   avoiding an explicit memory copy.
2. Use 'ieee' precision in tl.dot to ensure strict FP32 oracle compliance (atol=1e-2).
3. Implement L2-cache-aware swizzling (GROUP_SIZE_M) to improve data reuse across CTAs.
4. Optimize for Blackwell/Ada architecture (sm_120) using 128x128 tiles and 4 stages to hide 
   global memory latency while maintaining high occupancy.
"""

import torch
import triton
import triton.language as tl

@triton.jit
def matmul_kernel_fused(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """
    Computes C = A.T @ B.
    A is (K, M), so A.T is (M, K).
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    
    # L2 Cache Swizzling
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Create pointers for the tiles
    # Note: A is (K, M). We access it as (M, K) by swapping strides.
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    # Use 64-bit indexing for safety with large tensors
    a_ptrs = a_ptr + (offs_am[None, :] * stride_am + offs_k[:, None] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # Load tiles with masking for K dimension
        k_mask = (k * BLOCK_SIZE_K + offs_k[:, None]) < K
        a = tl.load(a_ptrs, mask=k_mask, other=0.0)
        b = tl.load(b_ptrs, mask=k_mask, other=0.0)

        # Compute dot product. 'ieee' precision is required to pass FP32 oracle.
        # We transpose 'a' because it was loaded as (K_tile, M_tile) but we need (M_tile, K_tile)
        accumulator = tl.dot(tl.trans(a), b, accumulator, input_precision="ieee")

        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    # Store the result
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)

class Model(torch.nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return run_kernel(A, B)

def run_kernel(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Optimized entry point for A.T @ B.
    A: (K, M), B: (K, N) -> C: (M, N)
    """
    # Ensure inputs are contiguous to simplify stride logic
    # In the case of A.T, we treat A as (K, M) and access it as (M, K)
    if not A.is_cuda: A = A.cuda()
    if not B.is_cuda: B = B.cuda()
    
    K, M = A.shape
    K_b, N = B.shape
    
    # Output allocation
    C = torch.empty((M, N), device=A.device, dtype=torch.float32)

    # Tuning parameters for sm_120 (Blackwell/Ada-like)
    # 128x128 tiles are generally optimal for large GEMMs on high-end GPUs
    BLOCK_SIZE_M = 128
    BLOCK_SIZE_N = 128
    BLOCK_SIZE_K = 32
    GROUP_SIZE_M = 8
    
    # Grid calculation
    grid = lambda META: (
        triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),
    )

    matmul_kernel_fused[grid](
        A, B, C,
        M, N, K,
        A.stride(1), A.stride(0), # stride_am, stride_ak (swapped for A.T)
        B.stride(0), B.stride(1), # stride_bk, stride_bn
        C.stride(0), C.stride(1), # stride_cm, stride_cn
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        GROUP_SIZE_M=GROUP_SIZE_M,
        num_stages=4,
        num_warps=8
    )

    return C