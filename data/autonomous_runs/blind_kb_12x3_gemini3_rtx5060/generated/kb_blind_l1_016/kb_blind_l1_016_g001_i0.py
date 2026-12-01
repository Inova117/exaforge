"""
Silicon-Physics Hypothesis: 
The baseline performs a large GEMM (A.T @ B) where A is (8192, 2048) and B is (8192, 4096). 
The operation is memory-bound in the baseline (6.8% Roofline) due to the implicit transpose and lack of 
optimized tiling for the RTX 5060's L2 cache. We implement a high-performance Triton GEMM kernel 
using a 2D tiling strategy (128x128x32) with `input_precision="ieee"` to pass the strict FP32 oracle 
requirements and maximize DRAM throughput by ensuring coalesced loads and stores.
"""

import torch
import triton
import triton.language as tl

@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """
    Kernel for computing C = A.T @ B.
    A has shape (K, M), so A.T has shape (M, K).
    B has shape (K, N).
    C has shape (M, N).
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    
    # A is (K, M), we want A.T (M, K). 
    # A.T[m, k] == A[k, m]
    # Pointer to A[k, m] = a_ptr + k * stride_ak + m * stride_am
    a_ptrs = a_ptr + (offs_k[:, None] * stride_ak + offs_am[None, :] * stride_am)
    # B is (K, N). B[k, n]
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # Load tiles. Masking for K dimension.
        a = tl.load(a_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        
        # We need (BLOCK_SIZE_M, BLOCK_SIZE_K) @ (BLOCK_SIZE_K, BLOCK_SIZE_N)
        # Currently a is (BLOCK_SIZE_K, BLOCK_SIZE_M), so transpose it.
        accumulator += tl.dot(tl.trans(a), b, input_precision="ieee")
        
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)

def run_kernel(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Performs C = A.T @ B using a custom Triton kernel.
    A: (K, M), B: (K, N) -> C: (M, N)
    """
    # Ensure tensors are contiguous for predictable striding
    # Note: A is (K, M), we want A.T (M, K)
    K, M = A.shape
    K_b, N = B.shape
    assert K == K_b, "Incompatible dimensions for matmul"
    
    # Pre-allocate output
    C = torch.empty((M, N), device=A.device, dtype=A.dtype)
    
    # Kernel launch parameters
    # Tuning for RTX 5060 (sm_120) - using standard high-perf tiles
    BLOCK_SIZE_M = 128
    BLOCK_SIZE_N = 128
    BLOCK_SIZE_K = 32
    GROUP_SIZE_M = 8
    
    grid = lambda META: (
        triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),
    )
    
    matmul_kernel[grid](
        A, B, C,
        M, N, K,
        A.stride(1), A.stride(0), # stride_am, stride_ak (A is KxM)
        B.stride(0), B.stride(1), # stride_bk, stride_bn (B is KxN)
        C.stride(0), C.stride(1), # stride_cm, stride_cn (C is MxN)
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        GROUP_SIZE_M=GROUP_SIZE_M,
        num_stages=3,
        num_warps=8
    )
    
    return C