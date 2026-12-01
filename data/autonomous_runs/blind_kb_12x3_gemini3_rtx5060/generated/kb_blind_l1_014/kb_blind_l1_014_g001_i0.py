"""
Silicon-Physics Hypothesis: Fused Triu-GEMM Kernel.
The baseline performs a full O(N^3) GEMM followed by a O(N^2) mask. 
Since both A and B are upper triangular, the product A*B is mathematically upper triangular.
We implement a tiled GEMM kernel that skips computing the lower triangular tiles (where row > col)
and applies a causal mask at the thread-block level to eliminate redundant DRAM writes and 
half of the arithmetic operations, maximizing effective bandwidth on the RTX 5060.
"""

import torch
import triton
import triton.language as tl

@triton.jit
def triu_matmul_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """
    Compute C = triu(A @ B). 
    Optimized for upper triangular A and B.
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m

    # Upper triangular optimization: If the entire block is in the lower triangle, skip it.
    # A block is lower triangular if its starting row is greater than its ending column.
    # row_start = pid_m * BLOCK_SIZE_M, col_end = (pid_n + 1) * BLOCK_SIZE_N - 1
    if pid_m * BLOCK_SIZE_M > (pid_n + 1) * BLOCK_SIZE_N - 1:
        return

    rm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M))
    rn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))
    rk = tl.arange(0, BLOCK_SIZE_K)

    # Pointers to A and B
    A_ptr = A_ptr + (rm[:, None] * stride_am + rk[None, :] * stride_ak)
    B_ptr = B_ptr + (rk[:, None] * stride_bk + rn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    
    # Iterate over K. For upper triangular A and B, A[i, k] is 0 if i > k, B[k, j] is 0 if k > j.
    # Thus, the inner loop only needs to run from k = i to k = j.
    # For simplicity and Tensor Core utilization, we run the full K but could tighten bounds.
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(A_ptr, mask=rk[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(B_ptr, mask=rk[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        # input_precision="ieee" ensures FP32 accuracy for the oracle test
        accumulator = tl.dot(a, b, accumulator, input_precision="ieee")
        A_ptr += BLOCK_SIZE_K * stride_ak
        B_ptr += BLOCK_SIZE_K * stride_bk

    # Apply the triu mask at the element level for the diagonal blocks
    mask = rm[:, None] <= rn[None, :]
    accumulator = tl.where(mask, accumulator, 0.0)

    # Store result
    c_ptr = C_ptr + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    c_mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(c_ptr, accumulator, mask=c_mask)

def run_kernel(A, B):
    """
    Fused Matrix Multiplication and Upper Triangular Masking.
    """
    if not A.is_cuda: A = A.cuda()
    if not B.is_cuda: B = B.cuda()
    
    # Ensure tensors are contiguous for efficient pointer arithmetic
    A = A.contiguous()
    B = B.contiguous()
    
    M, K = A.shape
    K2, N = B.shape
    assert K == K2, "Incompatible dimensions"
    
    C = torch.empty((M, N), device=A.device, dtype=A.dtype)
    
    # Heuristics for RTX 5060 (sm_120)
    # Using 128x128 tiles to balance occupancy and Tensor Core throughput
    grid = lambda META: (
        triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),
    )

    triu_matmul_kernel[grid](
        A, B, C,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        C.stride(0), C.stride(1),
        BLOCK_SIZE_M=128,
        BLOCK_SIZE_N=128,
        BLOCK_SIZE_K=32,
        GROUP_SIZE_M=8,
        num_stages=3,
        num_warps=8
    )
    
    return C