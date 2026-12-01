"""EXAFORGE Emitted Drop-In Optimized Module for level1_14_Matmul_for_upper_triangular_matrices.py.

Backend: llm | Winner: kb_blind_l1_014_g003_i2 | 0.607x vs torch.compile | 0.604x vs Eager | 3.6% Roofline
"""

"""
Silicon-Physics Hypothesis: Fused Matmul + Triu kernel. 
By fusing the upper-triangular masking logic into the GEMM epilogue, we eliminate 
one full pass over the output tensor (64MB for 4096x4096xFP32), reducing DRAM 
traffic from 256MB (GEMM Read + GEMM Write + Triu Read + Triu Write) to 192MB 
(GEMM Read + Masked Write). Using Triton with input_precision='ieee' ensures 
FP32 accuracy matches the reference oracle.
"""

import torch
import triton
import triton.language as tl

@triton.jit
def triu_matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """
    Fused Matmul + Triu kernel.
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    
    # Grouped ordering to improve L2 cache hit rate
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Pointers to A and B
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    # Accumulator
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        # input_precision="ieee" is required for FP32 accuracy matching reference
        accumulator = tl.dot(a, b, accumulator, input_precision="ieee")
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    # Epilogue: Apply triu mask (row <= col)
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    
    # Mask for triu: row index <= col index
    triu_mask = offs_cm[:, None] <= offs_cn[None, :]
    
    # Mask for boundary checks
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    
    # Final value is 0 if outside triu, else the matmul result
    output = tl.where(triu_mask, accumulator, 0.0)
    
    c_ptrs = c_ptr + (offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn)
    tl.store(c_ptrs, output, mask=c_mask)

def run_kernel(A, B):
    """
    Executes the fused triu(matmul(A, B)) kernel.
    """
    # Ensure inputs are contiguous
    if not A.is_contiguous():
        A = A.contiguous()
    if not B.is_contiguous():
        B = B.contiguous()
        
    M, K = A.shape
    K_ref, N = B.shape
    assert K == K_ref, "Incompatible dimensions"
    
    C = torch.empty((M, N), device=A.device, dtype=A.dtype)
    
    # Tuning parameters for RTX 5060 class hardware
    # BLOCK_SIZE_K=32 is safer for register pressure and shared memory
    grid = lambda META: (
        triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),
    )
    
    triu_matmul_kernel[grid](
        A, B, C,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        C.stride(0), C.stride(1),
        BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=32,
        GROUP_SIZE_M=8,
        num_stages=3,
        num_warps=8,
    )
    
    return C
