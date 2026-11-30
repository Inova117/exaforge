"""Gen 7 (Island 1 — Single-Kernel Fused Triton Tensor Core): L2-Swizzled EVEN_K 64x128x64 GEMM + Sigmoid + Partial RowSum (KB L2 #56).

Silicon-physics innovation:
  - Eliminates materializing and re-reading the entire `(M, N)` FP16 GEMM output matrix!
  - Uses `BLOCK_M=64, BLOCK_N=128, BLOCK_K=64, GROUP_M=8, EVEN_K` Tensor Core tiling (matching
    our 1.10x-1.36x compile winners on KB L2 #22 and #37), computes `sigmoid(acc + bias)` directly
    in registers, reduces across `BLOCK_N=128` to a single partial FP32 scalar per row-tile
    (128x smaller DRAM write!), and finishes with a 0.003ms row-sum epilogue.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_gemm_sigmoid_partial_v7(
    X_ptr, W_ptr, B_ptr, PART_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_pm, stride_pn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        if EVEN_K:
            a = tl.load(X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                        mask=mask_m[:, None], other=0.0)
            b = tl.load(W_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                        mask=mask_n[None, :], other=0.0)
        else:
            mask_k = offs_k < K
            a = tl.load(X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                        mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            b = tl.load(W_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                        mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)

    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    h = acc + bias[None, :]
    s = tl.where(mask_n[None, :], tl.sigmoid(h), 0.0)
    row_part = tl.sum(s, axis=1)
    tl.store(PART_ptr + offs_m * stride_pm + pid_n * stride_pn, row_part, mask=mask_m)


@triton.jit
def _reduce_row_part_v7(PART_ptr, OUT_ptr, M, NTILES, stride_pm, BLOCK_T: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_T)
    mask = offs < NTILES
    vals = tl.load(PART_ptr + row * stride_pm + offs, mask=mask, other=0.0)
    tl.store(OUT_ptr + row, tl.sum(vals, axis=0).to(tl.float16))


def run_kernel(x, weight, bias):
    M, K = x.shape
    N = weight.shape[0]
    BLOCK_M = 64
    BLOCK_N = 128
    BLOCK_K = 64
    ntiles = triton.cdiv(N, BLOCK_N)
    part = torch.empty((M, ntiles), dtype=torch.float32, device=x.device)
    out = torch.empty((M, 1), dtype=torch.float16, device=x.device)
    grid = (triton.cdiv(M, BLOCK_M) * ntiles,)
    _fused_gemm_sigmoid_partial_v7[grid](
        x, weight, bias, part,
        M, N, K,
        x.stride(0), x.stride(1),
        weight.stride(0), weight.stride(1),
        part.stride(0), part.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        GROUP_M=8, EVEN_K=(K % BLOCK_K == 0),
        num_warps=4, num_stages=3,
    )
    BLOCK_T = max(32, triton.next_power_of_2(ntiles))
    _reduce_row_part_v7[(M,)](part, out, M, ntiles, part.stride(0), BLOCK_T=BLOCK_T, num_warps=2)
    return out
