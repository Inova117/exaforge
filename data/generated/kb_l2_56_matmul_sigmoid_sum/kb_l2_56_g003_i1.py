"""Gen 3 (Island 1 — Single-Kernel Fused Triton Tensor Core): GEMM + Sigmoid + Atomic RowSum.

Eliminates the entire (M, N) intermediate matrix from DRAM: each Tensor Core CTA
computes a (BLOCK_M=64, BLOCK_N=128) tile via `tl.dot`, applies `tl.sigmoid(acc + bias)`
in registers, reduces along axis=1, and atomically accumulates into FP32 `out_f32[M]`.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_gemm_sigmoid_sum_kernel(
    X_ptr, W_ptr, B_ptr, OUT_f32_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        a = tl.load(X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(W_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                    mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)

    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    s = tl.where(mask_n[None, :], tl.sigmoid(acc + bias[None, :]), 0.0)
    row_sum = tl.sum(s, axis=1)
    tl.atomic_add(OUT_f32_ptr + offs_m, row_sum, mask=mask_m)


def run_kernel(x, weight, bias):
    M, K = x.shape
    N = weight.shape[0]
    out_f32 = torch.zeros((M, 1), dtype=torch.float32, device=x.device)
    BLOCK_M, BLOCK_N, BLOCK_K = 64, 128, 64
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _fused_gemm_sigmoid_sum_kernel[grid](
        x, weight, bias, out_f32,
        M, N, K,
        x.stride(0), x.stride(1),
        weight.stride(0), weight.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        num_warps=4, num_stages=3,
    )
    return out_f32.to(torch.float16)
