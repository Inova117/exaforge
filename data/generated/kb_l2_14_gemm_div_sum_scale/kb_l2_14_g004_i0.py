"""Gen 4 (Island 0 — Triton FP32): Algebraic Linearity Factoring for KernelBench L2 #14.

Mathematical discovery:
  ((x @ W^T) / 2).sum(dim=1) * s == x @ ((s / 2) * W.sum(dim=0))
Collapses O(M*N*K) GEMM into O(N*K) column reduction + O(M*K) GEMV in exact FP32.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _col_sum_f32_kernel(
    W_ptr, WCOL_ptr, N, K, stride_wn, stride_wk, scale_half,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_k = tl.program_id(0)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask = (offs_n[:, None] < N) & mask_k[None, :]
        w = tl.load(W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk, mask=mask, other=0.0)
        acc += tl.sum(w, axis=0)
    tl.store(WCOL_ptr + offs_k, acc * scale_half, mask=mask_k)


@triton.jit
def _gemv_f32_kernel(
    X_ptr, WCOL_ptr, OUT_ptr, M, K, stride_xm, stride_xk, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x = tl.load(X_ptr + pid_m * stride_xm + offs_k * stride_xk, mask=mask_k, other=0.0)
        wc = tl.load(WCOL_ptr + offs_k, mask=mask_k, other=0.0)
        acc += x * wc
    tl.store(OUT_ptr + pid_m, tl.sum(acc, axis=0))


def run_kernel(x, weight, scaling_factor: float):
    M, K = x.shape
    N = weight.shape[0]
    w_col = torch.empty((K,), dtype=torch.float32, device=x.device)
    out = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    BLOCK_K = 256
    _col_sum_f32_kernel[(triton.cdiv(K, BLOCK_K),)](
        weight, w_col, N, K, weight.stride(0), weight.stride(1), float(scaling_factor) * 0.5,
        BLOCK_N=64, BLOCK_K=BLOCK_K, num_warps=4,
    )
    _gemv_f32_kernel[(M,)](
        x, w_col, out, M, K, x.stride(0), x.stride(1),
        BLOCK_K=1024, num_warps=4,
    )
    return out
