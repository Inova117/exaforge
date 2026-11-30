"""Seed v0: Fused INT4 Group-Scaled Dequantization + GEMV (LLM Decode) in Triton."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_int4_gemv_kernel(
    X_ptr,
    QW_ptr,
    SC_ptr,
    ZP_ptr,
    OUT_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_qwn,
    stride_qwk,
    stride_scn,
    stride_scg,
    stride_zpn,
    stride_zpg,
    stride_om,
    stride_on,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,  # must divide GROUP_SIZE and be even
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    HALF_BK: tl.constexpr = BLOCK_K // 2
    offs_khalf = tl.arange(0, HALF_BK)

    for k_start in range(0, K, BLOCK_K):
        g_idx = k_start // GROUP_SIZE
        sc = tl.load(SC_ptr + offs_n * stride_scn + g_idx * stride_scg, mask=mask_n, other=0.0).to(tl.float32)
        zp = tl.load(ZP_ptr + offs_n * stride_zpn + g_idx * stride_zpg, mask=mask_n, other=0.0).to(tl.float32)

        k_half_idx = (k_start // 2) + offs_khalf
        qw_ptrs = QW_ptr + offs_n[:, None] * stride_qwn + k_half_idx[None, :] * stride_qwk
        packed = tl.load(qw_ptrs, mask=mask_n[:, None] & (k_half_idx[None, :] < (K // 2)), other=0)

        low = (packed & 0x0F).to(tl.float32)
        high = ((packed >> 4) & 0x0F).to(tl.float32)

        w_even = (low - zp[:, None]) * sc[:, None]
        w_odd = (high - zp[:, None]) * sc[:, None]

        x_even_idx = k_start + 2 * offs_khalf
        x_odd_idx = x_even_idx + 1
        x_even = tl.load(X_ptr + pid_m * stride_xm + x_even_idx * stride_xk, mask=x_even_idx < K, other=0.0).to(tl.float32)
        x_odd = tl.load(X_ptr + pid_m * stride_xm + x_odd_idx * stride_xk, mask=x_odd_idx < K, other=0.0).to(tl.float32)

        acc += tl.sum(w_even * x_even[None, :] + w_odd * x_odd[None, :], axis=1)

    tl.store(OUT_ptr + pid_m * stride_om + offs_n * stride_on, acc.to(tl.float16), mask=mask_n)


def run_kernel(x, qweight, scales, zeros, group_size: int):
    M, K = x.shape
    N = qweight.shape[0]
    out = torch.empty((M, N), dtype=torch.float16, device=x.device)
    BLOCK_N = 16
    BLOCK_K = min(128, group_size)
    grid = (triton.cdiv(N, BLOCK_N), M)
    _fused_int4_gemv_kernel[grid](
        x,
        qweight,
        scales,
        zeros,
        out,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        qweight.stride(0),
        qweight.stride(1),
        scales.stride(0),
        scales.stride(1),
        zeros.stride(0),
        zeros.stride(1),
        out.stride(0),
        out.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=4,
    )
    return out
