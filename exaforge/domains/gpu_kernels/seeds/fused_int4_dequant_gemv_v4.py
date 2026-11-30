"""Gen 4 Evolution: Zero-Spill 2D Multi-M Weight-Reuse INT4 Dequant + GEMV (Blackwell).

Physics-guided fix over Gen 3 (which spilled registers via 3D tensor (BLOCK_M, BLOCK_N, HALF_BK)):
  - Never materialize a 3D register tensor. Keep ONLY the 2D (BLOCK_N, HALF_BK) unpacked
    weight tile live in registers (identical footprint to v0's 177.5 GB/s elite).
  - Unroll a tiny static loop over M (1..4) reusing `low`/`high` nibbles in registers
    so `qweight` is streamed from DRAM EXACTLY ONCE for all M decode tokens!
  - Uses algebraic hoisting `sc * (dot(q, x_m) - zp * sum(x_m))` per token.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_int4_gemv_v4_kernel(
    X_ptr,
    QW_ptr,
    SC_ptr,
    ZP_ptr,
    OUT_ptr,
    M: tl.constexpr,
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
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    HALF_BK: tl.constexpr = BLOCK_K // 2
    offs_khalf = tl.arange(0, HALF_BK)

    # Keep separate 1D accumulators per M (up to 4 in decode) -> ZERO 3D register explosion
    acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k_start in range(0, K, BLOCK_K):
        g_idx = k_start // GROUP_SIZE
        sc = tl.load(SC_ptr + offs_n * stride_scn + g_idx * stride_scg, mask=mask_n, other=0.0).to(tl.float32)
        zp = tl.load(ZP_ptr + offs_n * stride_zpn + g_idx * stride_zpg, mask=mask_n, other=0.0).to(tl.float32)

        k_half_idx = (k_start // 2) + offs_khalf
        qw_ptrs = QW_ptr + offs_n[:, None] * stride_qwn + k_half_idx[None, :] * stride_qwk
        packed = tl.load(qw_ptrs, mask=mask_n[:, None] & (k_half_idx[None, :] < (K // 2)), other=0)

        low = (packed & 0x0F).to(tl.float32)
        high = ((packed >> 4) & 0x0F).to(tl.float32)

        x_even_idx = k_start + 2 * offs_khalf
        x_odd_idx = x_even_idx + 1
        x_mask_e = x_even_idx < K
        x_mask_o = x_odd_idx < K

        # Token 0 (always present)
        xe0 = tl.load(X_ptr + 0 * stride_xm + x_even_idx * stride_xk, mask=x_mask_e, other=0.0).to(tl.float32)
        xo0 = tl.load(X_ptr + 0 * stride_xm + x_odd_idx * stride_xk, mask=x_mask_o, other=0.0).to(tl.float32)
        sx0 = tl.sum(xe0 + xo0, axis=0)
        acc0 += sc * (tl.sum(low * xe0[None, :] + high * xo0[None, :], axis=1) - zp * sx0)

        if M > 1:
            xe1 = tl.load(X_ptr + 1 * stride_xm + x_even_idx * stride_xk, mask=x_mask_e, other=0.0).to(tl.float32)
            xo1 = tl.load(X_ptr + 1 * stride_xm + x_odd_idx * stride_xk, mask=x_mask_o, other=0.0).to(tl.float32)
            sx1 = tl.sum(xe1 + xo1, axis=0)
            acc1 += sc * (tl.sum(low * xe1[None, :] + high * xo1[None, :], axis=1) - zp * sx1)

        if M > 2:
            xe2 = tl.load(X_ptr + 2 * stride_xm + x_even_idx * stride_xk, mask=x_mask_e, other=0.0).to(tl.float32)
            xo2 = tl.load(X_ptr + 2 * stride_xm + x_odd_idx * stride_xk, mask=x_mask_o, other=0.0).to(tl.float32)
            sx2 = tl.sum(xe2 + xo2, axis=0)
            acc2 += sc * (tl.sum(low * xe2[None, :] + high * xo2[None, :], axis=1) - zp * sx2)

        if M > 3:
            xe3 = tl.load(X_ptr + 3 * stride_xm + x_even_idx * stride_xk, mask=x_mask_e, other=0.0).to(tl.float32)
            xo3 = tl.load(X_ptr + 3 * stride_xm + x_odd_idx * stride_xk, mask=x_mask_o, other=0.0).to(tl.float32)
            sx3 = tl.sum(xe3 + xo3, axis=0)
            acc3 += sc * (tl.sum(low * xe3[None, :] + high * xo3[None, :], axis=1) - zp * sx3)

    tl.store(OUT_ptr + 0 * stride_om + offs_n * stride_on, acc0.to(tl.float16), mask=mask_n)
    if M > 1:
        tl.store(OUT_ptr + 1 * stride_om + offs_n * stride_on, acc1.to(tl.float16), mask=mask_n)
    if M > 2:
        tl.store(OUT_ptr + 2 * stride_om + offs_n * stride_on, acc2.to(tl.float16), mask=mask_n)
    if M > 3:
        tl.store(OUT_ptr + 3 * stride_om + offs_n * stride_on, acc3.to(tl.float16), mask=mask_n)


def run_kernel(x, qweight, scales, zeros, group_size: int):
    M, K = x.shape
    N = qweight.shape[0]
    out = torch.empty((M, N), dtype=torch.float16, device=x.device)
    BLOCK_N = 16
    BLOCK_K = min(128, group_size)

    # Process in chunks of up to 4 decode tokens to handle arbitrary dynamic M cleanly
    for m_start in range(0, M, 4):
        m_chunk = min(4, M - m_start)
        x_slice = x[m_start : m_start + m_chunk]
        out_slice = out[m_start : m_start + m_chunk]
        grid = (triton.cdiv(N, BLOCK_N),)
        _fused_int4_gemv_v4_kernel[grid](
            x_slice,
            qweight,
            scales,
            zeros,
            out_slice,
            m_chunk,
            N,
            K,
            x_slice.stride(0),
            x_slice.stride(1),
            qweight.stride(0),
            qweight.stride(1),
            scales.stride(0),
            scales.stride(1),
            zeros.stride(0),
            zeros.stride(1),
            out_slice.stride(0),
            out_slice.stride(1),
            GROUP_SIZE=group_size,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=4,
            num_stages=3,
        )
    return out
