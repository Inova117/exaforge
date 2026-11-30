"""Evolutionary Template: Vectorized uint32 (8x INT4) Dequant + GEMV for Blackwell.

Reads 4 packed bytes (8 INT4 weights) per 32-bit coalesced load (`uint32` view),
unpacks all 8 nibbles via bit-shifts in registers, and sweeps Blackwell microarch
parameters (__BLOCK_N__, __NUM_WARPS__, __NUM_STAGES__, __EVICT__).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_int4_vec32_kernel(
    X_ptr,
    QW32_ptr,
    SC_ptr,
    ZP_ptr,
    OUT_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_qwn,
    stride_qwk32,
    stride_scn,
    stride_scg,
    stride_zpn,
    stride_zpg,
    stride_om,
    stride_on,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVICT_W: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    # Each uint32 holds 8 INT4 weights (4 bytes) -> BLOCK_K // 8 uint32 words
    WORDS_K: tl.constexpr = BLOCK_K // 8
    offs_w = tl.arange(0, WORDS_K)

    for k_start in range(0, K, BLOCK_K):
        g_idx = k_start // GROUP_SIZE
        sc = tl.load(SC_ptr + offs_n * stride_scn + g_idx * stride_scg, mask=mask_n, other=0.0).to(tl.float32)
        zp = tl.load(ZP_ptr + offs_n * stride_zpn + g_idx * stride_zpg, mask=mask_n, other=0.0).to(tl.float32)

        w_idx = (k_start // 8) + offs_w
        qw_ptrs = QW32_ptr + offs_n[:, None] * stride_qwn + w_idx[None, :] * stride_qwk32
        p32 = tl.load(qw_ptrs, mask=mask_n[:, None], other=0, eviction_policy=EVICT_W)

        # Load X slice as 8 strided lanes (all cached in L1/shared across all BLOCK_N rows!)
        x_base = X_ptr + pid_m * stride_xm + (k_start + 8 * offs_w) * stride_xk
        x0 = tl.load(x_base + 0 * stride_xk).to(tl.float32)
        x1 = tl.load(x_base + 1 * stride_xk).to(tl.float32)
        x2 = tl.load(x_base + 2 * stride_xk).to(tl.float32)
        x3 = tl.load(x_base + 3 * stride_xk).to(tl.float32)
        x4 = tl.load(x_base + 4 * stride_xk).to(tl.float32)
        x5 = tl.load(x_base + 5 * stride_xk).to(tl.float32)
        x6 = tl.load(x_base + 6 * stride_xk).to(tl.float32)
        x7 = tl.load(x_base + 7 * stride_xk).to(tl.float32)

        # Unpack 8 nibbles from uint32 in registers + algebraic scale/zero hoist
        q0 = ((p32 >> 0) & 0xF).to(tl.float32)
        q1 = ((p32 >> 4) & 0xF).to(tl.float32)
        q2 = ((p32 >> 8) & 0xF).to(tl.float32)
        q3 = ((p32 >> 12) & 0xF).to(tl.float32)
        q4 = ((p32 >> 16) & 0xF).to(tl.float32)
        q5 = ((p32 >> 20) & 0xF).to(tl.float32)
        q6 = ((p32 >> 24) & 0xF).to(tl.float32)
        q7 = ((p32 >> 28) & 0xF).to(tl.float32)

        dot = (
            q0 * x0[None, :]
            + q1 * x1[None, :]
            + q2 * x2[None, :]
            + q3 * x3[None, :]
            + q4 * x4[None, :]
            + q5 * x5[None, :]
            + q6 * x6[None, :]
            + q7 * x7[None, :]
        )
        sum_x = tl.sum(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, axis=0)
        acc += sc * (tl.sum(dot, axis=1) - zp * sum_x)

    tl.store(OUT_ptr + pid_m * stride_om + offs_n * stride_on, acc.to(tl.float16), mask=mask_n)


def run_kernel(x, qweight, scales, zeros, group_size: int):
    M, K = x.shape
    N = qweight.shape[0]
    out = torch.empty((M, N), dtype=torch.float16, device=x.device)
    # Reinterpret contiguous uint8 (N, K//2) as int32 (N, K//8) for 4x wider coalesced loads
    qw32 = qweight.contiguous().view(torch.int32)
    BLOCK_N = __BLOCK_N__
    BLOCK_K = min(128, group_size)
    grid = (triton.cdiv(N, BLOCK_N), M)
    _fused_int4_vec32_kernel[grid](
        x,
        qw32,
        scales,
        zeros,
        out,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        qw32.stride(0),
        qw32.stride(1),
        scales.stride(0),
        scales.stride(1),
        zeros.stride(0),
        zeros.stride(1),
        out.stride(0),
        out.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        EVICT_W="__EVICT__",
        num_warps=__NUM_WARPS__,
        num_stages=__NUM_STAGES__,
    )
    return out
