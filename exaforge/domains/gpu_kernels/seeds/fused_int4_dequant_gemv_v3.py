"""Gen 3 Evolution: Single-Pass Multi-M Weight-Reuse + Algebraic Hoist INT4 Dequant GEMV.

Physics-guided crossover from Ledger & Verifier feedback:
  - Parent v0 (5.53x vs torch.compile) revealed a 2.5x BW collapse at M=4 (61.8 GB/s vs 177.5 GB/s)
    because grid=(cdiv(N, BLOCK_N), M) streamed the packed INT4 qweight matrix from DRAM M times.
  - Parent v2 proved Split-K's second reduction kernel added launch overhead on RTX 5060,
    but algebraic hoisting `sc * (dot(q, x) - zp * sum(x))` improved precision & cut FLOPs.
  - Gen 3 fuses BOTH insights:
      1. Grid = (cdiv(N, BLOCK_N),) — loads each INT4 qweight byte from DRAM EXACTLY ONCE.
      2. Reuses unpacked nibbles across all M decode tokens in registers simultaneously!
      3. Applies algebraic scale/zero-point hoisting in FP32 accumulators.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_int4_gemv_v3_kernel(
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
    BLOCK_M: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    HALF_BK: tl.constexpr = BLOCK_K // 2
    offs_khalf = tl.arange(0, HALF_BK)

    for k_start in range(0, K, BLOCK_K):
        g_idx = k_start // GROUP_SIZE
        sc = tl.load(SC_ptr + offs_n * stride_scn + g_idx * stride_scg, mask=mask_n, other=0.0).to(tl.float32)
        zp = tl.load(ZP_ptr + offs_n * stride_zpn + g_idx * stride_zpg, mask=mask_n, other=0.0).to(tl.float32)

        # Load packed INT4 weights ONCE for all M tokens: shape (BLOCK_N, HALF_BK)
        k_half_idx = (k_start // 2) + offs_khalf
        qw_ptrs = QW_ptr + offs_n[:, None] * stride_qwn + k_half_idx[None, :] * stride_qwk
        packed = tl.load(qw_ptrs, mask=mask_n[:, None] & (k_half_idx[None, :] < (K // 2)), other=0)

        low = (packed & 0x0F).to(tl.float32)
        high = ((packed >> 4) & 0x0F).to(tl.float32)

        # Load X for all M tokens: shape (BLOCK_M, HALF_BK)
        x_even_idx = k_start + 2 * offs_khalf
        x_odd_idx = x_even_idx + 1
        x_even = tl.load(
            X_ptr + offs_m[:, None] * stride_xm + x_even_idx[None, :] * stride_xk,
            mask=mask_m[:, None] & (x_even_idx[None, :] < K),
            other=0.0,
        ).to(tl.float32)
        x_odd = tl.load(
            X_ptr + offs_m[:, None] * stride_xm + x_odd_idx[None, :] * stride_xk,
            mask=mask_m[:, None] & (x_odd_idx[None, :] < K),
            other=0.0,
        ).to(tl.float32)

        # Algebraic hoist across M tokens:
        # For each m: sum_k ((q - zp)*sc * x_m) = sc * (dot(x_m, q) - zp * sum(x_m))
        sum_x = tl.sum(x_even + x_odd, axis=1)  # (BLOCK_M,)

        # Compute (BLOCK_M, BLOCK_N) dot product directly in registers via static loop over M
        # (M <= 4 in decode; unrolled completely by Triton with zero tensor-core padding waste!)
        # Actually tl.sum over axis=2 on (BLOCK_M, BLOCK_N, HALF_BK) works when BLOCK_M <= 4:
        dot_qx = tl.sum(
            x_even[:, None, :] * low[None, :, :] + x_odd[:, None, :] * high[None, :, :],
            axis=2,
        )  # (BLOCK_M, BLOCK_N)
        acc += (dot_qx - sum_x[:, None] * zp[None, :]) * sc[None, :]

    out_ptrs = OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc.to(tl.float16), mask=mask_m[:, None] & mask_n[None, :])


def run_kernel(x, qweight, scales, zeros, group_size: int):
    M, K = x.shape
    N = qweight.shape[0]
    out = torch.empty((M, N), dtype=torch.float16, device=x.device)
    BLOCK_N = 16
    BLOCK_K = min(128, group_size)
    BLOCK_M = max(1, triton.next_power_of_2(M))
    grid = (triton.cdiv(N, BLOCK_N),)
    _fused_int4_gemv_v3_kernel[grid](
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
        BLOCK_M=BLOCK_M,
        num_warps=4,
        num_stages=3,
    )
    return out
