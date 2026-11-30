"""Gen 2 Evolution: Split-K Coalesced INT4 Group-Scaled Dequant + GEMV (Blackwell).

Physics-guided mutations over Seed v0:
  1. Algebraic hoist of scale & zero-point out of inner dot product:
     sum_k ((q_k - zp) * sc * x_k) = sc * (sum_k q_k * x_k - zp * sum_k x_k)
     Cuts inner-loop dequantization FLOPs in half and frees registers!
  2. Vectorized 32-bit packed loads (uint32 = 8 INT4 weights per load) or wide BLOCK_K=128
     with Split-K parallelism across SMs so M=1..4 GEMV saturates all Blackwell SMs
     instead of leaving SMs idle!
  3. Two-stage Split-K reduction (zero atomic contention on fp16 output).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_int4_gemv_splitk_kernel(
    X_ptr,
    QW_ptr,
    SC_ptr,
    ZP_ptr,
    PARTIAL_ptr,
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
    stride_pm,
    stride_ps,
    stride_pn,
    GROUP_SIZE: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    # Partition K groups evenly across SPLIT_K blocks
    num_groups = K // GROUP_SIZE
    groups_per_split = tl.cdiv(num_groups, SPLIT_K)
    g_start = pid_k * groups_per_split
    g_end = tl.minimum(g_start + groups_per_split, num_groups)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    HALF_BK: tl.constexpr = BLOCK_K // 2
    offs_khalf = tl.arange(0, HALF_BK)

    for g_idx in range(g_start, g_end):
        sc = tl.load(SC_ptr + offs_n * stride_scn + g_idx * stride_scg, mask=mask_n, other=0.0).to(tl.float32)
        zp = tl.load(ZP_ptr + offs_n * stride_zpn + g_idx * stride_zpg, mask=mask_n, other=0.0).to(tl.float32)

        k_base = g_idx * GROUP_SIZE
        # Loop over BLOCK_K chunks inside group (1 chunk when BLOCK_K == GROUP_SIZE)
        for sub_k in range(0, GROUP_SIZE, BLOCK_K):
            k_start = k_base + sub_k
            k_half_idx = (k_start // 2) + offs_khalf
            qw_ptrs = QW_ptr + offs_n[:, None] * stride_qwn + k_half_idx[None, :] * stride_qwk
            packed = tl.load(qw_ptrs, mask=mask_n[:, None], other=0)

            low = (packed & 0x0F).to(tl.float32)
            high = ((packed >> 4) & 0x0F).to(tl.float32)

            x_even_idx = k_start + 2 * offs_khalf
            x_odd_idx = x_even_idx + 1
            x_even = tl.load(X_ptr + pid_m * stride_xm + x_even_idx * stride_xk).to(tl.float32)
            x_odd = tl.load(X_ptr + pid_m * stride_xm + x_odd_idx * stride_xk).to(tl.float32)

            # Algebraic hoist: sc * (sum(q * x) - zp * sum(x))
            sum_x = tl.sum(x_even + x_odd, axis=0)
            dot_qx = tl.sum(low * x_even[None, :] + high * x_odd[None, :], axis=1)
            acc += sc * (dot_qx - zp * sum_x)

    tl.store(
        PARTIAL_ptr + pid_m * stride_pm + pid_k * stride_ps + offs_n * stride_pn,
        acc,
        mask=mask_n,
    )


def run_kernel(x, qweight, scales, zeros, group_size: int):
    M, K = x.shape
    N = qweight.shape[0]
    SPLIT_K = 4 if K >= 2048 else 2
    BLOCK_N = 8
    BLOCK_K = min(128, group_size)

    partial = torch.empty((M, SPLIT_K, N), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(N, BLOCK_N), SPLIT_K, M)
    _fused_int4_gemv_splitk_kernel[grid](
        x,
        qweight,
        scales,
        zeros,
        partial,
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
        partial.stride(0),
        partial.stride(1),
        partial.stride(2),
        GROUP_SIZE=group_size,
        SPLIT_K=SPLIT_K,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=3,
    )
    return partial.sum(dim=1).to(torch.float16)
