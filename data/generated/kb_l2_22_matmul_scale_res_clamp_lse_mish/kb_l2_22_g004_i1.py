"""Gen 4 (Island 1 — Triton): L2-Swizzled Adaptive-Tile Single-Pass GEMM + Scale2+Clamp+OnlineLSE+Mish (KB L2 #22).

Silicon-physics innovations over g003 (1.000x compile):
  1. L2-cache-friendly GROUP_M=8 CTA swizzling maximizes X & W reuse in Blackwell's 32MB L2.
  2. Adaptive Blackwell Tensor Core tiles (`128x128x64` w/ 8 warps for large M, `64x128x64` w/
     4 warps & 4 stages for smaller M) + 32x-smaller partial LSE reduction buffer.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_gemm_lse_swizzled_kernel(
    X_ptr, W_ptr, B_ptr,
    PM_ptr, PL_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_pm, stride_pn,
    scale2, cmin, cmax,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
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
        mask_k = offs_k < K
        a = tl.load(X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(W_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                    mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)

    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    v = (acc + bias[None, :]) * scale2
    v = tl.minimum(tl.maximum(v, cmin), cmax)
    v = tl.where(mask_n[None, :], v, -float("inf"))

    m_tile = tl.max(v, axis=1)
    l_tile = tl.sum(tl.exp(v - m_tile[:, None]), axis=1)

    tl.store(PM_ptr + offs_m * stride_pm + pid_n * stride_pn, m_tile, mask=mask_m)
    tl.store(PL_ptr + offs_m * stride_pm + pid_n * stride_pn, l_tile, mask=mask_m)


@triton.jit
def _reduce_tiles_mish_v4(
    PM_ptr, PL_ptr, OUT_ptr, M, NTILES, stride_pm, BLOCK_T: tl.constexpr
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_T)
    mask = offs < NTILES
    pm = tl.load(PM_ptr + row * stride_pm + offs, mask=mask, other=-float("inf"))
    pl = tl.load(PL_ptr + row * stride_pm + offs, mask=mask, other=0.0)
    m_glob = tl.max(pm, axis=0)
    l_glob = tl.sum(pl * tl.exp(pm - m_glob), axis=0)
    lse = m_glob + tl.log(l_glob)
    sp = tl.where(lse > 20.0, lse, tl.log(1.0 + tl.exp(lse)))
    e2 = tl.exp(-2.0 * sp)
    th = (1.0 - e2) / (1.0 + e2)
    tl.store(OUT_ptr + row, (lse * (lse * th)).to(tl.float16))


def run_kernel(x, weight, bias, scale_factor: float, clamp_min: float, clamp_max: float):
    M, K = x.shape
    N = weight.shape[0]
    if M >= 1024:
        BLOCK_M, BLOCK_N, BLOCK_K, nw, ns = 128, 128, 64, 8, 3
    else:
        BLOCK_M, BLOCK_N, BLOCK_K, nw, ns = 64, 128, 64, 4, 4
    ntiles = triton.cdiv(N, BLOCK_N)
    pm = torch.empty((M, ntiles), dtype=torch.float32, device=x.device)
    pl = torch.empty((M, ntiles), dtype=torch.float32, device=x.device)
    out = torch.empty((M, 1), dtype=torch.float16, device=x.device)

    grid = (triton.cdiv(M, BLOCK_M) * ntiles,)
    _fused_gemm_lse_swizzled_kernel[grid](
        x, weight, bias, pm, pl,
        M, N, K,
        x.stride(0), x.stride(1),
        weight.stride(0), weight.stride(1),
        pm.stride(0), pm.stride(1),
        float(scale_factor) * 2.0, float(clamp_min), float(clamp_max),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, GROUP_M=8,
        num_warps=nw, num_stages=ns,
    )
    BLOCK_T = max(32, triton.next_power_of_2(ntiles))
    _reduce_tiles_mish_v4[(M,)](pm, pl, out, M, ntiles, pm.stride(0), BLOCK_T=BLOCK_T, num_warps=2)
    return out
