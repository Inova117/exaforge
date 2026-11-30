"""Gen 4 (Island 1 — Single-Kernel Fused Triton Tensor Core): L2-Swizzled Multi-Group/128-Row Tile-Aligned GEMM + Swish + AddBias + GroupNorm (KB L2 #37).

Refines g003 (1.22x compile / 2.63x eager):
  - Adds L2-cache-friendly `GROUP_M=8` CTA swizzling so adjacent CTAs reuse `X` and `W` tiles.
  - Uses `BLOCK_M=128` for `M >= 128, GS <= 64` (doubling weight reuse in registers!).
  - For `GS == 32`, packs 2 contiguous groups (`BLOCK_N=64`) per CTA via `.reshape(BLOCK_M, 2, 32)`
    so Tensor Cores operate at full 128x64x64 width while still reducing each 32-channel group
    independently in registers!
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_gemm_swish_gn_v4(
    X_ptr, W_ptr, B_ptr, ADDB_ptr, GNW_ptr, GNB_ptr, OUT_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    GS: tl.constexpr,
    GROUPS_PER_CTA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    BLOCK_N: tl.constexpr = GS * GROUPS_PER_CTA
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

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        a = tl.load(X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(W_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                    mask=mask_k[:, None], other=0.0)
        acc = tl.dot(a, b, acc)

    bias = tl.load(B_ptr + offs_n).to(tl.float32)
    ab = tl.load(ADDB_ptr + offs_n).to(tl.float32)
    h = acc + bias[None, :]
    y = h * tl.sigmoid(h) + ab[None, :]

    if GROUPS_PER_CTA == 1:
        mean = tl.sum(y, axis=1) / GS
        diff = y - mean[:, None]
        var = tl.sum(diff * diff, axis=1) / GS
        rstd = tl.rsqrt(var + 1e-5)
        normed = diff * rstd[:, None]
    else:
        y3 = tl.reshape(y, (BLOCK_M, GROUPS_PER_CTA, GS))
        mean = tl.sum(y3, axis=2) / GS
        diff = y3 - mean[:, :, None]
        var = tl.sum(diff * diff, axis=2) / GS
        rstd = tl.rsqrt(var + 1e-5)
        normed = tl.reshape(diff * rstd[:, :, None], (BLOCK_M, BLOCK_N))

    gnw = tl.load(GNW_ptr + offs_n).to(tl.float32)
    gnb = tl.load(GNB_ptr + offs_n).to(tl.float32)
    out = normed * gnw[None, :] + gnb[None, :]

    tl.store(OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
             out.to(tl.float16), mask=mask_m[:, None])


def run_kernel(x, weight, bias, add_bias, gn_weight, gn_bias, num_groups: int):
    M, K = x.shape
    N = weight.shape[0]
    GS = N // num_groups
    if GS in (32, 64, 128) and (N % GS == 0):
        out = torch.empty((M, N), dtype=torch.float16, device=x.device)
        if GS == 32 and (num_groups % 2 == 0):
            gpc = 2
            BLOCK_M = 128 if M >= 128 else 64
            nw = 4
        elif GS == 64:
            gpc = 2 if (num_groups % 2 == 0) else 1
            BLOCK_M = 128 if M >= 128 else 64
            nw = 8 if (gpc == 2 and BLOCK_M == 128) else 4
        else:
            gpc = 1
            BLOCK_M = 64
            nw = 4
        BLOCK_N = GS * gpc
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _fused_gemm_swish_gn_v4[grid](
            x, weight, bias, add_bias, gn_weight, gn_bias, out,
            M, N, K,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            out.stride(0), out.stride(1),
            GS=GS, GROUPS_PER_CTA=gpc, BLOCK_M=BLOCK_M, BLOCK_K=64, GROUP_M=8,
            num_warps=nw, num_stages=3,
        )
        return out
    h = F.linear(x, weight, bias).float()
    h = torch.sigmoid(h) * h + add_bias.float()
    return F.group_norm(h, num_groups, gn_weight.float(), gn_bias.float(), eps=1e-5).to(torch.float16)
