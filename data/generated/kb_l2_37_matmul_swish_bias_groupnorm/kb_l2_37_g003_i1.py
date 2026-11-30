"""Gen 3 (Island 1 — Single-Kernel Fused Triton Tensor Core): GEMM + Swish + AddBias + GroupNorm.

Breakthrough tile-aligned fusion: aligns GEMM output tile `BLOCK_N == GS` (e.g. 64 or 32)
so each Tensor Core CTA holds an ENTIRE GroupNorm group in registers right after `tl.dot`!
Computes `silu(acc + bias) + add_bias -> GroupNorm(mean, var, rstd, gn_w, gn_b)` directly
in registers and writes ONLY the final normalized output — ZERO intermediate (M, N) DRAM traffic!
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_gemm_swish_gn_kernel(
    X_ptr, W_ptr, B_ptr, ADDB_ptr, GNW_ptr, GNB_ptr, OUT_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    GS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_g * GS + tl.arange(0, GS)
    mask_m = offs_m < M

    acc = tl.zeros((BLOCK_M, GS), dtype=tl.float32)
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

    mean = tl.sum(y, axis=1) / GS
    diff = y - mean[:, None]
    var = tl.sum(diff * diff, axis=1) / GS
    rstd = tl.rsqrt(var + 1e-5)

    gnw = tl.load(GNW_ptr + offs_n).to(tl.float32)
    gnb = tl.load(GNB_ptr + offs_n).to(tl.float32)
    out = diff * rstd[:, None] * gnw[None, :] + gnb[None, :]

    tl.store(OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
             out.to(tl.float16), mask=mask_m[:, None])


def run_kernel(x, weight, bias, add_bias, gn_weight, gn_bias, num_groups: int):
    M, K = x.shape
    N = weight.shape[0]
    GS = N // num_groups
    if GS in (32, 64, 128) and (N % GS == 0):
        out = torch.empty((M, N), dtype=torch.float16, device=x.device)
        BLOCK_M = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), num_groups)
        _fused_gemm_swish_gn_kernel[grid](
            x, weight, bias, add_bias, gn_weight, gn_bias, out,
            M, N, K,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            out.stride(0), out.stride(1),
            GS=GS, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
            num_warps=4, num_stages=3,
        )
        return out
    # Dynamic fallback for non-power-of-2 GS (e.g. GS=32/48)
    h = F.linear(x, weight, bias).float()
    h = torch.sigmoid(h) * h + add_bias.float()
    return F.group_norm(h, num_groups, gn_weight.float(), gn_bias.float(), eps=1e-5).to(torch.float16)
