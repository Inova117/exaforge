"""Gen 1 (Island 0 — Triton): cuBLAS FP16 Linear + Single-Pass Triton Swish+AddBias+GroupNorm.

Eliminates 4 intermediate FP32 (M, N) DRAM tensors by computing SiLU, adding `add_bias`,
reducing group mean/var in registers, and writing normalized FP16 output in one pass.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _swish_bias_groupnorm_kernel(
    H_ptr,
    ADDB_ptr,
    GNW_ptr,
    GNB_ptr,
    OUT_ptr,
    M,
    N,
    G,
    GS: tl.constexpr,
    BLOCK_GS: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // G
    grp = pid % G
    offs = tl.arange(0, BLOCK_GS)
    mask = offs < GS
    col = grp * GS + offs

    h = tl.load(H_ptr + row * N + col, mask=mask, other=0.0).to(tl.float32)
    ab = tl.load(ADDB_ptr + col, mask=mask, other=0.0).to(tl.float32)
    y = h * tl.sigmoid(h) + ab
    y_masked = tl.where(mask, y, 0.0)

    mean = tl.sum(y_masked, axis=0) / GS
    diff = tl.where(mask, y - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / GS
    rstd = tl.rsqrt(var + 1e-5)

    gnw = tl.load(GNW_ptr + col, mask=mask, other=0.0).to(tl.float32)
    gnb = tl.load(GNB_ptr + col, mask=mask, other=0.0).to(tl.float32)
    out = (y - mean) * rstd * gnw + gnb
    tl.store(OUT_ptr + row * N + col, out.to(tl.float16), mask=mask)


def run_kernel(x, weight, bias, add_bias, gn_weight, gn_bias, num_groups: int):
    h = F.linear(x, weight, bias).contiguous()
    M, N = h.shape
    GS = N // num_groups
    out = torch.empty_like(h)
    BLOCK_GS = max(32, triton.next_power_of_2(GS))
    _swish_bias_groupnorm_kernel[(M * num_groups,)](
        h, add_bias, gn_weight, gn_bias, out,
        M, N, num_groups, GS=GS, BLOCK_GS=BLOCK_GS, num_warps=2,
    )
    return out
