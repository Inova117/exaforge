"""Gen 1 (Island 0 — Triton): cuBLAS FP16 Linear + Single-Pass Online Scale2+Clamp+LogSumExp+Mish.

Eliminates the FP32 (M, N) cast and 5 intermediate DRAM passes from PyTorch Eager/Inductor
by folding `h * scale + h * scale -> clamp -> online logsumexp -> lse * mish(lse)` into one pass.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_scale_clamp_lse_mish_kernel(
    H_ptr,
    OUT_ptr,
    M,
    N,
    stride_hm,
    scale2,
    cmin,
    cmax,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    m_i = -float("inf")
    l_i = 0.0
    for n0 in range(0, N, BLOCK_N):
        offs = n0 + tl.arange(0, BLOCK_N)
        mask = offs < N
        h = tl.load(H_ptr + row * stride_hm + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.minimum(tl.maximum(h * scale2, cmin), cmax)
        v = tl.where(mask, v, -float("inf"))
        m_blk = tl.max(v, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(v - m_new), axis=0)
        m_i = m_new
    lse = m_i + tl.log(l_i)
    # mish(x) = x * tanh(softplus(x))
    sp = tl.where(lse > 20.0, lse, tl.log(1.0 + tl.exp(lse)))
    e2 = tl.exp(-2.0 * sp)
    th = (1.0 - e2) / (1.0 + e2)
    out = lse * (lse * th)
    tl.store(OUT_ptr + row, out.to(tl.float16))


def run_kernel(x, weight, bias, scale_factor: float, clamp_min: float, clamp_max: float):
    h = F.linear(x, weight, bias)
    M, N = h.shape
    out = torch.empty((M, 1), dtype=torch.float16, device=x.device)
    _fused_scale_clamp_lse_mish_kernel[(M,)](
        h, out, M, N, h.stride(0), float(scale_factor) * 2.0, float(clamp_min), float(clamp_max),
        BLOCK_N=1024, num_warps=4,
    )
    return out
