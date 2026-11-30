"""Gen 1 (Island 0 — Triton): cuBLAS Linear + Single-Pass Register-Cached GELU+Softmax."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_gelu_softmax_kernel(H_ptr, OUT_ptr, M, N, stride_hm, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    h = tl.load(H_ptr + row * stride_hm + offs, mask=mask, other=0.0).to(tl.float32)
    g = 0.5 * h * (1.0 + tl.extra.cuda.libdevice.erf(h * 0.7071067811865475))
    g = tl.where(mask, g, -float("inf"))
    m = tl.max(g, axis=0)
    e = tl.exp(g - m)
    s = tl.sum(e, axis=0)
    tl.store(OUT_ptr + row * stride_hm + offs, (e / s).to(tl.float16), mask=mask)


def run_kernel(x, weight, bias):
    h = F.linear(x, weight, bias).contiguous()
    M, N = h.shape
    out = torch.empty_like(h)
    BLOCK_N = max(1024, triton.next_power_of_2(N))
    if BLOCK_N <= 8192:
        _fused_gelu_softmax_kernel[(M,)](h, out, M, N, h.stride(0), BLOCK_N=BLOCK_N, num_warps=8)
    else:
        hf = F.gelu(h.float())
        out = F.softmax(hf, dim=1).to(torch.float16)
    return out
