"""Gen 5 (Island 0 — Triton): cuBLAS addmm + In-Place Register-Cached GELU+Softmax (zero output alloc, KB L2 #99)."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _inplace_gelu_softmax_kernel(H_ptr, M, N, stride_hm, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    ptrs = H_ptr + row * stride_hm + offs
    h = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
    g = 0.5 * h * (1.0 + tl.extra.cuda.libdevice.erf(h * 0.7071067811865475))
    g = tl.where(mask, g, -float("inf"))
    m = tl.max(g, axis=0)
    e = tl.exp(g - m)
    s = tl.sum(e, axis=0)
    tl.store(ptrs, (e / s).to(tl.float16), mask=mask)


def run_kernel(x, weight, bias):
    h = torch.addmm(bias, x, weight.t())
    M, N = h.shape
    BLOCK_N = max(1024, triton.next_power_of_2(N))
    if BLOCK_N <= 8192:
        _inplace_gelu_softmax_kernel[(M,)](h, M, N, h.stride(0), BLOCK_N=BLOCK_N, num_warps=8)
        return h
    return F.softmax(F.gelu(h.float()), dim=1).to(torch.float16)
