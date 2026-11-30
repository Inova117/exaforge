"""Gen 1 (Island 0 — Triton): cuBLAS FP16 Linear + Single-Pass Triton Sigmoid+RowSum."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _sigmoid_sum_kernel(H_ptr, OUT_ptr, M, N, stride_hm, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        offs = n0 + tl.arange(0, BLOCK_N)
        mask = offs < N
        h = tl.load(H_ptr + row * stride_hm + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.where(mask, tl.sigmoid(h), 0.0)
        acc += s
    tl.store(OUT_ptr + row, tl.sum(acc, axis=0).to(tl.float16))


def run_kernel(x, weight, bias):
    h = F.linear(x, weight, bias)
    M, N = h.shape
    out = torch.empty((M, 1), dtype=torch.float16, device=x.device)
    _sigmoid_sum_kernel[(M,)](h, out, M, N, h.stride(0), BLOCK_N=1024, num_warps=4)
    return out
