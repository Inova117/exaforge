"""Gen 5 (Island 0 — Triton): cuBLAS addmm + 2D Split-N High-Occupancy Sigmoid+Sum (KB L2 #56)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sigmoid_sum_splitn_kernel(
    H_ptr, OUT_f32_ptr, M, N, stride_hm, BLOCK_N: tl.constexpr
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    h = tl.load(H_ptr + row * stride_hm + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sum(tl.where(mask, tl.sigmoid(h), 0.0), axis=0)
    tl.atomic_add(OUT_f32_ptr + row, s)


def run_kernel(x, weight, bias):
    h = torch.addmm(bias, x, weight.t())
    M, N = h.shape
    out_f32 = torch.zeros((M, 1), dtype=torch.float32, device=x.device)
    BLOCK_N = 1024
    _sigmoid_sum_splitn_kernel[(M, triton.cdiv(N, BLOCK_N))](
        h, out_f32, M, N, h.stride(0), BLOCK_N=BLOCK_N, num_warps=4,
    )
    return out_f32.to(torch.float16)
