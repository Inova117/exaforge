"""Gen 1 (Island 0 — Triton): cuBLAS Linear + Single-Pass 5-Op Activation Chain (Add+Swish+Tanh+GELU+Hardtanh)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_5op_epilogue_kernel(
    H_ptr, B_ptr, ADD_ptr, OUT_ptr, M, N, BLOCK_N: tl.constexpr
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    h = tl.load(H_ptr + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(ADD_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    x = h + b + a
    x = x * tl.sigmoid(x)
    # tanh(x)
    e2 = tl.exp(-2.0 * tl.abs(x))
    t = tl.where(x >= 0.0, (1.0 - e2) / (1.0 + e2), (e2 - 1.0) / (1.0 + e2))
    # exact GELU: 0.5 * t * (1 + erf(t / sqrt(2)))
    g = 0.5 * t * (1.0 + tl.extra.cuda.libdevice.erf(t * 0.7071067811865475))
    y = tl.minimum(tl.maximum(g, -1.0), 1.0)
    tl.store(OUT_ptr + row * N + offs, y.to(tl.float16), mask=mask)


def run_kernel(x, weight, bias, add_val):
    h = torch.matmul(x, weight.t()).contiguous()
    M, N = h.shape
    out = torch.empty_like(h)
    BLOCK_N = 1024
    _fused_5op_epilogue_kernel[(M, triton.cdiv(N, BLOCK_N))](
        h, bias, add_val, out, M, N, BLOCK_N=BLOCK_N, num_warps=4,
    )
    return out
