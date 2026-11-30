"""Seed v0: Single-pass Triton Fused Residual + RMSNorm + SwiGLU Gate."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_rmsnorm_swiglu_kernel(
    X_ptr,
    RES_ptr,
    GATE_ptr,
    W_ptr,
    OUT_ptr,
    stride_x_row,
    stride_res_row,
    stride_gate_row,
    stride_out_row,
    D,
    eps,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D

    x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(RES_ptr + row * stride_res_row + cols, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(GATE_ptr + row * stride_gate_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    h = x + res
    var = tl.sum(h * h, axis=0) / D
    rstd = tl.rsqrt(var + eps)
    norm = h * rstd * w
    silu_gate = gate * tl.sigmoid(gate)
    out = norm * silu_gate

    tl.store(OUT_ptr + row * stride_out_row + cols, out.to(tl.float16), mask=mask)


def run_kernel(x, residual, gate, weight, eps: float = 1e-6):
    N, D = x.shape
    out = torch.empty_like(x)
    BLOCK_D = triton.next_power_of_2(D)
    num_warps = 8 if BLOCK_D >= 4096 else (4 if BLOCK_D >= 1024 else 2)
    _fused_rmsnorm_swiglu_kernel[(N,)](
        x,
        residual,
        gate,
        weight,
        out,
        x.stride(0),
        residual.stride(0),
        gate.stride(0),
        out.stride(0),
        D,
        eps,
        BLOCK_D=BLOCK_D,
        num_warps=num_warps,
    )
    return out
