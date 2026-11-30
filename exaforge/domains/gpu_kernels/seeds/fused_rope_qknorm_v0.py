"""Seed v0: Single-Pass Triton Fused QK-RMSNorm + Rotary Position Embedding (RoPE).

Fuses per-head RMSNorm and half-split RoPE rotation into a single DRAM pass,
processing BLOCK_H heads per CTA so cos/sin tables and weight are reused in L1/registers.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_rope_qknorm_kernel(
    X_ptr,
    W_ptr,
    COS_ptr,
    SIN_ptr,
    OUT_ptr,
    B,
    H,
    D,
    HALF_D,
    stride_xb,
    stride_xh,
    stride_xd,
    stride_cb,
    stride_cd,
    stride_ob,
    stride_oh,
    stride_od,
    eps,
    BLOCK_H: tl.constexpr,
    BLOCK_HALF_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_hg = tl.program_id(1)

    offs_h = pid_hg * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H

    offs_hd = tl.arange(0, BLOCK_HALF_D)
    mask_hd = offs_hd < HALF_D

    # Load shared cos, sin, and norm weights ONCE across BLOCK_H heads
    cos = tl.load(COS_ptr + pid_b * stride_cb + offs_hd * stride_cd, mask=mask_hd, other=0.0).to(tl.float32)
    sin = tl.load(SIN_ptr + pid_b * stride_cb + offs_hd * stride_cd, mask=mask_hd, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
    w2 = tl.load(W_ptr + (offs_hd + HALF_D), mask=mask_hd, other=0.0).to(tl.float32)

    mask_2d = mask_h[:, None] & mask_hd[None, :]
    base_x = X_ptr + pid_b * stride_xb + offs_h[:, None] * stride_xh
    x1 = tl.load(base_x + offs_hd[None, :] * stride_xd, mask=mask_2d, other=0.0).to(tl.float32)
    x2 = tl.load(base_x + (offs_hd[None, :] + HALF_D) * stride_xd, mask=mask_2d, other=0.0).to(tl.float32)

    # Exact per-head RMSNorm across both halves simultaneously
    sq_sum = tl.sum(x1 * x1 + x2 * x2, axis=1)  # (BLOCK_H,)
    rstd = tl.rsqrt(sq_sum / D + eps)[:, None]

    xn1 = x1 * rstd * w1[None, :]
    xn2 = x2 * rstd * w2[None, :]

    # Fused RoPE rotation in registers
    y1 = xn1 * cos[None, :] - xn2 * sin[None, :]
    y2 = xn1 * sin[None, :] + xn2 * cos[None, :]

    base_o = OUT_ptr + pid_b * stride_ob + offs_h[:, None] * stride_oh
    tl.store(base_o + offs_hd[None, :] * stride_od, y1.to(tl.float16), mask=mask_2d)
    tl.store(base_o + (offs_hd[None, :] + HALF_D) * stride_od, y2.to(tl.float16), mask=mask_2d)


def run_kernel(x, weight, cos, sin, eps: float = 1e-6):
    B, H, D = x.shape
    HALF_D = D // 2
    out = torch.empty_like(x)
    BLOCK_HALF_D = max(16, triton.next_power_of_2(HALF_D))
    BLOCK_H = 8 if BLOCK_HALF_D <= 64 else 4
    grid = (B, triton.cdiv(H, BLOCK_H))
    _fused_rope_qknorm_kernel[grid](
        x,
        weight,
        cos,
        sin,
        out,
        B,
        H,
        D,
        HALF_D,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        cos.stride(0),
        cos.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        eps,
        BLOCK_H=BLOCK_H,
        BLOCK_HALF_D=BLOCK_HALF_D,
        num_warps=4,
    )
    return out
