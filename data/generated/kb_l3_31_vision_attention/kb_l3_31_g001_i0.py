"""Gen 1 (Island 0 — Triton): Bidirectional Zero-Copy FlashAttention-2 + Fused Residual LayerNorm for Vision Attention (KB L3 #31)."""

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _flash_bidir_attn_v1(
    QKV_ptr, OUT_ptr, S, C, NH, D: tl.constexpr, scale_log2e,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // NH
    h = pid_bh % NH

    stride_qkv_b = S * 3 * C
    stride_qkv_s = 3 * C
    stride_out_b = S * C
    stride_out_s = C

    q_base = QKV_ptr + b * stride_qkv_b + h * D
    k_base = QKV_ptr + b * stride_qkv_b + C + h * D
    v_base = QKV_ptr + b * stride_qkv_b + 2 * C + h * D

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < S

    q = tl.load(q_base + offs_m[:, None] * stride_qkv_s + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

    for n0 in range(0, S, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S
        k = tl.load(k_base + offs_n[:, None] * stride_qkv_s + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)).to(tl.float16).to(tl.float32) * scale_log2e
        qk = tl.where(mask_n[None, :], qk, -float("inf"))
        m_blk = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(v_base + offs_n[:, None] * stride_qkv_s + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_new

    out = acc / l_i[:, None]
    out_base = OUT_ptr + b * stride_out_b + h * D
    tl.store(out_base + offs_m[:, None] * stride_out_s + offs_d[None, :], out.to(tl.float16), mask=mask_m[:, None])


@triton.jit
def _fused_res_ln_v1(Y_ptr, X_ptr, W_ptr, B_ptr, OUT_ptr, C, BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    y = tl.load(Y_ptr + row * C + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X_ptr + row * C + offs, mask=mask, other=0.0).to(tl.float32)
    h = y + x
    mean = tl.sum(tl.where(mask, h, 0.0), axis=0) / C
    diff = tl.where(mask, h - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / C
    rstd = tl.rsqrt(var + 1e-5)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT_ptr + row * C + offs, (diff * rstd * w + b).to(tl.float16), mask=mask)


def run_kernel(x, w_qkv, b_qkv, w_proj, b_proj, ln_w, ln_b, num_heads: int):
    B, C, H, W = x.shape
    S = H * W
    D = C // num_heads
    xs = x.view(B, C, S).permute(0, 2, 1).contiguous().view(B * S, C)
    qkv = torch.addmm(b_qkv, xs, w_qkv.t())
    y = torch.empty_like(xs)
    BLOCK_M, BLOCK_N = 64, 64
    scale_log2e = (1.0 / math.sqrt(D)) * 1.4426950408889634
    _flash_bidir_attn_v1[(triton.cdiv(S, BLOCK_M), B * num_heads)](
        qkv, y, S, C, num_heads, D=D, scale_log2e=scale_log2e,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4, num_stages=3,
    )
    proj = torch.addmm(b_proj, y, w_proj.t())
    out_sc = torch.empty_like(xs)
    BLOCK_C = max(128, triton.next_power_of_2(C))
    _fused_res_ln_v1[(B * S,)](proj, xs, ln_w, ln_b, out_sc, C, BLOCK_C=BLOCK_C, num_warps=4)
    return out_sc.view(B, S, C).permute(0, 2, 1).contiguous().view(B, C, H, W)
