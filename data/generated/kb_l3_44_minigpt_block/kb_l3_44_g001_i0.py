"""Gen 1 (Island 0 — Triton): Fused MiniGPT Transformer Block (Triton LN + Zero-Copy Split-Causal FlashAttention-2 + Fused NewGELU).

Cross-pollinates our Split-Causal Reverse-Wave FlashAttention-2 kernel into the full GPT block
and replaces PyTorch's unfused LayerNorm and 6-op Karpathy NewGELU with single-pass Triton kernels.
"""

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _layernorm_f16_kernel(X_ptr, W_ptr, B_ptr, OUT_ptr, C, BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    x = tl.load(X_ptr + row * C + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(tl.where(mask, x, 0.0), axis=0) / C
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / C
    rstd = tl.rsqrt(var + 1e-5)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = diff * rstd * w + b
    tl.store(OUT_ptr + row * C + offs, out.to(tl.float16), mask=mask)


@triton.jit
def _newgelu_f16_kernel(X_ptr, OUT_ptr, N_ELEM, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_ELEM
    x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    e2 = tl.exp(-2.0 * tl.abs(u))
    th = tl.where(u >= 0.0, (1.0 - e2) / (1.0 + e2), (e2 - 1.0) / (1.0 + e2))
    out = 0.5 * x * (1.0 + th)
    tl.store(OUT_ptr + offs, out.to(tl.float16), mask=mask)


@triton.jit
def _flash_causal_gpt_kernel(
    QKV_ptr, OUT_ptr, T, C, H, NUM_M, D: tl.constexpr, scale_log2e,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = NUM_M - 1 - tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    stride_qkv_b = T * 3 * C
    stride_qkv_t = 3 * C
    stride_out_b = T * C
    stride_out_t = C

    q_base = QKV_ptr + b * stride_qkv_b + h * D
    k_base = QKV_ptr + b * stride_qkv_b + C + h * D
    v_base = QKV_ptr + b * stride_qkv_b + 2 * C + h * D

    m_start = pid_m * BLOCK_M
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < T

    q = tl.load(q_base + offs_m[:, None] * stride_qkv_t + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

    for n0 in range(0, m_start, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        k = tl.load(k_base + offs_n[:, None] * stride_qkv_t + offs_d[None, :])
        qk = tl.dot(q, tl.trans(k)).to(tl.float16).to(tl.float32) * scale_log2e
        m_blk = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(v_base + offs_n[:, None] * stride_qkv_t + offs_d[None, :])
        acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_new

    n_end = tl.minimum(T, m_start + BLOCK_M)
    for n0 in range(m_start, n_end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T
        k = tl.load(k_base + offs_n[:, None] * stride_qkv_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)).to(tl.float16).to(tl.float32) * scale_log2e
        causal_mask = (offs_n[None, :] <= offs_m[:, None]) & mask_n[None, :]
        qk = tl.where(causal_mask, qk, -float("inf"))
        m_blk = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(v_base + offs_n[:, None] * stride_qkv_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_new

    out = acc / l_i[:, None]
    out_base = OUT_ptr + b * stride_out_b + h * D
    tl.store(out_base + offs_m[:, None] * stride_out_t + offs_d[None, :], out.to(tl.float16), mask=mask_m[:, None])


def run_kernel(x, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w_fc, b_fc, w_mlp, b_mlp, n_head: int):
    B, T, C = x.shape
    M = B * T
    D = C // n_head
    x_2d = x.contiguous().view(M, C)
    BLOCK_C = max(128, triton.next_power_of_2(C))

    h1 = torch.empty_like(x_2d)
    _layernorm_f16_kernel[(M,)](x_2d, ln1_w, ln1_b, h1, C, BLOCK_C=BLOCK_C, num_warps=4)

    qkv = torch.addmm(b_qkv, h1, w_qkv.t())
    y = torch.empty_like(x_2d)
    BLOCK_M, BLOCK_N = 64, 64
    num_m = triton.cdiv(T, BLOCK_M)
    scale_log2e = (1.0 / math.sqrt(D)) * 1.4426950408889634
    _flash_causal_gpt_kernel[(num_m, B * n_head)](
        qkv, y, T, C, n_head, num_m, D=D, scale_log2e=scale_log2e,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4, num_stages=3,
    )
    x_mid = x_2d + torch.addmm(b_proj, y, w_proj.t())

    h2 = torch.empty_like(x_2d)
    _layernorm_f16_kernel[(M,)](x_mid, ln2_w, ln2_b, h2, C, BLOCK_C=BLOCK_C, num_warps=4)

    fc = torch.addmm(b_fc, h2, w_fc.t())
    _newgelu_f16_kernel[(triton.cdiv(fc.numel(), 1024),)](fc, fc, fc.numel(), BLOCK=1024, num_warps=4)
    out = x_mid + torch.addmm(b_mlp, fc, w_mlp.t())
    return out.view(B, T, C)
