"""Gen 1 (Island 0 — Triton): Zero-Copy Strided QKV FlashAttention-2 for MinGPT Causal Self-Attention (KB L3 #43).

Eliminates:
  1. The O(T^2) (B, H, T, T) FP32 attention matrix (up to 201MB DRAM traffic/call).
  2. All 3 Q/K/V split+transpose+contiguous copies (reads Q,K,V in-place via strides from QKV).
  3. The output transpose+contiguous copy (writes Y directly into (B, T, C) layout).
"""

import math
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _flash_causal_attn_v1(
    QKV_ptr,
    OUT_ptr,
    T,
    C,
    H,
    D: tl.constexpr,
    scale_log2e,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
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

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < T

    q = tl.load(q_base + offs_m[:, None] * stride_qkv_t + offs_d[None, :], mask=mask_m[:, None], other=0.0)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

    n_end = tl.minimum(T, (pid_m + 1) * BLOCK_M)
    for n0 in range(0, n_end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T

        k = tl.load(k_base + offs_n[:, None] * stride_qkv_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)) * scale_log2e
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


def run_kernel(x, w_qkv, b_qkv, w_proj, b_proj, n_head: int):
    B, T, C = x.shape
    D = C // n_head
    qkv = F.linear(x, w_qkv, b_qkv).contiguous()
    y = torch.empty((B, T, C), dtype=x.dtype, device=x.device)
    BLOCK_M, BLOCK_N = 64, 64
    scale_log2e = (1.0 / math.sqrt(D)) * 1.4426950408889634
    _flash_causal_attn_v1[(triton.cdiv(T, BLOCK_M), B * n_head)](
        qkv, y, T, C, n_head, D=D, scale_log2e=scale_log2e,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4, num_stages=2,
    )
    return F.linear(y, w_proj, b_proj)
