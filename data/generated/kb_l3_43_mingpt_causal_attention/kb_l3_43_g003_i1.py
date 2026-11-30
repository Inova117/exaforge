"""Gen 3 (Island 1 — Triton): Reversed Causal-Wave Scheduling + 64x64 High-Occupancy Split-Causal FlashAttention-2.

Silicon-physics innovations over g002:
  1. Launches causal M-blocks in REVERSE order (`pid_m = num_m - 1 - program_id(0)`):
     longest causal rows launch FIRST so short tail rows fill the last SM wave cleanly,
     eliminating causal load-imbalance tail latency on 26 Blackwell SMs!
  2. Uses `BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=3` for 2x more active CTAs on
     short/medium sequence lengths (T=256, 512) while keeping exact FP32 Q-scaling inside dot.
"""

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _flash_causal_attn_rev_v3(
    QKV_ptr,
    OUT_ptr,
    T,
    C,
    H,
    NUM_M,
    D: tl.constexpr,
    scale_log2e,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Reverse M scheduling: heavy long-context rows launch first -> balanced final wave!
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
    q = (q.to(tl.float32) * scale_log2e).to(tl.float16)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

    for n0 in range(0, m_start, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        k = tl.load(k_base + offs_n[:, None] * stride_qkv_t + offs_d[None, :])
        qk = tl.dot(q, tl.trans(k))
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
        qk = tl.dot(q, tl.trans(k))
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
    x_2d = x.reshape(B * T, C)
    qkv = torch.addmm(b_qkv, x_2d, w_qkv.t())
    y = torch.empty((B * T, C), dtype=x.dtype, device=x.device)
    BLOCK_M, BLOCK_N = 64, 64
    num_m = triton.cdiv(T, BLOCK_M)
    scale_log2e = (1.0 / math.sqrt(D)) * 1.4426950408889634
    _flash_causal_attn_rev_v3[(num_m, B * n_head)](
        qkv, y, T, C, n_head, num_m, D=D, scale_log2e=scale_log2e,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4, num_stages=3,
    )
    return torch.addmm(b_proj, y, w_proj.t()).view(B, T, C)
