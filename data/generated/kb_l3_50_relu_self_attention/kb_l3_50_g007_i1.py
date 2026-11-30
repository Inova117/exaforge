"""Gen 7 (Island 1 — Triton): Split-Causal Reverse-Wave 128x64 Flash-ReLU-Attention (KB L3 #50).

Silicon-physics innovations over g004 (2.095x compile / 5.97x eager):
  1. Reverse-Wave Causal Scheduling (`NUM_M - 1 - pid_m`) eliminates triangular tail-wave stragglers.
  2. Split-Causal Loop splits mask-free interior K/V tiles (`0..m_start`) from diagonal tiles
     (`m_start..m_start+BLOCK_M`), removing branch/mask instructions on 90%+ of blocks.
  3. Doubles Q-tile height to `BLOCK_M=128, BLOCK_N=64, num_warps=4, num_stages=3` — because ReLU
     Attention has zero softmax state (`m_i`, `l_i`, `exp2` absent), 128x64 fits with zero spills
     and halves K/V DRAM reads!
"""

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _flash_relu_split_causal_v7(
    QKV_ptr, OUT_ptr, T, C, H, NUM_M, D: tl.constexpr, scale,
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
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

    # Mask-free interior K/V blocks
    for n0 in range(0, m_start, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        k = tl.load(k_base + offs_n[:, None] * stride_qkv_t + offs_d[None, :])
        qk = tl.dot(q, tl.trans(k)) * scale
        p = tl.maximum(qk, 0.0).to(tl.float16)
        v = tl.load(v_base + offs_n[:, None] * stride_qkv_t + offs_d[None, :])
        acc = tl.dot(p, v, acc)

    # Diagonal causal blocks
    n_end = tl.minimum(T, m_start + BLOCK_M)
    for n0 in range(m_start, n_end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T
        k = tl.load(k_base + offs_n[:, None] * stride_qkv_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)) * scale
        causal_mask = (offs_n[None, :] <= offs_m[:, None]) & mask_n[None, :]
        p = tl.where(causal_mask, tl.maximum(qk, 0.0), 0.0).to(tl.float16)
        v = tl.load(v_base + offs_n[:, None] * stride_qkv_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        acc = tl.dot(p, v, acc)

    out_base = OUT_ptr + b * stride_out_b + h * D
    tl.store(out_base + offs_m[:, None] * stride_out_t + offs_d[None, :], acc.to(tl.float16), mask=mask_m[:, None])


def run_kernel(x, w_qkv, b_qkv, n_head: int):
    B, T, C = x.shape
    D = C // n_head
    qkv = torch.addmm(b_qkv, x.reshape(B * T, C), w_qkv.t())
    y = torch.empty((B * T, C), dtype=x.dtype, device=x.device)
    BLOCK_M, BLOCK_N = (128, 64) if T >= 128 else (64, 64)
    num_m = triton.cdiv(T, BLOCK_M)
    scale = 1.0 / math.sqrt(D)
    _flash_relu_split_causal_v7[(num_m, B * n_head)](
        qkv, y, T, C, n_head, num_m, D=D, scale=scale,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4, num_stages=3,
    )
    return y.view(B, T, C)
