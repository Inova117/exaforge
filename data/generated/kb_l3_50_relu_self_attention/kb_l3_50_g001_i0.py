"""Gen 1 (Island 0 — Triton): Custom Zero-Copy Tiled Flash-ReLU-Attention for KernelBench L3 #50.

Standard PyTorch SDPA / FlashAttention cannot execute non-softmax ReLU attention,
forcing `torch.compile` to materialize the full O(T^2) (B, H, T, T) matrix (up to 201MB).
Our custom tiled Triton Flash-ReLU-Attention computes `ReLU(Q K^T / sqrt(d)) @ V`
entirely in SRAM/registers with ZERO O(T^2) DRAM materialization and zero QKV copies!
"""

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _flash_relu_attn_v1(
    QKV_ptr,
    OUT_ptr,
    T,
    C,
    H,
    D: tl.constexpr,
    scale,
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
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

    n_end = tl.minimum(T, (pid_m + 1) * BLOCK_M)
    for n0 in range(0, n_end, BLOCK_N):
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
    BLOCK_M, BLOCK_N = 64, 64
    scale = 1.0 / math.sqrt(D)
    _flash_relu_attn_v1[(triton.cdiv(T, BLOCK_M), B * n_head)](
        qkv, y, T, C, n_head, D=D, scale=scale,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4, num_stages=2,
    )
    return y.view(B, T, C)
