"""Seed v0: Online Chunked LogSumExp Cross-Entropy (Large-Vocab LLM Training).

Eliminates materializing the massive (N, V) FP32 logits/softmax tensor by streaming
vocabulary chunks in a single DRAM pass using online FlashAttention-style max/sum
recurrence: loss_i = log(sum_v exp(l_v - m)) + m - l_{target_i}.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_online_ce_kernel(
    LOGITS_ptr,
    TARGETS_ptr,
    LOSS_ptr,
    V,
    stride_l_row,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    target = tl.load(TARGETS_ptr + row)
    row_ptr = LOGITS_ptr + row * stride_l_row

    # Target logit read directly (1 scalar load)
    target_logit = tl.load(row_ptr + target).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    offs_base = tl.arange(0, BLOCK_V)

    for v_start in range(0, V, BLOCK_V):
        cols = v_start + offs_base
        mask = cols < V
        vals = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        block_max = tl.max(vals, axis=0)
        new_m = tl.maximum(m_i, block_max)
        # Rescale previous running sum + add current chunk
        l_i = l_i * tl.exp(m_i - new_m) + tl.sum(tl.where(mask, tl.exp(vals - new_m), 0.0), axis=0)
        m_i = new_m

    loss = tl.log(l_i) + m_i - target_logit
    tl.store(LOSS_ptr + row, loss)


def run_kernel(logits, targets):
    N, V = logits.shape
    loss = torch.empty((N,), dtype=torch.float32, device=logits.device)
    BLOCK_V = 4096
    _fused_online_ce_kernel[(N,)](
        logits,
        targets,
        loss,
        V,
        logits.stride(0),
        BLOCK_V=BLOCK_V,
        num_warps=8,
    )
    return loss
