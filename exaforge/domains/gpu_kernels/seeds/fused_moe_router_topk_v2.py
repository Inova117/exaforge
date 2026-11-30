"""Gen 2 Evolution: 2D Multi-Row Tiled, Register-Only MoE Router.

Mathematical + Hardware Discovery:
  1. Algebraic Partition-Function Cancellation:
     softmax(l)_i / sum_{j in TopK} softmax(l)_j == softmax(TopK(l))_i.
     Eliminates all E full-row exponentials and global Z reduction!
  2. Zero global-memory readback: accumulates top-K values & indices directly in
     (BLOCK_T, 8) registers, normalizes once in registers, and issues ONE coalesced
     vector store per output tensor.
  3. 2D BLOCK_T tiling saturates Blackwell warps and amortizes launch overhead.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_moe_router_v2_kernel(
    LOGITS_ptr,
    WEIGHTS_ptr,
    IDX_ptr,
    T,
    E,
    stride_l_row,
    stride_w_row,
    stride_i_row,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    row_mask = rows < T
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < E
    mask = row_mask[:, None] & col_mask[None, :]

    logits = tl.load(
        LOGITS_ptr + rows[:, None] * stride_l_row + cols[None, :],
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)

    working = tl.where(mask, logits, -float("inf"))
    k_offs = tl.arange(0, BLOCK_K)

    # First argmax gives global max0 for exact numerical stability
    max0, idx0 = tl.max(working, axis=1, return_indices=True)
    working = tl.where(cols[None, :] == idx0[:, None], -float("inf"), working)

    # Accumulate unnormalized exp(l_k - max0) and indices purely in registers
    exp_buf = tl.where(k_offs[None, :] == 0, 1.0, 0.0).to(tl.float32)
    idx_buf = tl.where(k_offs[None, :] == 0, idx0[:, None].to(tl.int32), 0)
    sum_exp = tl.full((BLOCK_T,), 1.0, dtype=tl.float32)

    for k_idx in tl.static_range(1, K):
        val, idx = tl.max(working, axis=1, return_indices=True)
        e_val = tl.exp(val - max0)
        sum_exp += e_val
        is_k = k_offs[None, :] == k_idx
        exp_buf = tl.where(is_k, e_val[:, None], exp_buf)
        idx_buf = tl.where(is_k, idx[:, None].to(tl.int32), idx_buf)
        working = tl.where(cols[None, :] == idx[:, None], -float("inf"), working)

    norm_w = (exp_buf / (sum_exp[:, None] + 1e-9)).to(tl.float16)

    out_mask = row_mask[:, None] & (k_offs[None, :] < K)
    tl.store(
        WEIGHTS_ptr + rows[:, None] * stride_w_row + k_offs[None, :],
        norm_w,
        mask=out_mask,
    )
    tl.store(
        IDX_ptr + rows[:, None] * stride_i_row + k_offs[None, :],
        idx_buf,
        mask=out_mask,
    )


def run_kernel(logits, k: int):
    T, E = logits.shape
    weights = torch.empty((T, k), dtype=torch.float16, device=logits.device)
    indices = torch.empty((T, k), dtype=torch.int32, device=logits.device)
    BLOCK_E = max(32, triton.next_power_of_2(E))
    BLOCK_K = max(4, triton.next_power_of_2(k))
    BLOCK_T = 16 if BLOCK_E <= 64 else (8 if BLOCK_E <= 128 else 4)
    grid = (triton.cdiv(T, BLOCK_T),)
    _fused_moe_router_v2_kernel[grid](
        logits,
        weights,
        indices,
        T,
        E,
        logits.stride(0),
        weights.stride(0),
        indices.stride(0),
        K=k,
        BLOCK_T=BLOCK_T,
        BLOCK_E=BLOCK_E,
        BLOCK_K=BLOCK_K,
        num_warps=4,
    )
    return weights, indices
