"""Seed v0: Single-kernel Triton Fused MoE Softmax + Iterative Top-K + Renormalize."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_moe_router_kernel(
    LOGITS_ptr,
    WEIGHTS_ptr,
    IDX_ptr,
    stride_l_row,
    stride_w_row,
    stride_i_row,
    E,
    K: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E

    logits = tl.load(LOGITS_ptr + row * stride_l_row + offs, mask=mask, other=-float("inf")).to(tl.float32)
    max_val = tl.max(logits, axis=0)
    exp_val = tl.exp(logits - max_val)
    exp_val = tl.where(mask, exp_val, 0.0)
    sum_exp = tl.sum(exp_val, axis=0)
    probs = exp_val / sum_exp

    # Iterative register-only argmax for small K (4..8): avoids full sort overhead
    working = tl.where(mask, probs, -1.0)
    topk_sum = tl.zeros((), dtype=tl.float32)

    # First pass: select top-K values and indices into output buffer (unnormalized)
    # Then renormalize in second tiny pass or accumulate sum
    # Store unnormalized top-K directly into global? Better: compute sum first, or store & scale.
    # Let's store raw probs in WEIGHTS_ptr, accumulate topk_sum, then normalize!
    w_row_ptr = WEIGHTS_ptr + row * stride_w_row
    i_row_ptr = IDX_ptr + row * stride_i_row

    for k_idx in tl.static_range(K):
        val, idx = tl.max(working, axis=0, return_indices=True)
        topk_sum += val
        tl.store(w_row_ptr + k_idx, val)
        tl.store(i_row_ptr + k_idx, idx.to(tl.int32))
        working = tl.where(offs == idx, -1.0, working)

    inv_sum = 1.0 / (topk_sum + 1e-9)
    for k_idx in tl.static_range(K):
        v = tl.load(w_row_ptr + k_idx)
        tl.store(w_row_ptr + k_idx, (v * inv_sum).to(tl.float16))


def run_kernel(logits, k: int):
    T, E = logits.shape
    weights = torch.empty((T, k), dtype=torch.float16, device=logits.device)
    indices = torch.empty((T, k), dtype=torch.int32, device=logits.device)
    BLOCK_E = max(32, triton.next_power_of_2(E))
    num_warps = 2 if BLOCK_E <= 128 else 4
    _fused_moe_router_kernel[(T,)](
        logits,
        weights,
        indices,
        logits.stride(0),
        weights.stride(0),
        indices.stride(0),
        E,
        K=k,
        BLOCK_E=BLOCK_E,
        num_warps=num_warps,
    )
    return weights, indices
