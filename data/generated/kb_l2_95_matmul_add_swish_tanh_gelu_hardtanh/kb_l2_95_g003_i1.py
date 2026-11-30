"""Gen 3 (Island 1 — Single-Kernel Fused Triton Tensor Core): GEMM + Bias + Add + Swish + Tanh + GELU + Hardtanh.

Eliminates writing AND re-reading the (M, N) intermediate matrix completely by fusing all 5
nonlinear activations directly into the Tensor Core `tl.dot` epilogue in registers!
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_gemm_act5_kernel(
    X_ptr, W_ptr, B_ptr, ADD_ptr, OUT_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    GROUP_M: tl.constexpr = 8
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(tl.cdiv(M, BLOCK_M) - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        a = tl.load(X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(W_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                    mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)

    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    addv = tl.load(ADD_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    v = acc + (bias + addv)[None, :]
    v = v * tl.sigmoid(v)
    e2 = tl.exp(-2.0 * tl.abs(v))
    t = tl.where(v >= 0.0, (1.0 - e2) / (1.0 + e2), (e2 - 1.0) / (1.0 + e2))
    g = 0.5 * t * (1.0 + tl.extra.cuda.libdevice.erf(t * 0.7071067811865475))
    y = tl.minimum(tl.maximum(g, -1.0), 1.0)

    tl.store(OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
             y.to(tl.float16), mask=mask_m[:, None] & mask_n[None, :])


def run_kernel(x, weight, bias, add_val):
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), dtype=torch.float16, device=x.device)
    BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 32
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    _fused_gemm_act5_kernel[grid](
        x, weight, bias, add_val, out,
        M, N, K,
        x.stride(0), x.stride(1),
        weight.stride(0), weight.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        num_warps=4, num_stages=3,
    )
    return out
