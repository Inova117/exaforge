"""Zero-Touch Gen 2 (Island 1 — Triton): Register-Light Chunked Streaming Residual+RMSNorm+GeGLU."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_res_rmsnorm_geglu_v2(
    X_ptr, R_ptr, G_ptr, U_ptr, W_ptr, OUT_ptr,
    stride_x, stride_r, stride_g, stride_u, stride_o,
    D, eps,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    sum_sq = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for c0 in range(0, D, BLOCK_D):
        cols = c0 + tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
        h = x + r
        sum_sq += tl.where(mask, h * h, 0.0)
    rstd = tl.rsqrt(tl.sum(sum_sq, axis=0) / D + eps)

    for c0 in range(0, D, BLOCK_D):
        cols = c0 + tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + row * stride_u + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        h = (x + r) * rstd * w
        inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
        gelu_g = 0.5 * g * (1.0 + tl.extra.cuda.libdevice.tanh(inner))
        out = h * u * gelu_g
        tl.store(OUT_ptr + row * stride_o + cols, out.to(tl.float16), mask=mask)


def run_kernel(x, residual, gate, up, weight, eps: float = 1e-6):
    orig_shape = x.shape
    D = orig_shape[-1]
    x2 = x.contiguous().reshape(-1, D)
    r2 = residual.contiguous().reshape(-1, D)
    g2 = gate.contiguous().reshape(-1, D)
    u2 = up.contiguous().reshape(-1, D)
    w_c = weight.contiguous()
    N = x2.shape[0]
    out = torch.empty_like(x2)
    BLOCK_D = 1024 if D >= 2048 else max(128, triton.next_power_of_2(D))
    _fused_res_rmsnorm_geglu_v2[(N,)](
        x2, r2, g2, u2, w_c, out,
        x2.stride(0), r2.stride(0), g2.stride(0), u2.stride(0), out.stride(0),
        D, float(eps), BLOCK_D=BLOCK_D, num_warps=4,
    )
    return out.reshape(orig_shape)
