"""Gen 5 (Island 2 — Hybrid CUDA NVRTC uint4 Fused Block Epilogues + Triton Split-Causal FlashAttention-2): KB L3 #44.

Silicon-physics innovations over g001 (3.92x eager / 1.53x compile):
  - Retains g001's exact winning Split-Causal Reverse-Wave FlashAttention-2 (`64x64, nw=4, ns=3`).
  - Replaces ALL 6 surrounding memory-bound ops with 4 ultra-fast 128-bit `uint4` CUDA NVRTC kernels:
      1. `ln_u4`: 1-warp/row register-cached LayerNorm1 (`C <= 1024`, zero SMEM).
      2. `fused_bias_res_ln_u4`: fuses `x_mid = x_2d + proj_mm + b_proj` AND `h2 = LN2(x_mid)` in
         ONE single `uint4` pass (eliminating 2 full `(B*T, C)` DRAM round-trips!).
      3. `fused_bias_newgelu_inplace_u4`: in-place L2-hot `fc = NewGELU(fc + b_fc)` with hardware `tanhf`.
      4. `fused_bias_res_inplace_u4`: in-place L2-hot `mlp_mm = mlp_mm + b_mlp + x_mid`.
"""

import math
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source

CUDA_SRC = r"""
#include <cuda_fp16.h>

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// 1 warp per row, 4 warps = 128 threads/CTA -> 4 rows/CTA. Supports C multiple of 8, C <= 1024.
extern "C" __global__ void ln_u4(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const half* __restrict__ B,
    half* __restrict__ OUT,
    int M,
    int C
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x << 2) + warp;
    if (row >= M) return;

    const int C_u4 = C >> 3;
    const uint4* x_row = reinterpret_cast<const uint4*>(X + (size_t)row * C);
    uint4* o_row = reinterpret_cast<uint4*>(OUT + (size_t)row * C);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W);
    const uint4* b_u4 = reinterpret_cast<const uint4*>(B);

    float reg[32];
    float sum = 0.0f;
    int cnt = 0;
    for (int u = lane; u < C_u4; u += 32) {
        const uint4 xv = x_row[u];
        const half2* xp = reinterpret_cast<const half2*>(&xv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fx = __half22float2(xp[i]);
            reg[cnt * 8 + i * 2 + 0] = fx.x;
            reg[cnt * 8 + i * 2 + 1] = fx.y;
            sum += fx.x + fx.y;
        }
        cnt++;
    }
    const float mean = warp_sum(sum) / (float)C;

    float sq = 0.0f;
    for (int k = 0; k < cnt * 8; ++k) {
        const float d = reg[k] - mean;
        reg[k] = d;
        sq = fmaf(d, d, sq);
    }
    const float rstd = rsqrtf(warp_sum(sq) / (float)C + 1e-5f);

    int c = 0;
    for (int u = lane; u < C_u4; u += 32) {
        const uint4 wv = __ldg(w_u4 + u);
        const uint4 bv = __ldg(b_u4 + u);
        const half2* wp = reinterpret_cast<const half2*>(&wv);
        const half2* bp = reinterpret_cast<const half2*>(&bv);
        uint4 ov;
        half2* op = reinterpret_cast<half2*>(&ov);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fw = __half22float2(wp[i]);
            const float2 fb = __half22float2(bp[i]);
            op[i] = __floats2half2_rn(
                fmaf(reg[c * 8 + i * 2 + 0] * rstd, fw.x, fb.x),
                fmaf(reg[c * 8 + i * 2 + 1] * rstd, fw.y, fb.y)
            );
        }
        o_row[u] = ov;
        c++;
    }
}

// Single-pass: X_MID = X + PROJ_MM + B_PROJ, and H2 = LN2(X_MID)
extern "C" __global__ void fused_bias_res_ln_u4(
    const half* __restrict__ X,
    const half* __restrict__ PROJ_MM,
    const half* __restrict__ B_PROJ,
    const half* __restrict__ LN_W,
    const half* __restrict__ LN_B,
    half* __restrict__ X_MID,
    half* __restrict__ H2,
    int M,
    int C
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x << 2) + warp;
    if (row >= M) return;

    const int C_u4 = C >> 3;
    const uint4* x_row = reinterpret_cast<const uint4*>(X + (size_t)row * C);
    const uint4* p_row = reinterpret_cast<const uint4*>(PROJ_MM + (size_t)row * C);
    uint4* xm_row = reinterpret_cast<uint4*>(X_MID + (size_t)row * C);
    uint4* h2_row = reinterpret_cast<uint4*>(H2 + (size_t)row * C);
    const uint4* bp_u4 = reinterpret_cast<const uint4*>(B_PROJ);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(LN_W);
    const uint4* b_u4 = reinterpret_cast<const uint4*>(LN_B);

    float reg[32];
    float sum = 0.0f;
    int cnt = 0;
    for (int u = lane; u < C_u4; u += 32) {
        const uint4 xv = x_row[u];
        const uint4 pv = p_row[u];
        const uint4 bv = __ldg(bp_u4 + u);
        const half2* xp = reinterpret_cast<const half2*>(&xv);
        const half2* pp = reinterpret_cast<const half2*>(&pv);
        const half2* bp = reinterpret_cast<const half2*>(&bv);
        uint4 xmv;
        half2* xmp = reinterpret_cast<half2*>(&xmv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fx = __half22float2(xp[i]);
            const float2 fp = __half22float2(pp[i]);
            const float2 fb = __half22float2(bp[i]);
            const float m0 = fx.x + (fp.x + fb.x);
            const float m1 = fx.y + (fp.y + fb.y);
            xmp[i] = __floats2half2_rn(m0, m1);
            reg[cnt * 8 + i * 2 + 0] = m0;
            reg[cnt * 8 + i * 2 + 1] = m1;
            sum += m0 + m1;
        }
        xm_row[u] = xmv;
        cnt++;
    }
    const float mean = warp_sum(sum) / (float)C;

    float sq = 0.0f;
    for (int k = 0; k < cnt * 8; ++k) {
        const float d = reg[k] - mean;
        reg[k] = d;
        sq = fmaf(d, d, sq);
    }
    const float rstd = rsqrtf(warp_sum(sq) / (float)C + 1e-5f);

    int c = 0;
    for (int u = lane; u < C_u4; u += 32) {
        const uint4 wv = __ldg(w_u4 + u);
        const uint4 bv = __ldg(b_u4 + u);
        const half2* wp = reinterpret_cast<const half2*>(&wv);
        const half2* bp = reinterpret_cast<const half2*>(&bv);
        uint4 ov;
        half2* op = reinterpret_cast<half2*>(&ov);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fw = __half22float2(wp[i]);
            const float2 fb = __half22float2(bp[i]);
            op[i] = __floats2half2_rn(
                fmaf(reg[c * 8 + i * 2 + 0] * rstd, fw.x, fb.x),
                fmaf(reg[c * 8 + i * 2 + 1] * rstd, fw.y, fb.y)
            );
        }
        h2_row[u] = ov;
        c++;
    }
}

extern "C" __global__ void fused_bias_newgelu_inplace_u4(
    half* __restrict__ FC,
    const half* __restrict__ B_FC,
    int M,
    int N_u4
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N_u4;
    if (idx >= total) return;
    const int col_u4 = idx % N_u4;
    uint4* fc_u4 = reinterpret_cast<uint4*>(FC);
    const uint4* b_u4 = reinterpret_cast<const uint4*>(B_FC);

    uint4 fv = fc_u4[idx];
    const uint4 bv = __ldg(b_u4 + col_u4);
    half2* fp = reinterpret_cast<half2*>(&fv);
    const half2* bp = reinterpret_cast<const half2*>(&bv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 ff = __half22float2(fp[i]);
        const float2 fb = __half22float2(bp[i]);
        const float x0 = ff.x + fb.x;
        const float x1 = ff.y + fb.y;
        const float g0 = 0.5f * x0 * (1.0f + tanhf(0.7978845608028654f * (x0 + 0.044715f * x0 * x0 * x0)));
        const float g1 = 0.5f * x1 * (1.0f + tanhf(0.7978845608028654f * (x1 + 0.044715f * x1 * x1 * x1)));
        fp[i] = __floats2half2_rn(g0, g1);
    }
    fc_u4[idx] = fv;
}

extern "C" __global__ void fused_bias_res_inplace_u4(
    half* __restrict__ MLP_MM,
    const half* __restrict__ B_MLP,
    const half* __restrict__ X_MID,
    int M,
    int C_u4
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * C_u4;
    if (idx >= total) return;
    const int col_u4 = idx % C_u4;
    uint4* m_u4 = reinterpret_cast<uint4*>(MLP_MM);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X_MID);
    const uint4* b_u4 = reinterpret_cast<const uint4*>(B_MLP);

    uint4 mv = m_u4[idx];
    const uint4 xv = x_u4[idx];
    const uint4 bv = __ldg(b_u4 + col_u4);
    half2* mp = reinterpret_cast<half2*>(&mv);
    const half2* xp = reinterpret_cast<const half2*>(&xv);
    const half2* bp = reinterpret_cast<const half2*>(&bv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fm = __half22float2(mp[i]);
        const float2 fx = __half22float2(xp[i]);
        const float2 fb = __half22float2(bp[i]);
        mp[i] = __floats2half2_rn(fx.x + fm.x + fb.x, fx.y + fm.y + fb.y);
    }
    m_u4[idx] = mv;
}
"""

_MOD = None
_FNS = {}


def _get_fn(name: str):
    global _MOD
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l3_44_g005.cu", fast_math=True)
    if name not in _FNS:
        _FNS[name] = _MOD.get_function(name)
    return _FNS[name]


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

    if (C & 7) == 0 and C <= 1024 and (w_fc.shape[0] & 7) == 0:
        h1 = torch.empty_like(x_2d)
        _get_fn("ln_u4")(((M + 3) // 4,), (128,), x_2d, ln1_w.contiguous(), ln1_b.contiguous(), h1, M, C)

        qkv = torch.addmm(b_qkv, h1, w_qkv.t())
        y = torch.empty_like(x_2d)
        BLOCK_M, BLOCK_N = 64, 64
        num_m = triton.cdiv(T, BLOCK_M)
        scale_log2e = (1.0 / math.sqrt(D)) * 1.4426950408889634
        _flash_causal_gpt_kernel[(num_m, B * n_head)](
            qkv, y, T, C, n_head, num_m, D=D, scale_log2e=scale_log2e,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4, num_stages=3,
        )

        proj_mm = torch.matmul(y, w_proj.t())
        x_mid = torch.empty_like(x_2d)
        h2 = torch.empty_like(x_2d)
        _get_fn("fused_bias_res_ln_u4")(
            ((M + 3) // 4,), (128,),
            x_2d, proj_mm, b_proj.contiguous(), ln2_w.contiguous(), ln2_b.contiguous(), x_mid, h2, M, C
        )

        fc = torch.matmul(h2, w_fc.t())
        fc_n_u4 = fc.shape[1] >> 3
        total_fc = M * fc_n_u4
        _get_fn("fused_bias_newgelu_inplace_u4")(
            ((total_fc + 255) // 256,), (256,), fc, b_fc.contiguous(), M, fc_n_u4
        )

        mlp_mm = torch.matmul(fc, w_mlp.t())
        c_u4 = C >> 3
        total_c = M * c_u4
        _get_fn("fused_bias_res_inplace_u4")(
            ((total_c + 255) // 256,), (256,), mlp_mm, b_mlp.contiguous(), x_mid, M, c_u4
        )
        return mlp_mm.view(B, T, C)

    # Generic OOD fallback for arbitrary C
    h1 = F.layer_norm(x_2d.float(), (C,), ln1_w.float(), ln1_b.float(), eps=1e-5).to(x.dtype)
    qkv = torch.addmm(b_qkv, h1, w_qkv.t())
    y = torch.empty_like(x_2d)
    num_m = triton.cdiv(T, 64)
    scale_log2e = (1.0 / math.sqrt(D)) * 1.4426950408889634
    _flash_causal_gpt_kernel[(num_m, B * n_head)](
        qkv, y, T, C, n_head, num_m, D=D, scale_log2e=scale_log2e,
        BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=3,
    )
    x_mid = x_2d + torch.addmm(b_proj, y, w_proj.t())
    h2 = F.layer_norm(x_mid.float(), (C,), ln2_w.float(), ln2_b.float(), eps=1e-5).to(x.dtype)
    fc = torch.addmm(b_fc, h2, w_fc.t()).float()
    fc = (0.5 * fc * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (fc + 0.044715 * fc * fc * fc)))).to(x.dtype)
    out = x_mid + torch.addmm(b_mlp, fc, w_mlp.t())
    return out.view(B, T, C)
