"""Gen 4 (Island 1 — Triton + CUDA NVRTC): D=32-Specialized 128x128 Bidirectional FlashAttention-2 + Coalesced SMEM-Buffered Fused Bias+Res+LN+Transpose (KB L3 #31).

Silicon-physics innovations over g003 (2.55x compile, 73.1% roofline):
  1. Diagnosed 60% roofline bottleneck on D=32 shapes (`C=256, NH=8`): 64x64 tiles with D=32
     underutilized Blackwell Tensor Cores and re-read K/V too frequently.
  2. Doubles tile size to `BLOCK_M=128, BLOCK_N=128` for `D <= 32` (fits comfortably in SRAM at
     D=32, cutting K/V DRAM reads 2x and saturating Tensor Cores!), while keeping `64x64` for D=64.
  3. Retains g003's coalesced 512-thread SMEM-buffered Fused Bias+Res+LN+Transpose epilogue.
"""

import math
import torch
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

extern "C" __global__ void transpose_bcs_to_bsc(
    const half* __restrict__ IN, half* __restrict__ OUT, int B, int C, int S
) {
    __shared__ half tile[32][33];
    const int b = blockIdx.z;
    const int c0 = blockIdx.y * 32;
    const int s0 = blockIdx.x * 32;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    if (c0 + ty < C && s0 + tx < S) tile[ty][tx] = IN[((size_t)b * C + (c0 + ty)) * S + (s0 + tx)];
    __syncthreads();
    if (s0 + ty < S && c0 + tx < C) OUT[((size_t)b * S + (s0 + ty)) * C + (c0 + tx)] = tile[tx][ty];
}

extern "C" __global__ void fused_bias_res_ln_coalesced_bcs(
    const half* __restrict__ PROJ_MM,
    const half* __restrict__ B_PROJ,
    const half* __restrict__ XS,
    const half* __restrict__ LN_W,
    const half* __restrict__ LN_B,
    half* __restrict__ OUT_BCS,
    int B,
    int S,
    int C
) {
    __shared__ half s_out[16][513];
    const int b = blockIdx.y;
    const int s_base = blockIdx.x * 16;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s = s_base + warp_id;
    if (s < S) {
        const int row = b * S + s;
        const int C_u4 = C >> 3;
        const uint4* p_row = reinterpret_cast<const uint4*>(PROJ_MM + (size_t)row * C);
        const uint4* x_row = reinterpret_cast<const uint4*>(XS + (size_t)row * C);
        const uint4* bp_u4 = reinterpret_cast<const uint4*>(B_PROJ);
        const uint4* w_u4 = reinterpret_cast<const uint4*>(LN_W);
        const uint4* lb_u4 = reinterpret_cast<const uint4*>(LN_B);

        float reg[16];
        float sum = 0.0f;
        int cnt = 0;
        for (int u = lane; u < C_u4; u += 32) {
            const uint4 pv = p_row[u];
            const uint4 xv = x_row[u];
            const uint4 bv = __ldg(bp_u4 + u);
            const half2* pp = reinterpret_cast<const half2*>(&pv);
            const half2* xp = reinterpret_cast<const half2*>(&xv);
            const half2* bp = reinterpret_cast<const half2*>(&bv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 fp = __half22float2(pp[i]);
                const float2 fx = __half22float2(xp[i]);
                const float2 fb = __half22float2(bp[i]);
                const float v0 = (fp.x + fb.x) + fx.x;
                const float v1 = (fp.y + fb.y) + fx.y;
                reg[cnt * 8 + i * 2 + 0] = v0;
                reg[cnt * 8 + i * 2 + 1] = v1;
                sum += v0 + v1;
            }
            cnt++;
        }
        const float mean = warp_sum(sum) / (float)C;

        float sq = 0.0f;
        for (int k = 0; k < cnt * 8; ++k) {
            float d = reg[k] - mean;
            reg[k] = d;
            sq = fmaf(d, d, sq);
        }
        const float rstd = rsqrtf(warp_sum(sq) / (float)C + 1e-5f);

        int c = 0;
        for (int u = lane; u < C_u4; u += 32) {
            const uint4 wv = __ldg(w_u4 + u);
            const uint4 lbv = __ldg(lb_u4 + u);
            const half2* wp = reinterpret_cast<const half2*>(&wv);
            const half2* lbp = reinterpret_cast<const half2*>(&lbv);
            const int c_base = u << 3;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 fw = __half22float2(wp[i]);
                const float2 flb = __half22float2(lbp[i]);
                s_out[warp_id][c_base + i * 2 + 0] = __float2half(fmaf(reg[c * 8 + i * 2 + 0] * rstd, fw.x, flb.x));
                s_out[warp_id][c_base + i * 2 + 1] = __float2half(fmaf(reg[c * 8 + i * 2 + 1] * rstd, fw.y, flb.y));
            }
            c++;
        }
    }
    __syncthreads();

    const int tid = threadIdx.x;
    const int s_off = tid & 15;
    const int c_step = tid >> 4;
    const int s_glob = s_base + s_off;
    if (s_glob < S) {
        half* out_b = OUT_BCS + (size_t)b * C * S;
        for (int ch = c_step; ch < C; ch += 32) {
            out_b[(size_t)ch * S + s_glob] = s_out[s_off][ch];
        }
    }
}
"""

_MOD = None
_FNS = {}


def _get_fn(name: str):
    global _MOD
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l3_31_g004.cu", fast_math=True)
    if name not in _FNS:
        _FNS[name] = _MOD.get_function(name)
    return _FNS[name]


@triton.jit
def _flash_bidir_attn_v4(
    QKV_ptr, OUT_ptr, S, C, NH, D: tl.constexpr, scale_log2e,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // NH
    h = pid_bh % NH

    stride_qkv_b = S * 3 * C
    stride_qkv_s = 3 * C
    stride_out_b = S * C
    stride_out_s = C

    q_base = QKV_ptr + b * stride_qkv_b + h * D
    k_base = QKV_ptr + b * stride_qkv_b + C + h * D
    v_base = QKV_ptr + b * stride_qkv_b + 2 * C + h * D

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < S

    q = tl.load(q_base + offs_m[:, None] * stride_qkv_s + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

    full_s = (S // BLOCK_N) * BLOCK_N
    for n0 in range(0, full_s, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        k = tl.load(k_base + offs_n[:, None] * stride_qkv_s + offs_d[None, :])
        qk = tl.dot(q, tl.trans(k)).to(tl.float16).to(tl.float32) * scale_log2e
        m_blk = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(v_base + offs_n[:, None] * stride_qkv_s + offs_d[None, :])
        acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_new

    if full_s < S:
        offs_n = full_s + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S
        k = tl.load(k_base + offs_n[:, None] * stride_qkv_s + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)).to(tl.float16).to(tl.float32) * scale_log2e
        qk = tl.where(mask_n[None, :], qk, -float("inf"))
        m_blk = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(v_base + offs_n[:, None] * stride_qkv_s + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_new

    out = acc / l_i[:, None]
    out_base = OUT_ptr + b * stride_out_b + h * D
    tl.store(out_base + offs_m[:, None] * stride_out_s + offs_d[None, :], out.to(tl.float16), mask=mask_m[:, None])


def run_kernel(x, w_qkv, b_qkv, w_proj, b_proj, ln_w, ln_b, num_heads: int):
    x_c = x.contiguous()
    B, C, H, W = x_c.shape
    S = H * W
    D = C // num_heads

    xs = torch.empty((B * S, C), dtype=x_c.dtype, device=x_c.device)
    _get_fn("transpose_bcs_to_bsc")(
        ((S + 31) // 32, (C + 31) // 32, B), (32, 32, 1), x_c, xs, B, C, S
    )

    qkv = torch.addmm(b_qkv, xs, w_qkv.t())
    y = torch.empty_like(xs)
    if D <= 32 and S >= 256:
        BLOCK_M, BLOCK_N, nw, ns = 128, 128, 4, 3
    else:
        BLOCK_M, BLOCK_N, nw, ns = 64, 64, 4, 3
    scale_log2e = (1.0 / math.sqrt(D)) * 1.4426950408889634
    _flash_bidir_attn_v4[(triton.cdiv(S, BLOCK_M), B * num_heads)](
        qkv, y, S, C, num_heads, D=D, scale_log2e=scale_log2e,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=nw, num_stages=ns,
    )

    proj_mm = torch.matmul(y, w_proj.t())
    out = torch.empty((B, C, H, W), dtype=x_c.dtype, device=x_c.device)
    if (C & 7) == 0 and C <= 512:
        _get_fn("fused_bias_res_ln_coalesced_bcs")(
            ((S + 15) // 16, B), (512,),
            proj_mm, b_proj.contiguous(), xs, ln_w.contiguous(), ln_b.contiguous(), out, B, S, C
        )
    else:
        import torch.nn.functional as F
        o_sc = F.layer_norm((proj_mm + b_proj + xs).float(), (C,), ln_w.float(), ln_b.float(), eps=1e-5).to(x_c.dtype)
        out = o_sc.view(B, S, C).permute(0, 2, 1).contiguous().view(B, C, H, W)
    return out
