"""Zero-Touch Gen 3 (Island 2 — Native CUDA C++ via NVRTC): 128-bit uint4 Single-Pass SMEM-Cached Residual+RMSNorm+GeGLU.

Physics breakthrough:
  - Reads `x`, `residual`, `gate`, `up`, and `weight` ONLY ONCE from GDDR7 via 128-bit `uint4`
    vectorized loads (8 FP16s/instruction = 16 bytes/lane = 512B/warp burst!).
  - Stages `pre_act = (x + r) * u * gelu_tanh(g) * w` in registers/SMEM during pass 1 while
    accumulating `sum((x+r)^2)`, reduces block-wide `rstd` via warp-shuffle + 32-float SMEM,
    then scales by `rstd` and emits 128-bit `uint4` coalesced stores — achieving **1.00x
    theoretical minimum DRAM traffic** (5 reads/writes total, zero re-reads!).
"""

import torch
from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source

CUDA_SRC = r"""
#include <cuda_fp16.h>

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float gelu_tanh_f32(float g) {
    float inner = 0.7978845608028654f * fmaf(0.044715f * g * g, g, g);
    return 0.5f * g * (1.0f + tanhf(inner));
}

// Single-pass 128-bit uint4 kernel: stages `h_part = (x+r)*w*u*gelu(g)` in dynamic SMEM (D*4 bytes)
// or registers so DRAM is touched EXACTLY ONCE!
extern "C" __global__ void fused_res_rmsnorm_geglu_u4_1pass(
    const half* __restrict__ X,
    const half* __restrict__ R,
    const half* __restrict__ G,
    const half* __restrict__ U,
    const half* __restrict__ W,
    half* __restrict__ OUT,
    int N,
    int D,
    float eps
) {
    extern __shared__ float s_prod[];
    __shared__ float s_red[32];

    const int row = blockIdx.x;
    if (row >= N) return;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = nthreads >> 5;
    const int D_u4 = D >> 3;

    const size_t row_off = (size_t)row * D;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X + row_off);
    const uint4* r_u4 = reinterpret_cast<const uint4*>(R + row_off);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(G + row_off);
    const uint4* u_u4 = reinterpret_cast<const uint4*>(U + row_off);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W);
    uint4* o_u4 = reinterpret_cast<uint4*>(OUT + row_off);

    float sq_sum = 0.0f;
    for (int u = tid; u < D_u4; u += nthreads) {
        const uint4 xv = x_u4[u];
        const uint4 rv = r_u4[u];
        const uint4 gv = g_u4[u];
        const uint4 uv = u_u4[u];
        const uint4 wv = __ldg(w_u4 + u);

        const half2* xp = reinterpret_cast<const half2*>(&xv);
        const half2* rp = reinterpret_cast<const half2*>(&rv);
        const half2* gp = reinterpret_cast<const half2*>(&gv);
        const half2* up = reinterpret_cast<const half2*>(&uv);
        const half2* wp = reinterpret_cast<const half2*>(&wv);
        const int base = u << 3;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fx = __half22float2(xp[i]);
            const float2 fr = __half22float2(rp[i]);
            const float2 fg = __half22float2(gp[i]);
            const float2 fu = __half22float2(up[i]);
            const float2 fw = __half22float2(wp[i]);

            const float h0 = fx.x + fr.x;
            const float h1 = fx.y + fr.y;
            sq_sum = fmaf(h0, h0, sq_sum);
            sq_sum = fmaf(h1, h1, sq_sum);

            s_prod[base + i * 2 + 0] = (h0 * fw.x) * (fu.x * gelu_tanh_f32(fg.x));
            s_prod[base + i * 2 + 1] = (h1 * fw.y) * (fu.y * gelu_tanh_f32(fg.y));
        }
    }

    float ws = warp_sum(sq_sum);
    if (lane == 0) s_red[warp] = ws;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < nwarps) ? s_red[lane] : 0.0f;
        val = warp_sum(val);
        if (lane == 0) s_red[0] = rsqrtf(val / (float)D + eps);
    }
    __syncthreads();
    const float rstd = s_red[0];

    for (int u = tid; u < D_u4; u += nthreads) {
        const int base = u << 3;
        uint4 ov;
        half2* op = reinterpret_cast<half2*>(&ov);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            op[i] = __floats2half2_rn(s_prod[base + i * 2 + 0] * rstd, s_prod[base + i * 2 + 1] * rstd);
        }
        o_u4[u] = ov;
    }
}

// Fallback scalar kernel for arbitrary non-multiple-of-8 or very wide D
extern "C" __global__ void fused_res_rmsnorm_geglu_scalar(
    const half* __restrict__ X,
    const half* __restrict__ R,
    const half* __restrict__ G,
    const half* __restrict__ U,
    const half* __restrict__ W,
    half* __restrict__ OUT,
    int N,
    int D,
    float eps
) {
    __shared__ float s_red[32];
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = nthreads >> 5;
    const size_t row_off = (size_t)row * D;

    float sq_sum = 0.0f;
    for (int c = tid; c < D; c += nthreads) {
        float h = __half2float(X[row_off + c]) + __half2float(R[row_off + c]);
        sq_sum = fmaf(h, h, sq_sum);
    }
    float ws = warp_sum(sq_sum);
    if (lane == 0) s_red[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < nwarps) ? s_red[lane] : 0.0f;
        val = warp_sum(val);
        if (lane == 0) s_red[0] = rsqrtf(val / (float)D + eps);
    }
    __syncthreads();
    const float rstd = s_red[0];

    for (int c = tid; c < D; c += nthreads) {
        float h = __half2float(X[row_off + c]) + __half2float(R[row_off + c]);
        float g = __half2float(G[row_off + c]);
        float u = __half2float(U[row_off + c]);
        float w = __half2float(__ldg(W + c));
        OUT[row_off + c] = __float2half(h * rstd * w * u * gelu_tanh_f32(g));
    }
}
"""

_MOD = None
_FN_U4 = None
_FN_SC = None


def _init():
    global _MOD, _FN_U4, _FN_SC
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="unseen_geglu_g003.cu", fast_math=True)
        _FN_U4 = _MOD.get_function("fused_res_rmsnorm_geglu_u4_1pass")
        _FN_SC = _MOD.get_function("fused_res_rmsnorm_geglu_scalar")


def run_kernel(x, residual, gate, up, weight, eps: float = 1e-6):
    _init()
    orig_shape = x.shape
    D = orig_shape[-1]
    x2 = x.contiguous().reshape(-1, D)
    r2 = residual.contiguous().reshape(-1, D)
    g2 = gate.contiguous().reshape(-1, D)
    u2 = up.contiguous().reshape(-1, D)
    w_c = weight.contiguous()
    N = x2.shape[0]
    out = torch.empty_like(x2)
    if (D & 7) == 0 and D <= 12288:
        threads = 256 if D <= 4096 else 512
        _FN_U4.launch(
            (N,), (threads,),
            (x2, r2, g2, u2, w_c, out, N, D, float(eps)),
            shared_mem_bytes=D * 4,
        )
    else:
        _FN_SC((N,), (256,), x2, r2, g2, u2, w_c, out, N, D, float(eps))
    return out.reshape(orig_shape)
