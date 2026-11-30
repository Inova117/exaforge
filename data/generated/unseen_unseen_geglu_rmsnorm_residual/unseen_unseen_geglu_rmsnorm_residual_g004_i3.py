"""Zero-Touch Gen 4 (Island 3 — Native CUDA C++ via NVRTC): Zero-SMEM Register-Cached 128-bit uint4 Single-Pass Residual+RMSNorm+GeGLU.

Refines Gen 3:
  - Algebraic factorization `out = rstd * [(x+r) * w * u * gelu_tanh(g)]` allows each thread
    to hold its own 8-16 pre-scaled products in **registers (0 dynamic SMEM!)** rather than
    staging 16-32 KB in SMEM, unlocking maximum SM occupancy (48 warps/SM) across D=2048..8192!
  - Uses `ld.global.cs.v4.u32` streaming loads for non-reused activation tensors (`x, r, g, u`)
    so `weight` stays pinned in L1/L2 cache.
"""

import torch
from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source

CUDA_SRC = r"""
#include <cuda_fp16.h>

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float gelu_tanh_f32(float g) {
    float inner = 0.7978845608028654f * fmaf(0.044715f * g * g, g, g);
    return 0.5f * g * (1.0f + tanhf(inner));
}

// Zero-SMEM register-cached single-pass kernel: up to 4 uint4/thread (= 32 elems/thread)
// With 256 threads -> handles D <= 8192 with ZERO dynamic SMEM!
extern "C" __global__ void fused_res_rmsnorm_geglu_reg_u4(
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
    const int D_u4 = D >> 3;

    const size_t row_off = (size_t)row * D;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X + row_off);
    const uint4* r_u4 = reinterpret_cast<const uint4*>(R + row_off);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(G + row_off);
    const uint4* u_u4 = reinterpret_cast<const uint4*>(U + row_off);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W);
    uint4* o_u4 = reinterpret_cast<uint4*>(OUT + row_off);

    float reg[32];
    float sq_sum = 0.0f;
    int cnt = 0;

    for (int u = tid; u < D_u4; u += nthreads) {
        const uint4 xv = ld_cs_u4(x_u4 + u);
        const uint4 rv = ld_cs_u4(r_u4 + u);
        const uint4 gv = ld_cs_u4(g_u4 + u);
        const uint4 uv = ld_cs_u4(u_u4 + u);
        const uint4 wv = __ldg(w_u4 + u);

        const half2* xp = reinterpret_cast<const half2*>(&xv);
        const half2* rp = reinterpret_cast<const half2*>(&rv);
        const half2* gp = reinterpret_cast<const half2*>(&gv);
        const half2* up = reinterpret_cast<const half2*>(&uv);
        const half2* wp = reinterpret_cast<const half2*>(&wv);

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

            reg[cnt * 8 + i * 2 + 0] = (h0 * fw.x) * (fu.x * gelu_tanh_f32(fg.x));
            reg[cnt * 8 + i * 2 + 1] = (h1 * fw.y) * (fu.y * gelu_tanh_f32(fg.y));
        }
        cnt++;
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

    int c = 0;
    for (int u = tid; u < D_u4; u += nthreads) {
        uint4 ov;
        half2* op = reinterpret_cast<half2*>(&ov);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            op[i] = __floats2half2_rn(
                reg[c * 8 + i * 2 + 0] * rstd,
                reg[c * 8 + i * 2 + 1] * rstd
            );
        }
        o_u4[u] = ov;
        c++;
    }
}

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
_FN_REG = None
_FN_SC = None


def _init():
    global _MOD, _FN_REG, _FN_SC
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="unseen_geglu_g004.cu", fast_math=True)
        _FN_REG = _MOD.get_function("fused_res_rmsnorm_geglu_reg_u4")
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
    threads = 256 if D <= 8192 else 512
    if (D & 7) == 0 and D <= threads * 32:
        _FN_REG((N,), (threads,), x2, r2, g2, u2, w_c, out, N, D, float(eps))
    else:
        _FN_SC((N,), (256,), x2, r2, g2, u2, w_c, out, N, D, float(eps))
    return out.reshape(orig_shape)
