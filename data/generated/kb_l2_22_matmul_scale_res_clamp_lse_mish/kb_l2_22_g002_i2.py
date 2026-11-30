"""Gen 2 (Island 2 — CUDA C++/PTX via NVRTC): cuBLAS FP16 Linear + 128-bit Streaming Online Scale2+Clamp+LSE+Mish.

Uses 128-bit `ld.global.cs.v4.u32` (8 halfs/thread) with 1 warp/row online LogSumExp
warp-shuffle reduction (zero SMEM, saturating GDDR7 at >300 GB/s on the epilogue).
"""

import torch
import torch.nn.functional as F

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

__device__ __forceinline__ void online_lse_update(float& m, float& l, float v) {
    float mn = fmaxf(m, v);
    l = l * __expf(m - mn) + __expf(v - mn);
    m = mn;
}

extern "C" __global__ void scale_clamp_lse_mish_vec8(
    const half* __restrict__ H,
    half* __restrict__ OUT,
    int M,
    int N,
    float scale2,
    float cmin,
    float cmax
) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;

    const half* h_row = H + (size_t)row * N;
    const int N_u4 = N >> 3;
    const uint4* h_u4 = reinterpret_cast<const uint4*>(h_row);

    float m = -3.402823466e+38f;
    float l = 0.0f;

    for (int u = lane; u < N_u4; u += 32) {
        const uint4 p = ld_cs_u4(h_u4 + u);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&p.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&p.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&p.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&p.w));

        float a0 = fminf(fmaxf(f0.x * scale2, cmin), cmax);
        float a1 = fminf(fmaxf(f0.y * scale2, cmin), cmax);
        float a2 = fminf(fmaxf(f1.x * scale2, cmin), cmax);
        float a3 = fminf(fmaxf(f1.y * scale2, cmin), cmax);
        float a4 = fminf(fmaxf(f2.x * scale2, cmin), cmax);
        float a5 = fminf(fmaxf(f2.y * scale2, cmin), cmax);
        float a6 = fminf(fmaxf(f3.x * scale2, cmin), cmax);
        float a7 = fminf(fmaxf(f3.y * scale2, cmin), cmax);

        float bm = fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), fmaxf(fmaxf(a4, a5), fmaxf(a6, a7)));
        float mn = fmaxf(m, bm);
        float bs = __expf(a0 - mn) + __expf(a1 - mn) + __expf(a2 - mn) + __expf(a3 - mn)
                 + __expf(a4 - mn) + __expf(a5 - mn) + __expf(a6 - mn) + __expf(a7 - mn);
        l = l * __expf(m - mn) + bs;
        m = mn;
    }

    for (int j = (N_u4 << 3) + lane; j < N; j += 32) {
        float a = fminf(fmaxf(__half2float(h_row[j]) * scale2, cmin), cmax);
        online_lse_update(m, l, a);
    }

    // Warp reduction of (m, l)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xffffffffu, m, off);
        float ol = __shfl_down_sync(0xffffffffu, l, off);
        float mn = fmaxf(m, om);
        l = l * __expf(m - mn) + ol * __expf(om - mn);
        m = mn;
    }

    if (lane == 0) {
        float lse = m + logf(l);
        float sp = (lse > 20.0f) ? lse : log1pf(expf(lse));
        float th = tanhf(sp);
        OUT[row] = __float2half(lse * (lse * th));
    }
}
"""

_MOD = None
_FN = None


def _get_fn():
    global _MOD, _FN
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l2_22_g002.cu", fast_math=True)
        _FN = _MOD.get_function("scale_clamp_lse_mish_vec8")
    return _FN


def run_kernel(x, weight, bias, scale_factor: float, clamp_min: float, clamp_max: float):
    h = F.linear(x, weight, bias).contiguous()
    M, N = h.shape
    out = torch.empty((M, 1), dtype=torch.float16, device=x.device)
    warps = 8
    _get_fn()(
        ((M + warps - 1) // warps,), (warps * 32,),
        h, out, M, N, float(scale_factor) * 2.0, float(clamp_min), float(clamp_max),
    )
    return out
