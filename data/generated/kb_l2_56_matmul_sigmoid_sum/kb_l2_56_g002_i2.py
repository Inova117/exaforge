"""Gen 2 (Island 2 — CUDA C++/PTX via NVRTC): cuBLAS FP16 Linear + 128-bit Streaming Sigmoid+RowSum."""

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

__device__ __forceinline__ float fast_sig(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

extern "C" __global__ void sigmoid_sum_vec8(
    const half* __restrict__ H,
    half* __restrict__ OUT,
    int M,
    int N
) {
    const int row = blockIdx.x;
    if (row >= M) return;

    __shared__ float s_warp[8];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const half* h_row = H + (size_t)row * N;
    const int N_u4 = N >> 3;
    const uint4* h_u4 = reinterpret_cast<const uint4*>(h_row);

    float acc = 0.0f;
    for (int u = tid; u < N_u4; u += blockDim.x) {
        const uint4 p = ld_cs_u4(h_u4 + u);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&p.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&p.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&p.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&p.w));
        acc += fast_sig(f0.x) + fast_sig(f0.y) + fast_sig(f1.x) + fast_sig(f1.y)
             + fast_sig(f2.x) + fast_sig(f2.y) + fast_sig(f3.x) + fast_sig(f3.y);
    }
    for (int j = (N_u4 << 3) + tid; j < N; j += blockDim.x) {
        acc += fast_sig(__half2float(h_row[j]));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) s_warp[warp_id] = acc;
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane < 8) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) OUT[row] = __float2half(v);
    }
}
"""

_MOD = None
_FN = None


def _get_fn():
    global _MOD, _FN
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l2_56_g002.cu", fast_math=True)
        _FN = _MOD.get_function("sigmoid_sum_vec8")
    return _FN


def run_kernel(x, weight, bias):
    h = F.linear(x, weight, bias).contiguous()
    M, N = h.shape
    out = torch.empty((M, 1), dtype=torch.float16, device=x.device)
    _get_fn()((M,), (256,), h, out, M, N)
    return out
