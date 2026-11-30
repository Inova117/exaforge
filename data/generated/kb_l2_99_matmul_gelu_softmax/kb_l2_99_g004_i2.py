"""Gen 4 (Island 2 — CUDA C++/PTX via NVRTC): cuBLASLt F.linear + In-Place SMEM-Staged 256-Thread GELU+Softmax (KB L2 #99).

Silicon-physics innovations over g003:
  1. Uses cuBLASLt `F.linear(x, weight, bias)` (avoiding separate bias read in epilogue).
  2. Overwrites `h` strictly IN-PLACE (zero `empty_like` allocation, stays L2-hot!).
  3. 256 threads/CTA doubles resident CTAs/SM over g003's 512 threads while staging GELU
     in dynamic SMEM (0 local spills) and using 128-bit `uint4` loads/stores!
"""

import torch
import torch.nn.functional as F

from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source

CUDA_SRC = r"""
#include <cuda_fp16.h>

__device__ __forceinline__ float gelu_f(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

extern "C" __global__ void inplace_gelu_softmax_smem_vec8(
    half* __restrict__ H,
    int M,
    int N
) {
    extern __shared__ float s_g[];
    __shared__ float s_red[8];

    const int row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int N_u4 = N >> 3;
    uint4* h_row = reinterpret_cast<uint4*>(H + (size_t)row * N);

    float loc_m = -3.402823466e+38f;
    for (int u = tid; u < N_u4; u += 256) {
        const uint4 hv = h_row[u];
        const half2* hp = reinterpret_cast<const half2*>(&hv);
        const int base = u << 3;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fh = __half22float2(hp[i]);
            const float v0 = gelu_f(fh.x);
            const float v1 = gelu_f(fh.y);
            s_g[base + i * 2 + 0] = v0;
            s_g[base + i * 2 + 1] = v1;
            loc_m = fmaxf(loc_m, fmaxf(v0, v1));
        }
    }

    float wm = warp_max(loc_m);
    if (lane == 0) s_red[warp_id] = wm;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? s_red[lane] : -3.402823466e+38f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0) s_red[0] = v;
    }
    __syncthreads();
    const float row_max = s_red[0];

    float loc_s = 0.0f;
    for (int u = tid; u < N_u4; u += 256) {
        const int base = u << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float e = __expf(s_g[base + j] - row_max);
            s_g[base + j] = e;
            loc_s += e;
        }
    }

    float ws = warp_sum(loc_s);
    if (lane == 0) s_red[warp_id] = ws;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) s_red[0] = 1.0f / v;
    }
    __syncthreads();
    const float inv_sum = s_red[0];

    for (int u = tid; u < N_u4; u += 256) {
        const int base = u << 3;
        uint4 ov;
        half2* op = reinterpret_cast<half2*>(&ov);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            op[i] = __floats2half2_rn(s_g[base + i * 2 + 0] * inv_sum, s_g[base + i * 2 + 1] * inv_sum);
        }
        h_row[u] = ov;
    }
}
"""

_MOD = None
_FN = None


def _get_fn():
    global _MOD, _FN
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l2_99_g004.cu", fast_math=True)
        _FN = _MOD.get_function("inplace_gelu_softmax_smem_vec8")
    return _FN


def run_kernel(x, weight, bias):
    h = F.linear(x, weight, bias).contiguous()
    M, N = h.shape
    if (N & 7) == 0 and N <= 8192:
        _get_fn()((M,), (256,), h, M, N, shared_mem_bytes=N * 4)
        return h
    return F.softmax(F.gelu(h.float()), dim=1).to(torch.float16)
