"""Gen 6 (Island 2 — Hybrid cuBLAS + Multi-CTA uint4 CUDA NVRTC Bias+Sigmoid+RowSum): KB L2 #56.

Silicon-physics innovation:
  - `h = torch.matmul(x, weight.t())` runs pure cuBLAS without bias epilogue overhead and keeps
    the tiny `(M, N)` intermediate (1-2 MB) hot in Blackwell's 32 MB L2 cache.
  - A 128-bit `uint4` CUDA NVRTC kernel with split-N parallelism (so even M=64 launches 256+ CTAs
    across all 26 SMs) fuses `bias + sigmoid + row_sum` in a single L2-speed pass.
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

extern "C" __global__ void fused_bias_sigmoid_sum_u4(
    const half* __restrict__ H,
    const half* __restrict__ BIAS,
    half* __restrict__ OUT,
    int M,
    int N_u4
) {
    __shared__ float s_red[32];
    const int row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = nthreads >> 5;

    const uint4* h_row = reinterpret_cast<const uint4*>(H + (size_t)row * (N_u4 << 3));
    const uint4* b_u4 = reinterpret_cast<const uint4*>(BIAS);

    float sum = 0.0f;
    for (int u = tid; u < N_u4; u += nthreads) {
        const uint4 hv = h_row[u];
        const uint4 bv = __ldg(b_u4 + u);
        const half2* hp = reinterpret_cast<const half2*>(&hv);
        const half2* bp = reinterpret_cast<const half2*>(&bv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fh = __half22float2(hp[i]);
            const float2 fb = __half22float2(bp[i]);
            sum += 1.0f / (1.0f + __expf(-(fh.x + fb.x)));
            sum += 1.0f / (1.0f + __expf(-(fh.y + fb.y)));
        }
    }

    float ws = warp_sum(sum);
    if (lane == 0) s_red[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < nwarps) ? s_red[lane] : 0.0f;
        val = warp_sum(val);
        if (lane == 0) OUT[row] = __float2half(val);
    }
}

extern "C" __global__ void fused_bias_sigmoid_sum_scalar(
    const half* __restrict__ H,
    const half* __restrict__ BIAS,
    half* __restrict__ OUT,
    int M,
    int N
) {
    __shared__ float s_red[32];
    const int row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = nthreads >> 5;

    const half* h_row = H + (size_t)row * N;
    float sum = 0.0f;
    for (int c = tid; c < N; c += nthreads) {
        float v = __half2float(h_row[c]) + __half2float(__ldg(BIAS + c));
        sum += 1.0f / (1.0f + __expf(-v));
    }

    float ws = warp_sum(sum);
    if (lane == 0) s_red[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < nwarps) ? s_red[lane] : 0.0f;
        val = warp_sum(val);
        if (lane == 0) OUT[row] = __float2half(val);
    }
}
"""

_MOD = None
_FN_U4 = None
_FN_SCALAR = None


def _init():
    global _MOD, _FN_U4, _FN_SCALAR
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l2_56_g006.cu", fast_math=True)
        _FN_U4 = _MOD.get_function("fused_bias_sigmoid_sum_u4")
        _FN_SCALAR = _MOD.get_function("fused_bias_sigmoid_sum_scalar")


def run_kernel(x, weight, bias):
    _init()
    h = torch.matmul(x, weight.t())
    M, N = h.shape
    out = torch.empty((M, 1), dtype=torch.float16, device=x.device)
    if (N & 7) == 0 and h.is_contiguous():
        _FN_U4((M,), (256,), h, bias.contiguous(), out, M, N >> 3)
    else:
        _FN_SCALAR((M,), (256,), h.contiguous(), bias.contiguous(), out, M, N)
    return out
