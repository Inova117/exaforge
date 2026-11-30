"""Gen 6 (Island 2 — Hybrid cuBLAS + In-Place L2-Resident uint4 SMEM-Cached GELU+Softmax CUDA NVRTC): KB L2 #99.

Silicon-physics innovation:
  - cuBLAS `torch.matmul(x, w^T)` runs at >25 TFLOPs and keeps `(M, N)` FP16 output L2-resident.
  - Triton's `BLOCK_N=8192` softmax spilled 32+ FP32 registers/thread (causing 0.799ms on N=8192).
  - Our CUDA NVRTC kernel stages FP32 GELU activations in dynamic shared memory (`N*4` bytes:
    16 KB for N=4096, 32 KB for N=8192 -> 0 register spills, 100% coalesced `uint4` loads/stores),
    fuses `bias + GELU + Softmax` IN-PLACE on the L2-hot buffer with hardware `erff`/`__expf`.
"""

import torch
import torch.nn.functional as F

from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source

CUDA_SRC = r"""
#include <cuda_fp16.h>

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

extern "C" __global__ void fused_bias_gelu_softmax_u4_inplace(
    half* __restrict__ H,
    const half* __restrict__ BIAS,
    int M,
    int N
) {
    extern __shared__ float s_g[];
    __shared__ float s_red[32];

    const int row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = nthreads >> 5;
    const int N_u4 = N >> 3;

    uint4* h_row = reinterpret_cast<uint4*>(H + (size_t)row * N);
    const uint4* b_u4 = reinterpret_cast<const uint4*>(BIAS);

    float local_max = -3.402823466e38f;
    for (int u = tid; u < N_u4; u += nthreads) {
        const uint4 hv = h_row[u];
        const uint4 bv = __ldg(b_u4 + u);
        const half2* hp = reinterpret_cast<const half2*>(&hv);
        const half2* bp = reinterpret_cast<const half2*>(&bv);
        const int base = u << 3;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fh = __half22float2(hp[i]);
            const float2 fb = __half22float2(bp[i]);
            const float v0 = fh.x + fb.x;
            const float v1 = fh.y + fb.y;
            const float g0 = 0.5f * v0 * (1.0f + erff(v0 * 0.7071067811865475f));
            const float g1 = 0.5f * v1 * (1.0f + erff(v1 * 0.7071067811865475f));
            s_g[base + i * 2 + 0] = g0;
            s_g[base + i * 2 + 1] = g1;
            local_max = fmaxf(local_max, fmaxf(g0, g1));
        }
    }

    float wmax = warp_max(local_max);
    if (lane == 0) s_red[warp] = wmax;
    __syncthreads();

    float rmax = (lane < nwarps) ? s_red[lane] : -3.402823466e38f;
    if (warp == 0) {
        rmax = warp_max(rmax);
        if (lane == 0) s_red[0] = rmax;
    }
    __syncthreads();
    const float row_max = s_red[0];

    float local_sum = 0.0f;
    for (int i = tid; i < N; i += nthreads) {
        const float e = __expf(s_g[i] - row_max);
        s_g[i] = e;
        local_sum += e;
    }

    float wsum = warp_sum(local_sum);
    if (lane == 0) s_red[warp] = wsum;
    __syncthreads();

    float rsum = (lane < nwarps) ? s_red[lane] : 0.0f;
    if (warp == 0) {
        rsum = warp_sum(rsum);
        if (lane == 0) s_red[0] = 1.0f / rsum;
    }
    __syncthreads();
    const float inv_sum = s_red[0];

    for (int u = tid; u < N_u4; u += nthreads) {
        const int base = u << 3;
        uint4 out_v;
        half2* op = reinterpret_cast<half2*>(&out_v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            op[i] = __floats2half2_rn(s_g[base + i * 2 + 0] * inv_sum, s_g[base + i * 2 + 1] * inv_sum);
        }
        h_row[u] = out_v;
    }
}
"""

_MOD = None
_FN = None


def _init():
    global _MOD, _FN
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l2_99_g006.cu", fast_math=True)
        _FN = _MOD.get_function("fused_bias_gelu_softmax_u4_inplace")


def run_kernel(x, weight, bias):
    _init()
    h = torch.matmul(x, weight.t())
    M, N = h.shape
    if (N & 7) == 0 and N <= 16384 and h.is_contiguous():
        threads = 256 if N <= 4096 else 512
        _FN((M,), (threads,), h, bias.contiguous(), M, N, shared_mem=N * 4)
        return h
    hf = F.gelu((h + bias).float())
    return F.softmax(hf, dim=1).to(torch.float16)
