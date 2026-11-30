"""Gen 2 (Island 2 — CUDA C++/PTX via NVRTC): cuBLAS MM + 128-bit Register-Cached Bias+GELU+Softmax.

Silicon-physics innovations over g001:
  1. Fuses bias add + GELU + Softmax into ONE single DRAM read + ONE DRAM write per row!
  2. Each 256-thread CTA holds the entire row's GELU values in registers (2x uint4 = 16 floats/thread
     for N=4096, 4x uint4 = 32 floats/thread for N=8192 — zero 2nd DRAM read of H!).
  3. Block-level warp-shuffle max & sum reduction + 128-bit coalesced `uint4` FP16 store!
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

// Fast single-DRAM-pass register-cached kernel for N <= 8192 and N % 8 == 0
// 256 threads/CTA => each thread processes up to 4 uint4s (= 32 floats)
extern "C" __global__ void bias_gelu_softmax_reg_vec8(
    const half* __restrict__ H,
    const half* __restrict__ B,
    half* __restrict__ OUT,
    int M,
    int N
) {
    const int row = blockIdx.x;
    if (row >= M) return;

    __shared__ float s_buf[8];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int N_u4 = N >> 3;
    const uint4* h_row = reinterpret_cast<const uint4*>(H + (size_t)row * N);
    const uint4* b_u4 = reinterpret_cast<const uint4*>(B);
    uint4* out_row = reinterpret_cast<uint4*>(OUT + (size_t)row * N);

    float g[32];  // up to 4 uint4s x 8 floats = 32 floats per thread (covers N <= 8192)
    float loc_m = -3.402823466e+38f;
    int chunk = 0;

    for (int u = tid; u < N_u4; u += 256) {
        const uint4 hv = ld_cs_u4(h_row + u);
        const uint4 bv = __ldg(b_u4 + u);
        const half2* hp = reinterpret_cast<const half2*>(&hv);
        const half2* bp = reinterpret_cast<const half2*>(&bv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fh = __half22float2(hp[i]);
            const float2 fb = __half22float2(bp[i]);
            const float v0 = gelu_f(fh.x + fb.x);
            const float v1 = gelu_f(fh.y + fb.y);
            g[chunk * 8 + i * 2 + 0] = v0;
            g[chunk * 8 + i * 2 + 1] = v1;
            loc_m = fmaxf(loc_m, fmaxf(v0, v1));
        }
        chunk++;
    }

    float wm = warp_max(loc_m);
    if (lane == 0) s_buf[warp_id] = wm;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? s_buf[lane] : -3.402823466e+38f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0) s_buf[0] = v;
    }
    __syncthreads();
    const float row_max = s_buf[0];

    float loc_s = 0.0f;
    for (int c = 0; c < chunk; ++c) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float e = __expf(g[c * 8 + j] - row_max);
            g[c * 8 + j] = e;
            loc_s += e;
        }
    }

    float ws = warp_sum(loc_s);
    if (lane == 0) s_buf[warp_id] = ws;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? s_buf[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) s_buf[0] = 1.0f / v;
    }
    __syncthreads();
    const float inv_sum = s_buf[0];

    int c = 0;
    for (int u = tid; u < N_u4; u += 256) {
        uint4 ov;
        half2* op = reinterpret_cast<half2*>(&ov);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            op[i] = __floats2half2_rn(g[c * 8 + i * 2 + 0] * inv_sum, g[c * 8 + i * 2 + 1] * inv_sum);
        }
        out_row[u] = ov;
        c++;
    }
}

extern "C" __global__ void bias_gelu_softmax_generic(
    const half* __restrict__ H, const half* __restrict__ B, half* __restrict__ OUT, int M, int N
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float s_buf[8];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const half* h_row = H + (size_t)row * N;
    half* out_row = OUT + (size_t)row * N;

    float loc_m = -3.402823466e+38f;
    for (int j = tid; j < N; j += 256) {
        loc_m = fmaxf(loc_m, gelu_f(__half2float(h_row[j]) + __half2float(__ldg(B + j))));
    }
    float wm = warp_max(loc_m);
    if (lane == 0) s_buf[warp_id] = wm;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? s_buf[lane] : -3.402823466e+38f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0) s_buf[0] = v;
    }
    __syncthreads();
    const float row_max = s_buf[0];

    float loc_s = 0.0f;
    for (int j = tid; j < N; j += 256) {
        loc_s += __expf(gelu_f(__half2float(h_row[j]) + __half2float(__ldg(B + j))) - row_max);
    }
    float ws = warp_sum(loc_s);
    if (lane == 0) s_buf[warp_id] = ws;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? s_buf[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) s_buf[0] = 1.0f / v;
    }
    __syncthreads();
    const float inv_sum = s_buf[0];

    for (int j = tid; j < N; j += 256) {
        float e = __expf(gelu_f(__half2float(h_row[j]) + __half2float(__ldg(B + j))) - row_max);
        out_row[j] = __float2half(e * inv_sum);
    }
}
"""

_MOD = None
_FNS = {}


def _get_fn(name: str):
    global _MOD
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l2_99_g002.cu", fast_math=True)
    if name not in _FNS:
        _FNS[name] = _MOD.get_function(name)
    return _FNS[name]


def run_kernel(x, weight, bias):
    h = torch.matmul(x, weight.t()).contiguous()
    M, N = h.shape
    out = torch.empty_like(h)
    if (N & 7) == 0 and N <= 8192:
        _get_fn("bias_gelu_softmax_reg_vec8")((M,), (256,), h, bias.contiguous(), out, M, N)
    else:
        _get_fn("bias_gelu_softmax_generic")((M,), (256,), h, bias.contiguous(), out, M, N)
    return out
