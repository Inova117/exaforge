"""Gen 2 (Island 2 — CUDA C++/PTX via NVRTC): 128-bit Streaming Split-N Column-Sum + Warp-Shuffle GEMV.

Silicon-physics innovations over g001:
  1. Reuses algebraic linearity factoring `((x @ W^T)/2).sum(1)*s == x @ ((s/2)*W.sum(0))`.
  2. Split-N 2D grid saturates all 26 Blackwell SMs on `W.sum(0)` using 128-bit streaming
     `ld.global.cs.v4.u32` (8 halfs/thread) + fast L2-resident `atomicAdd` into FP32 `w_col[K]`.
  3. 128-bit vectorized warp-shuffle GEMV (`x @ w_col`) reading `x` via `ld.global.cs.v4.u32`
     and `w_col` from L1/L2 cache via `float4`.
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

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// Fast 128-bit Split-N column reduction for K % 8 == 0
extern "C" __global__ void col_sum_splitn_vec8(
    const half* __restrict__ W,
    float* __restrict__ WCOL,
    int N,
    int K,
    float scale_half,
    int rows_per_split
) {
    const int k_u4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int K_u4 = K >> 3;
    if (k_u4 >= K_u4) return;

    const int n_start = blockIdx.y * rows_per_split;
    const int n_end = min(n_start + rows_per_split, N);
    if (n_start >= n_end) return;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    const uint4* W_u4 = reinterpret_cast<const uint4*>(W);
    for (int n = n_start; n < n_end; ++n) {
        const uint4 v = ld_cs_u4(W_u4 + (size_t)n * K_u4 + k_u4);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        s0 += f0.x; s1 += f0.y;
        s2 += f1.x; s3 += f1.y;
        s4 += f2.x; s5 += f2.y;
        s6 += f3.x; s7 += f3.y;
    }

    const int k_base = k_u4 << 3;
    atomicAdd(&WCOL[k_base + 0], s0 * scale_half);
    atomicAdd(&WCOL[k_base + 1], s1 * scale_half);
    atomicAdd(&WCOL[k_base + 2], s2 * scale_half);
    atomicAdd(&WCOL[k_base + 3], s3 * scale_half);
    atomicAdd(&WCOL[k_base + 4], s4 * scale_half);
    atomicAdd(&WCOL[k_base + 5], s5 * scale_half);
    atomicAdd(&WCOL[k_base + 6], s6 * scale_half);
    atomicAdd(&WCOL[k_base + 7], s7 * scale_half);
}

// General fallback for arbitrary K
extern "C" __global__ void col_sum_generic(
    const half* __restrict__ W,
    float* __restrict__ WCOL,
    int N,
    int K,
    float scale_half
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    float s = 0.0f;
    for (int n = 0; n < N; ++n) {
        s += __half2float(W[(size_t)n * K + k]);
    }
    WCOL[k] = s * scale_half;
}

// 128-bit warp-shuffle GEMV: 1 warp per row m of X
extern "C" __global__ void gemv_vec8_warp(
    const half* __restrict__ X,
    const float* __restrict__ WCOL,
    half* __restrict__ OUT,
    int M,
    int K
) {
    const int m = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (m >= M) return;

    const int K_u4 = K >> 3;
    const uint4* x_row = reinterpret_cast<const uint4*>(X + (size_t)m * K);
    const float4* wc_f4 = reinterpret_cast<const float4*>(WCOL);

    float acc = 0.0f;
    for (int u = lane; u < K_u4; u += 32) {
        const uint4 xv = ld_cs_u4(x_row + u);
        const float4 wa = __ldg(wc_f4 + (u << 1));
        const float4 wb = __ldg(wc_f4 + (u << 1) + 1);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
        acc = fmaf(f0.x, wa.x, acc);
        acc = fmaf(f0.y, wa.y, acc);
        acc = fmaf(f1.x, wa.z, acc);
        acc = fmaf(f1.y, wa.w, acc);
        acc = fmaf(f2.x, wb.x, acc);
        acc = fmaf(f2.y, wb.y, acc);
        acc = fmaf(f3.x, wb.z, acc);
        acc = fmaf(f3.y, wb.w, acc);
    }
    // Tail if K % 8 != 0
    for (int k = (K_u4 << 3) + lane; k < K; k += 32) {
        acc = fmaf(__half2float(X[(size_t)m * K + k]), __ldg(WCOL + k), acc);
    }
    float total = warp_reduce_sum(acc);
    if (lane == 0) OUT[m] = __float2half(total);
}
"""

_MOD = None
_FNS = {}


def _get_fn(name: str):
    global _MOD
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l2_14_g002.cu")
    if name not in _FNS:
        _FNS[name] = _MOD.get_function(name)
    return _FNS[name]


def run_kernel(x, weight, scaling_factor: float):
    x_c = x.contiguous()
    w_c = weight.contiguous()
    M, K = x_c.shape
    N = w_c.shape[0]
    out = torch.empty((M, 1), dtype=torch.float16, device=x_c.device)
    scale_half = float(scaling_factor) * 0.5

    if (K & 7) == 0:
        w_col = torch.zeros((K,), dtype=torch.float32, device=x_c.device)
        K_u4 = K >> 3
        threads = 256
        grid_x = (K_u4 + threads - 1) // threads
        splits = 16 if N >= 1024 else 4
        rows_per_split = (N + splits - 1) // splits
        _get_fn("col_sum_splitn_vec8")(
            (grid_x, splits), (threads,), w_c, w_col, N, K, scale_half, rows_per_split
        )
    else:
        w_col = torch.empty((K,), dtype=torch.float32, device=x_c.device)
        _get_fn("col_sum_generic")(((K + 255) // 256,), (256,), w_c, w_col, N, K, scale_half)

    warps_per_block = 8
    _get_fn("gemv_vec8_warp")(
        ((M + warps_per_block - 1) // warps_per_block,), (warps_per_block * 32,), x_c, w_col, out, M, K
    )
    return out
