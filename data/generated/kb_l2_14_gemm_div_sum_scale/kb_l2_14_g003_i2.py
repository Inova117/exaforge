"""Gen 3 (Island 2 — CUDA C++/PTX via NVRTC): Zero-Atomic Block-Reduced 2D Column-Sum + Multi-Row Streaming GEMV.

Silicon-physics innovations over g002:
  1. Eliminates `torch.zeros` launch + global `atomicAdd` contention by having each 2D CTA
     (32 threads along K_u4 x 8 warps along N) cooperatively reduce ALL N rows for 32 uint4s
     (256 columns) in Shared Memory, issuing a single coalesced FP32 write to `w_col`!
  2. Uses `half2` streaming loads + exact FP32 accumulation (4x unrolled along N for maximum
     memory-level parallelism on Blackwell GDDR7).
  3. Pairs with 4-warps/CTA 128-bit warp-shuffle GEMV.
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

// Each CTA: 8 warps (256 threads), covers 32 uint4s (256 K-columns).
// All 8 warps stride over N rows in lockstep (100% coalesced 512B/warp loads!), then reduce in SMEM.
extern "C" __global__ void col_sum_zero_atomic_vec8(
    const half* __restrict__ W,
    float* __restrict__ WCOL,
    int N,
    int K,
    float scale_half
) {
    __shared__ float s_part[8][256];

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int K_u4 = K >> 3;
    const int k_u4 = blockIdx.x * 32 + lane;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    if (k_u4 < K_u4) {
        const uint4* W_u4 = reinterpret_cast<const uint4*>(W);
        int n = warp_id;
        for (; n + 24 < N; n += 32) {
            const uint4 v0 = ld_cs_u4(W_u4 + (size_t)(n +  0) * K_u4 + k_u4);
            const uint4 v1 = ld_cs_u4(W_u4 + (size_t)(n +  8) * K_u4 + k_u4);
            const uint4 v2 = ld_cs_u4(W_u4 + (size_t)(n + 16) * K_u4 + k_u4);
            const uint4 v3 = ld_cs_u4(W_u4 + (size_t)(n + 24) * K_u4 + k_u4);

            #define ACC_U4(V) do { \
                const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&(V).x)); \
                const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&(V).y)); \
                const float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&(V).z)); \
                const float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&(V).w)); \
                s0 += a0.x; s1 += a0.y; s2 += a1.x; s3 += a1.y; \
                s4 += a2.x; s5 += a2.y; s6 += a3.x; s7 += a3.y; \
            } while (0)

            ACC_U4(v0);
            ACC_U4(v1);
            ACC_U4(v2);
            ACC_U4(v3);
        }
        for (; n < N; n += 8) {
            const uint4 v = ld_cs_u4(W_u4 + (size_t)n * K_u4 + k_u4);
            ACC_U4(v);
        }
        #undef ACC_U4
    }

    const int col_local = lane << 3;
    s_part[warp_id][col_local + 0] = s0;
    s_part[warp_id][col_local + 1] = s1;
    s_part[warp_id][col_local + 2] = s2;
    s_part[warp_id][col_local + 3] = s3;
    s_part[warp_id][col_local + 4] = s4;
    s_part[warp_id][col_local + 5] = s5;
    s_part[warp_id][col_local + 6] = s6;
    s_part[warp_id][col_local + 7] = s7;
    __syncthreads();

    // All 256 threads reduce 1 column each across 8 warps and store coalesced FP32!
    const int c = threadIdx.x;
    const int k_global = blockIdx.x * 256 + c;
    if (k_global < K) {
        float tot = s_part[0][c] + s_part[1][c] + s_part[2][c] + s_part[3][c]
                  + s_part[4][c] + s_part[5][c] + s_part[6][c] + s_part[7][c];
        WCOL[k_global] = tot * scale_half;
    }
}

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
    for (int n = 0; n < N; ++n) s += __half2float(W[(size_t)n * K + k]);
    WCOL[k] = s * scale_half;
}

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
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l2_14_g003.cu")
    if name not in _FNS:
        _FNS[name] = _MOD.get_function(name)
    return _FNS[name]


def run_kernel(x, weight, scaling_factor: float):
    x_c = x.contiguous()
    w_c = weight.contiguous()
    M, K = x_c.shape
    N = w_c.shape[0]
    w_col = torch.empty((K,), dtype=torch.float32, device=x_c.device)
    out = torch.empty((M, 1), dtype=torch.float16, device=x_c.device)
    scale_half = float(scaling_factor) * 0.5

    if (K & 7) == 0:
        grid_x = (K + 255) // 256
        _get_fn("col_sum_zero_atomic_vec8")((grid_x,), (256,), w_c, w_col, N, K, scale_half)
    else:
        _get_fn("col_sum_generic")(((K + 255) // 256,), (256,), w_c, w_col, N, K, scale_half)

    warps_per_block = 4
    _get_fn("gemv_vec8_warp")(
        ((M + warps_per_block - 1) // warps_per_block,), (warps_per_block * 32,), x_c, w_col, out, M, K
    )
    return out
