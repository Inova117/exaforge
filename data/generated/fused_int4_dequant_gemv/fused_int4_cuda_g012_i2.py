"""Island 2 (CUDA C++/PTX via NVRTC): 128-bit Streaming uint4 INT4 Dequant + Multi-M Warp-Shuffle GEMV.

Silicon-physics innovations:
  1. 128-bit coalesced streaming loads (`ld.global.cs.v4.u32`, 32 INT4 weights/thread)
     to saturate Blackwell GDDR7 bandwidth while preventing L1/L2 pollution of `x`.
  2. Single-pass Multi-M weight reuse in registers (templated M=1,2,3,4 + general fallback):
     reads `qweight` ONCE for all M batch vectors, eliminating the 4x DRAM penalty at M=4.
  3. Algebraic scale/zero-point hoisting per 32-element tile + warp-shuffle reduction
     (`__shfl_down_sync`) with zero shared-memory overhead.
"""

import torch

from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source

CUDA_SRC = r"""
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Fast path: K % 32 == 0 and G % 32 == 0 (all standard LLM shapes + hidden shapes)
// 1 warp (32 lanes) per output row n; each lane processes 32 INT4 weights (1 uint4) per iter.
template <int M_FIXED>
__device__ __forceinline__ void int4_gemv_warp_core(
    const half* __restrict__ X,
    const uint8_t* __restrict__ QW,
    const half* __restrict__ SC,
    const half* __restrict__ ZP,
    half* __restrict__ OUT,
    int M,
    int N,
    int K,
    int G
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int n = warp_id;
    if (n >= N) return;

    const int K_u4 = K >> 5;           // K / 32 uint4 vectors per row
    const int num_groups = K / G;
    const int shift_g = __ffs(G) - 1;  // exact if G is power of 2
    const bool g_is_pow2 = (G & (G - 1)) == 0;

    const uint4* qw_row = reinterpret_cast<const uint4*>(QW + (size_t)n * (K >> 1));
    const half* sc_row = SC + (size_t)n * num_groups;
    const half* zp_row = ZP + (size_t)n * num_groups;

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    for (int u = lane; u < K_u4; u += 32) {
        const uint4 qw_pack = ld_cs_u4(qw_row + u);
        const int k_base = u << 5;
        const int g = g_is_pow2 ? (k_base >> shift_g) : (k_base / G);
        const float sc = __half2float(__ldg(sc_row + g));
        const float zp = __half2float(__ldg(zp_row + g));

        const uint32_t words[4] = {qw_pack.x, qw_pack.y, qw_pack.z, qw_pack.w};

        float dot[M_FIXED];
        float sx[M_FIXED];
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            dot[m] = 0.0f;
            sx[m] = 0.0f;
        }

        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t w = words[wi];
            const float q0 = (float)((w >>  0) & 0xFu);
            const float q1 = (float)((w >>  4) & 0xFu);
            const float q2 = (float)((w >>  8) & 0xFu);
            const float q3 = (float)((w >> 12) & 0xFu);
            const float q4 = (float)((w >> 16) & 0xFu);
            const float q5 = (float)((w >> 20) & 0xFu);
            const float q6 = (float)((w >> 24) & 0xFu);
            const float q7 = (float)((w >> 28) & 0xFu);

            const int x_col = k_base + (wi << 3);

            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const uint4 xv = ld_ca_u4(reinterpret_cast<const uint4*>(X + (size_t)m * K + x_col));
                const half2 h0 = *reinterpret_cast<const half2*>(&xv.x);
                const half2 h1 = *reinterpret_cast<const half2*>(&xv.y);
                const half2 h2 = *reinterpret_cast<const half2*>(&xv.z);
                const half2 h3 = *reinterpret_cast<const half2*>(&xv.w);
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                const float2 f2 = __half22float2(h2);
                const float2 f3 = __half22float2(h3);

                dot[m] = fmaf(q0, f0.x, dot[m]);
                dot[m] = fmaf(q1, f0.y, dot[m]);
                dot[m] = fmaf(q2, f1.x, dot[m]);
                dot[m] = fmaf(q3, f1.y, dot[m]);
                dot[m] = fmaf(q4, f2.x, dot[m]);
                dot[m] = fmaf(q5, f2.y, dot[m]);
                dot[m] = fmaf(q6, f3.x, dot[m]);
                dot[m] = fmaf(q7, f3.y, dot[m]);

                sx[m] += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
            }
        }

        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            acc[m] = fmaf(sc, fmaf(-zp, sx[m], dot[m]), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        float total = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            OUT[(size_t)m * N + n] = __float2half(total);
        }
    }
}

extern "C" __global__ void int4_gemv_m1(
    const half* __restrict__ X, const uint8_t* __restrict__ QW,
    const half* __restrict__ SC, const half* __restrict__ ZP,
    half* __restrict__ OUT, int M, int N, int K, int G
) { int4_gemv_warp_core<1>(X, QW, SC, ZP, OUT, M, N, K, G); }

extern "C" __global__ void int4_gemv_m2(
    const half* __restrict__ X, const uint8_t* __restrict__ QW,
    const half* __restrict__ SC, const half* __restrict__ ZP,
    half* __restrict__ OUT, int M, int N, int K, int G
) { int4_gemv_warp_core<2>(X, QW, SC, ZP, OUT, M, N, K, G); }

extern "C" __global__ void int4_gemv_m3(
    const half* __restrict__ X, const uint8_t* __restrict__ QW,
    const half* __restrict__ SC, const half* __restrict__ ZP,
    half* __restrict__ OUT, int M, int N, int K, int G
) { int4_gemv_warp_core<3>(X, QW, SC, ZP, OUT, M, N, K, G); }

extern "C" __global__ void int4_gemv_m4(
    const half* __restrict__ X, const uint8_t* __restrict__ QW,
    const half* __restrict__ SC, const half* __restrict__ ZP,
    half* __restrict__ OUT, int M, int N, int K, int G
) { int4_gemv_warp_core<4>(X, QW, SC, ZP, OUT, M, N, K, G); }

// General dynamic fallback for arbitrary M, K (even), G (divisor of K)
extern "C" __global__ void int4_gemv_generic(
    const half* __restrict__ X,
    const uint8_t* __restrict__ QW,
    const half* __restrict__ SC,
    const half* __restrict__ ZP,
    half* __restrict__ OUT,
    int M,
    int N,
    int K,
    int G
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int n = warp_id;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const int half_k = K >> 1;
    const int num_groups = K / G;
    const uint8_t* qw_row = QW + (size_t)n * half_k;
    const half* sc_row = SC + (size_t)n * num_groups;
    const half* zp_row = ZP + (size_t)n * num_groups;
    const half* x_row = X + (size_t)m * K;

    float acc = 0.0f;
    for (int j = lane; j < half_k; j += 32) {
        const uint8_t b = qw_row[j];
        const int k0 = j << 1;
        const int g = k0 / G;
        const float sc = __half2float(__ldg(sc_row + g));
        const float zp = __half2float(__ldg(zp_row + g));
        const float q0 = (float)(b & 0xFu);
        const float q1 = (float)((b >> 4) & 0xFu);
        const float x0 = __half2float(__ldg(x_row + k0));
        const float x1 = __half2float(__ldg(x_row + k0 + 1));
        acc = fmaf((q0 - zp) * sc, x0, acc);
        acc = fmaf((q1 - zp) * sc, x1, acc);
    }
    float total = warp_reduce_sum(acc);
    if (lane == 0) {
        OUT[(size_t)m * N + n] = __float2half(total);
    }
}
"""

_MOD = None
_FNS = {}


def _get_fn(name: str):
    global _MOD
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="fused_int4_gemv_g012.cu")
    if name not in _FNS:
        _FNS[name] = _MOD.get_function(name)
    return _FNS[name]


def run_kernel(x, qweight, scales, zeros, group_size: int):
    x_c = x.contiguous()
    qw_c = qweight.contiguous()
    sc_c = scales.contiguous()
    zp_c = zeros.contiguous()
    M, K = x_c.shape
    N = qw_c.shape[0]
    out = torch.empty((M, N), dtype=torch.float16, device=x_c.device)

    warps_per_block = 4
    block = (warps_per_block * 32,)
    grid_x = (N + warps_per_block - 1) // warps_per_block

    if (K & 31) == 0 and (group_size & 31) == 0 and 1 <= M <= 4:
        fn = _get_fn(f"int4_gemv_m{M}")
        fn((grid_x,), block, x_c, qw_c, sc_c, zp_c, out, M, N, K, group_size)
    else:
        fn = _get_fn("int4_gemv_generic")
        fn((grid_x, M), block, x_c, qw_c, sc_c, zp_c, out, M, N, K, group_size)
    return out
