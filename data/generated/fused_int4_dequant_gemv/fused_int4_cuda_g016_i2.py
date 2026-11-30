"""Island 2 Gen 16 (CUDA C++/PTX via NVRTC): FP32-Promoted SMEM X Staging + Precomputed sX_sum + Exact FP32 FMA.

Silicon-physics innovations over g013/g015:
  1. Cooperative FP16->FP32 promotion of X tiles into Shared Memory (`float4 sX[M][256]`,
     16KB for M=4) + CTA-level precomputed `sX_sum[M][32]`:
     - Eliminates 100% of inner-loop `__half22float2` conversions across all 8 warps.
     - Eliminates 100% of redundant `sx` summations across all N=4096 output rows.
     - Feeds inner FMA loop via 128-bit `LDS.128` (`float4`) shared memory loads.
  2. Exact FP32 accumulation (`fmaf`) with IEEE-754 magic-bias FP32 nibble unpack
     (`__int_as_float(0x4B000000 | nib) - 8388608.0f`) avoiding narrow I2F/XU pipes
     while matching the exact FP32 oracle even on `dist=extreme`.
  3. 128-bit streaming `ld.global.cs.v4.u32` loads of `qweight` (1 row/warp, 8 warps/CTA).
"""

import torch

from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source

CUDA_SRC = r"""
#include <cuda_fp16.h>

typedef unsigned char u8;
typedef unsigned int u32;

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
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

__device__ __forceinline__ float unpack_nibble_f32(u32 nib) {
    return __int_as_float(0x4B000000u | (nib & 0xFu)) - 8388608.0f;
}

// 8 warps/block (256 threads), 1 output row per warp => 8 rows per CTA.
// Each tile processes K_TILE = 1024 elements (32 lanes * 32 INT4 weights).
// sX stores M_FIXED * 1024 floats as float4[256] (4KB * M_FIXED => max 16KB for M=4).
template <int M_FIXED>
__device__ __forceinline__ void int4_gemv_fp32_smem(
    const half* __restrict__ X,
    const u8* __restrict__ QW,
    const half* __restrict__ SC,
    const half* __restrict__ ZP,
    half* __restrict__ OUT,
    int M,
    int N,
    int K,
    int G
) {
    __shared__ float4 sX[M_FIXED][256];    // 256 float4 = 1024 floats per M row
    __shared__ float sX_sum[M_FIXED][32];  // sum of 32 floats for each lane 0..31

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;  // 0..7
    const int lane = tid & 31;     // 0..31

    const int n = blockIdx.x * 8 + warp_id;
    const bool valid = (n < N);

    const int K_u4 = K >> 5;
    const int num_groups = K / G;
    const int shift_g = __ffs(G) - 1;
    const bool g_is_pow2 = (G & (G - 1)) == 0;

    const uint4* qw_row = reinterpret_cast<const uint4*>(QW + (size_t)(valid ? n : 0) * (K >> 1));
    const half* sc_row = SC + (size_t)(valid ? n : 0) * num_groups;
    const half* zp_row = ZP + (size_t)(valid ? n : 0) * num_groups;

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    for (int u_tile = 0; u_tile < K_u4; u_tile += 32) {
        const int k_tile_start = u_tile << 5;
        const int rem_k = K - k_tile_start;
        const int tile_x_u4 = (rem_k >= 1024) ? 128 : (rem_k >> 3);  // in uint4 (8 halves)

        // Cooperatively load X (uint4 = 8 halves) and promote ONCE to 2 x float4 in SMEM
        const int total_u4_loads = M_FIXED * 128;
        for (int idx = tid; idx < total_u4_loads; idx += 256) {
            const int m = idx >> 7;
            const int c = idx & 127;
            if (c < tile_x_u4) {
                const uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)m * K + k_tile_start)[c];
                const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
                const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
                const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
                sX[m][c * 2 + 0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                sX[m][c * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
        }
        __syncthreads();

        // Precompute sX_sum[m][lane] ONCE per CTA (using first M_FIXED warps)
        if (warp_id < M_FIXED) {
            const int f4_base = lane << 3;  // 8 float4 = 32 floats per lane
            float s = 0.0f;
            if ((lane << 2) < tile_x_u4) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float4 v = sX[warp_id][f4_base + i];
                    s += (v.x + v.y) + (v.z + v.w);
                }
            }
            sX_sum[warp_id][lane] = s;
        }
        __syncthreads();

        const int u = u_tile + lane;
        if (u < K_u4 && valid) {
            const uint4 qw = ld_cs_u4(qw_row + u);
            const int k_base = u << 5;
            const int g = g_is_pow2 ? (k_base >> shift_g) : (k_base / G);
            const float sc = __half2float(__ldg(sc_row + g));
            const float zp = __half2float(__ldg(zp_row + g));

            const u32 words[4] = {qw.x, qw.y, qw.z, qw.w};
            const int f4_lane_base = lane << 3;

            float dot[M_FIXED];
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) dot[m] = 0.0f;

            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const u32 w = words[wi];
                const float q0 = unpack_nibble_f32(w >>  0);
                const float q1 = unpack_nibble_f32(w >>  4);
                const float q2 = unpack_nibble_f32(w >>  8);
                const float q3 = unpack_nibble_f32(w >> 12);
                const float q4 = unpack_nibble_f32(w >> 16);
                const float q5 = unpack_nibble_f32(w >> 20);
                const float q6 = unpack_nibble_f32(w >> 24);
                const float q7 = unpack_nibble_f32(w >> 28);

                const int f4_idx = f4_lane_base + (wi << 1);

                #pragma unroll
                for (int m = 0; m < M_FIXED; ++m) {
                    const float4 xa = sX[m][f4_idx + 0];
                    const float4 xb = sX[m][f4_idx + 1];
                    dot[m] = fmaf(q0, xa.x, dot[m]);
                    dot[m] = fmaf(q1, xa.y, dot[m]);
                    dot[m] = fmaf(q2, xa.z, dot[m]);
                    dot[m] = fmaf(q3, xa.w, dot[m]);
                    dot[m] = fmaf(q4, xb.x, dot[m]);
                    dot[m] = fmaf(q5, xb.y, dot[m]);
                    dot[m] = fmaf(q6, xb.z, dot[m]);
                    dot[m] = fmaf(q7, xb.w, dot[m]);
                }
            }

            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const float sx = sX_sum[m][lane];
                acc[m] = fmaf(sc, fmaf(-zp, sx, dot[m]), acc[m]);
            }
        }
        __syncthreads();
    }

    if (valid) {
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            float total = warp_reduce_sum(acc[m]);
            if (lane == 0) OUT[(size_t)m * N + n] = __float2half(total);
        }
    }
}

extern "C" __global__ void int4_gemv_m1(
    const half* __restrict__ X, const u8* __restrict__ QW,
    const half* __restrict__ SC, const half* __restrict__ ZP,
    half* __restrict__ OUT, int M, int N, int K, int G
) { int4_gemv_fp32_smem<1>(X, QW, SC, ZP, OUT, M, N, K, G); }

extern "C" __global__ void int4_gemv_m2(
    const half* __restrict__ X, const u8* __restrict__ QW,
    const half* __restrict__ SC, const half* __restrict__ ZP,
    half* __restrict__ OUT, int M, int N, int K, int G
) { int4_gemv_fp32_smem<2>(X, QW, SC, ZP, OUT, M, N, K, G); }

extern "C" __global__ void int4_gemv_m3(
    const half* __restrict__ X, const u8* __restrict__ QW,
    const half* __restrict__ SC, const half* __restrict__ ZP,
    half* __restrict__ OUT, int M, int N, int K, int G
) { int4_gemv_fp32_smem<3>(X, QW, SC, ZP, OUT, M, N, K, G); }

extern "C" __global__ void int4_gemv_m4(
    const half* __restrict__ X, const u8* __restrict__ QW,
    const half* __restrict__ SC, const half* __restrict__ ZP,
    half* __restrict__ OUT, int M, int N, int K, int G
) { int4_gemv_fp32_smem<4>(X, QW, SC, ZP, OUT, M, N, K, G); }

extern "C" __global__ void int4_gemv_generic(
    const half* __restrict__ X,
    const u8* __restrict__ QW,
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
    const u8* qw_row = QW + (size_t)n * half_k;
    const half* sc_row = SC + (size_t)n * num_groups;
    const half* zp_row = ZP + (size_t)n * num_groups;
    const half* x_row = X + (size_t)m * K;

    float acc = 0.0f;
    for (int j = lane; j < half_k; j += 32) {
        const u8 b = qw_row[j];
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
        _MOD = compile_cuda_source(CUDA_SRC, name="fused_int4_gemv_g016.cu")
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

    if (K & 31) == 0 and (group_size & 31) == 0 and 1 <= M <= 4:
        warps_per_block = 8
        grid_x = (N + warps_per_block - 1) // warps_per_block
        fn = _get_fn(f"int4_gemv_m{M}")
        fn((grid_x,), (warps_per_block * 32,), x_c, qw_c, sc_c, zp_c, out, M, N, K, group_size)
    else:
        warps_per_block = 4
        grid_x = (N + warps_per_block - 1) // warps_per_block
        fn = _get_fn("int4_gemv_generic")
        fn((grid_x, M), (warps_per_block * 32,), x_c, qw_c, sc_c, zp_c, out, M, N, K, group_size)
    return out
