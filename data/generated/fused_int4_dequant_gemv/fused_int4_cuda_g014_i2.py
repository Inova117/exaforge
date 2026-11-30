"""Island 2 Gen 14 (CUDA C++/PTX via NVRTC): SMEM-Staged X + 2-Row/Warp MLP + 128-bit Streaming INT4 GEMV.

Silicon-physics innovations over g013:
  1. Shared-memory staging of X tiles (K_TILE=1024, 8KB for M=4) shared across 8 warps
     (16 output rows per CTA): eliminates L1/L2 thrashing of X at M=4 and precomputes
     group sums `sx` once per CTA instead of per row.
  2. 2-rows-per-warp Memory-Level Parallelism (MLP): each warp issues two independent
     128-bit streaming `ld.global.cs.v4.u32` loads per iteration, reusing the same X
     register vector across both output rows (halving SMEM bandwidth at M=4).
  3. Magic-bias FP16x2 nibble unpacking (`0x64006400`) + register cap (`maxrregcount=64`)
     to guarantee high warp occupancy on Blackwell sm_120 without register spills.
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

// Unpack low 2 nibbles (bits 0..7) of w into float2 via IEEE-754 FP16 magic bias 1024.0
__device__ __forceinline__ float2 unpack2_f2(u32 w_byte) {
    const u32 h2_bits = 0x64006400u | (w_byte & 0x000Fu) | ((w_byte & 0x00F0u) << 12);
    const half2 magic = __floats2half2_rn(1024.0f, 1024.0f);
    const half2 q = __hsub2(*reinterpret_cast<const half2*>(&h2_bits), magic);
    return __half22float2(q);
}

// 8 warps/block (256 threads), 2 output rows per warp => 16 output rows per CTA.
// Each iteration processes K_TILE = 1024 elements (32 lanes * 32 INT4 weights = 32 uint4).
// SMEM stores X[M_FIXED][1024] as half (2KB * M_FIXED -> max 8KB for M=4).
template <int M_FIXED>
__device__ __forceinline__ void int4_gemv_smem_2row(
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
    __shared__ uint4 sX[M_FIXED][128];  // 128 uint4 = 1024 half elements per M row

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;       // 0..7
    const int lane = tid & 31;          // 0..31

    const int n0 = (blockIdx.x * 8 + warp_id) * 2;
    const int n1 = n0 + 1;
    const bool valid0 = (n0 < N);
    const bool valid1 = (n1 < N);

    const int K_u4 = K >> 5;            // K / 32 uint4 vectors per row
    const int num_groups = K / G;
    const int shift_g = __ffs(G) - 1;
    const bool g_is_pow2 = (G & (G - 1)) == 0;

    const uint4* qw_row0 = reinterpret_cast<const uint4*>(QW + (size_t)(valid0 ? n0 : 0) * (K >> 1));
    const uint4* qw_row1 = reinterpret_cast<const uint4*>(QW + (size_t)(valid1 ? n1 : 0) * (K >> 1));
    const half* sc_row0 = SC + (size_t)(valid0 ? n0 : 0) * num_groups;
    const half* zp_row0 = ZP + (size_t)(valid0 ? n0 : 0) * num_groups;
    const half* sc_row1 = SC + (size_t)(valid1 ? n1 : 0) * num_groups;
    const half* zp_row1 = ZP + (size_t)(valid1 ? n1 : 0) * num_groups;

    float acc0[M_FIXED];
    float acc1[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const int total_u4_in_tile = 128;   // 1024 halves = 128 uint4

    for (int u_tile = 0; u_tile < K_u4; u_tile += 32) {
        const int k_tile_start = u_tile << 5;
        const int rem_k = K - k_tile_start;
        const int tile_x_u4 = (rem_k >= 1024) ? 128 : (rem_k >> 3);

        // Cooperatively load X[0..M_FIXED-1, k_tile_start..+1024] into SMEM
        // 256 threads load M_FIXED * 128 uint4 vectors
        const int total_loads = M_FIXED * 128;
        for (int idx = tid; idx < total_loads; idx += 256) {
            const int m = idx >> 7;
            const int c = idx & 127;
            if (c < tile_x_u4) {
                sX[m][c] = reinterpret_cast<const uint4*>(X + (size_t)m * K + k_tile_start)[c];
            }
        }
        __syncthreads();

        const int u = u_tile + lane;
        if (u < K_u4 && valid0) {
            // Issue both 128-bit streaming loads upfront for maximum MLP
            const uint4 qw0 = ld_cs_u4(qw_row0 + u);
            const uint4 qw1 = valid1 ? ld_cs_u4(qw_row1 + u) : make_uint4(0, 0, 0, 0);

            const int k_base = u << 5;
            const int g = g_is_pow2 ? (k_base >> shift_g) : (k_base / G);
            const float sc0 = __half2float(__ldg(sc_row0 + g));
            const float zp0 = __half2float(__ldg(zp_row0 + g));
            const float sc1 = valid1 ? __half2float(__ldg(sc_row1 + g)) : 0.0f;
            const float zp1 = valid1 ? __half2float(__ldg(zp_row1 + g)) : 0.0f;

            const u32 w0[4] = {qw0.x, qw0.y, qw0.z, qw0.w};
            const u32 w1[4] = {qw1.x, qw1.y, qw1.z, qw1.w};

            float dot0[M_FIXED], dot1[M_FIXED], sx[M_FIXED];
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                dot0[m] = 0.0f;
                dot1[m] = 0.0f;
                sx[m] = 0.0f;
            }

            const int smem_col_base = lane << 2;  // 4 uint4s (32 halves) per lane

            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const u32 a = w0[wi];
                const u32 b = w1[wi];
                const float2 a0 = unpack2_f2(a);
                const float2 a1 = unpack2_f2(a >> 8);
                const float2 a2 = unpack2_f2(a >> 16);
                const float2 a3 = unpack2_f2(a >> 24);

                const float2 b0 = unpack2_f2(b);
                const float2 b1 = unpack2_f2(b >> 8);
                const float2 b2 = unpack2_f2(b >> 16);
                const float2 b3 = unpack2_f2(b >> 24);

                #pragma unroll
                for (int m = 0; m < M_FIXED; ++m) {
                    const uint4 xv = sX[m][smem_col_base + wi];
                    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
                    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
                    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));

                    sx[m] += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);

                    dot0[m] = fmaf(a0.x, f0.x, dot0[m]);
                    dot0[m] = fmaf(a0.y, f0.y, dot0[m]);
                    dot0[m] = fmaf(a1.x, f1.x, dot0[m]);
                    dot0[m] = fmaf(a1.y, f1.y, dot0[m]);
                    dot0[m] = fmaf(a2.x, f2.x, dot0[m]);
                    dot0[m] = fmaf(a2.y, f2.y, dot0[m]);
                    dot0[m] = fmaf(a3.x, f3.x, dot0[m]);
                    dot0[m] = fmaf(a3.y, f3.y, dot0[m]);

                    if (valid1) {
                        dot1[m] = fmaf(b0.x, f0.x, dot1[m]);
                        dot1[m] = fmaf(b0.y, f0.y, dot1[m]);
                        dot1[m] = fmaf(b1.x, f1.x, dot1[m]);
                        dot1[m] = fmaf(b1.y, f1.y, dot1[m]);
                        dot1[m] = fmaf(b2.x, f2.x, dot1[m]);
                        dot1[m] = fmaf(b2.y, f2.y, dot1[m]);
                        dot1[m] = fmaf(b3.x, f3.x, dot1[m]);
                        dot1[m] = fmaf(b3.y, f3.y, dot1[m]);
                    }
                }
            }

            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                acc0[m] = fmaf(sc0, fmaf(-zp0, sx[m], dot0[m]), acc0[m]);
                if (valid1) {
                    acc1[m] = fmaf(sc1, fmaf(-zp1, sx[m], dot1[m]), acc1[m]);
                }
            }
        }
        __syncthreads();
    }

    if (valid0) {
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            float t0 = warp_reduce_sum(acc0[m]);
            if (lane == 0) OUT[(size_t)m * N + n0] = __float2half(t0);
        }
    }
    if (valid1) {
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            float t1 = warp_reduce_sum(acc1[m]);
            if (lane == 0) OUT[(size_t)m * N + n1] = __float2half(t1);
        }
    }
}

extern "C" __global__ void int4_gemv_m1(
    const half* __restrict__ X, const u8* __restrict__ QW,
    const half* __restrict__ SC, const half* __restrict__ ZP,
    half* __restrict__ OUT, int M, int N, int K, int G
) { int4_gemv_smem_2row<1>(X, QW, SC, ZP, OUT, M, N, K, G); }

extern "C" __global__ void int4_gemv_m2(
    const half* __restrict__ X, const u8* __restrict__ QW,
    const half* __restrict__ SC, const half* __restrict__ ZP,
    half* __restrict__ OUT, int M, int N, int K, int G
) { int4_gemv_smem_2row<2>(X, QW, SC, ZP, OUT, M, N, K, G); }

extern "C" __global__ void int4_gemv_m3(
    const half* __restrict__ X, const u8* __restrict__ QW,
    const half* __restrict__ SC, const half* __restrict__ ZP,
    half* __restrict__ OUT, int M, int N, int K, int G
) { int4_gemv_smem_2row<3>(X, QW, SC, ZP, OUT, M, N, K, G); }

extern "C" __global__ void int4_gemv_m4(
    const half* __restrict__ X, const u8* __restrict__ QW,
    const half* __restrict__ SC, const half* __restrict__ ZP,
    half* __restrict__ OUT, int M, int N, int K, int G
) { int4_gemv_smem_2row<4>(X, QW, SC, ZP, OUT, M, N, K, G); }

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
        _MOD = compile_cuda_source(CUDA_SRC, name="fused_int4_gemv_g014.cu", maxrregcount=64)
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
        rows_per_block = 16
        grid_x = (N + rows_per_block - 1) // rows_per_block
        fn = _get_fn(f"int4_gemv_m{M}")
        fn((grid_x,), (256,), x_c, qw_c, sc_c, zp_c, out, M, N, K, group_size)
    else:
        warps_per_block = 4
        grid_x = (N + warps_per_block - 1) // warps_per_block
        fn = _get_fn("int4_gemv_generic")
        fn((grid_x, M), (warps_per_block * 32,), x_c, qw_c, sc_c, zp_c, out, M, N, K, group_size)
    return out
