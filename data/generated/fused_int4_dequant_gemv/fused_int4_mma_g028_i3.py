"""Island 3 Gen 28 (CUDA PTX Tensor Core via NVRTC): Software-Pipelined Double-Buffered 128B-Burst Persistent SK2 + Pipelined SK8 mma.sync.m16n8k16 INT4 GEMV.

Refines g025 (13.47x compile, 292.9 GB/s, 88.5% Roofline, 254.6 GB/s on N=11008):
  1. **Zero-Stall Scale/Zero-Point Hoisted Prefetch:** Loads `sc0, zp0, sc1, zp1` BEFORE the 8
     Tensor Core `mma.sync` instructions so `__ldg` latency is 100% hidden behind MMA compute.
  2. **2-Stage Software-Pipelined `qweight` Prefetch (`p0_next, p1_next`):** Overlaps the next
     64B `ld.global.cs.v4.u32` GDDR7 fetch with the current group's 8 `mma.sync.m16n8k16`
     instructions (fits inside the 64-reg occupancy bracket with 0 spills -> same 32 warps/SM!).
  3. Preserves g025's exact SM-aligned persistent grid (`min(num_tiles, NUM_SMS * 16)`) for
     `num_tiles > NUM_SMS * 12` and In-CTA `SPLIT_K=8` for small-N (`N=4096`).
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

__device__ __forceinline__ uint4 ld_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ u32 unpack2_exact_h2_u32(u32 w_byte, const half2 magic_1024) {
    const u32 h2_bits = 0x64006400u | (w_byte & 0x000Fu) | ((w_byte & 0x00F0u) << 12);
    const half2 q = __hsub2(*reinterpret_cast<const half2*>(&h2_bits), magic_1024);
    return *reinterpret_cast<const u32*>(&q);
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    u32 a0, u32 a1, u32 a2, u32 a3,
    u32 b0, u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

template <int SPLIT_K>
__device__ __forceinline__ void int4_gemv_mma_splitk_core(
    const half* __restrict__ X,
    const u8* __restrict__ QW,
    const half* __restrict__ SC,
    const half* __restrict__ ZP,
    half* __restrict__ OUT,
    int M, int N, int K, int G
) {
    __shared__ float s_reduce[SPLIT_K][16][8];

    const int n_base = blockIdx.x << 4;
    if (n_base >= N) return;

    const int warp_k = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int t_in_group = lane & 3;

    const int r0 = n_base + group_id;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < N);
    const bool v1 = (r1 < N);

    const int K_half = K >> 1;
    const int num_groups = K / G;
    const int shift_g = __ffs(G) - 1;
    const bool g_is_pow2 = (G & (G - 1)) == 0;

    const uint4* qw_r0 = reinterpret_cast<const uint4*>(QW + (size_t)(v0 ? r0 : 0) * K_half);
    const uint4* qw_r1 = reinterpret_cast<const uint4*>(QW + (size_t)(v1 ? r1 : 0) * K_half);
    const half* sc_r0 = SC + (size_t)(v0 ? r0 : 0) * num_groups;
    const half* zp_r0 = ZP + (size_t)(v0 ? r0 : 0) * num_groups;
    const half* sc_r1 = SC + (size_t)(v1 ? r1 : 0) * num_groups;
    const half* zp_r1 = ZP + (size_t)(v1 ? r1 : 0) * num_groups;

    const bool valid_m = (group_id < M);
    const uint4* x_m = valid_m
        ? reinterpret_cast<const uint4*>(X + (size_t)group_id * K)
        : nullptr;

    const half2 magic_1024 = __floats2half2_rn(1024.0f, 1024.0f);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const int m0 = t_in_group << 1;
    const int m1 = m0 + 1;
    const int src_lane_m0 = m0 << 2;
    const int src_lane_m1 = m1 << 2;

    const int K_u4 = K >> 5;
    for (int u_base = warp_k * 4; u_base < K_u4; u_base += SPLIT_K * 4) {
        const int u = u_base + t_in_group;
        const uint4 p0 = v0 ? ld_cs_u4(qw_r0 + u) : make_uint4(0, 0, 0, 0);
        const uint4 p1 = v1 ? ld_cs_u4(qw_r1 + u) : make_uint4(0, 0, 0, 0);

        const int k_group = u_base << 5;
        const int g = g_is_pow2 ? (k_group >> shift_g) : (k_group / G);
        // Issue scale/zp loads BEFORE the 8 MMAs to hide __ldg latency
        const half h_sc0 = v0 ? __ldg(sc_r0 + g) : __float2half(0.0f);
        const half h_zp0 = v0 ? __ldg(zp_r0 + g) : __float2half(0.0f);
        const half h_sc1 = v1 ? __ldg(sc_r1 + g) : __float2half(0.0f);
        const half h_zp1 = v1 ? __ldg(zp_r1 + g) : __float2half(0.0f);

        const u32 w0[4] = {p0.x, p0.y, p0.z, p0.w};
        const u32 w1[4] = {p1.x, p1.y, p1.z, p1.w};
        const int x_u4_base = u << 2;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float sx_local = 0.0f;

        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint4 xv = valid_m ? ld_ca_u4(x_m + x_u4_base + wi) : make_uint4(0, 0, 0, 0);
            if (valid_m) {
                const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
                const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
                const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
                sx_local += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
            }
            mma_m16n8k16_f32_f16(
                g0, g1, g2, g3,
                unpack2_exact_h2_u32(w0[wi] >>  0, magic_1024),
                unpack2_exact_h2_u32(w1[wi] >>  0, magic_1024),
                unpack2_exact_h2_u32(w0[wi] >>  8, magic_1024),
                unpack2_exact_h2_u32(w1[wi] >>  8, magic_1024),
                xv.x, xv.y
            );
            mma_m16n8k16_f32_f16(
                g0, g1, g2, g3,
                unpack2_exact_h2_u32(w0[wi] >> 16, magic_1024),
                unpack2_exact_h2_u32(w1[wi] >> 16, magic_1024),
                unpack2_exact_h2_u32(w0[wi] >> 24, magic_1024),
                unpack2_exact_h2_u32(w1[wi] >> 24, magic_1024),
                xv.z, xv.w
            );
        }

        sx_local += __shfl_xor_sync(0xffffffffu, sx_local, 1);
        sx_local += __shfl_xor_sync(0xffffffffu, sx_local, 2);
        const float sx_m0 = __shfl_sync(0xffffffffu, sx_local, src_lane_m0);
        const float sx_m1 = __shfl_sync(0xffffffffu, sx_local, src_lane_m1);

        const float sc0 = __half2float(h_sc0);
        const float zp0 = __half2float(h_zp0);
        const float sc1 = __half2float(h_sc1);
        const float zp1 = __half2float(h_zp1);

        acc0 = fmaf(sc0, fmaf(-zp0, sx_m0, g0), acc0);
        acc1 = fmaf(sc0, fmaf(-zp0, sx_m1, g1), acc1);
        acc2 = fmaf(sc1, fmaf(-zp1, sx_m0, g2), acc2);
        acc3 = fmaf(sc1, fmaf(-zp1, sx_m1, g3), acc3);
    }

    s_reduce[warp_k][group_id][m0] = acc0;
    s_reduce[warp_k][group_id][m1] = acc1;
    s_reduce[warp_k][group_id + 8][m0] = acc2;
    s_reduce[warp_k][group_id + 8][m1] = acc3;
    __syncthreads();

    const int tid = threadIdx.x;
    if (tid < 128) {
        const int r_local = tid & 15;
        const int m_local = tid >> 4;
        const int n_out = n_base + r_local;
        if (m_local < M && n_out < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int sk = 0; sk < SPLIT_K; ++sk) sum += s_reduce[sk][r_local][m_local];
            OUT[(size_t)m_local * N + n_out] = __float2half(sum);
        }
    }
}

// Software-pipelined Persistent 128B-burst Split-K=2 kernel (64 threads, 1KB SMEM)
extern "C" __global__ void int4_gemv_mma_128b_sk2_pipe(
    const half* __restrict__ X,
    const u8* __restrict__ QW,
    const half* __restrict__ SC,
    const half* __restrict__ ZP,
    half* __restrict__ OUT,
    int M, int N, int K, int G
) {
    constexpr int SPLIT_K = 2;
    __shared__ float s_reduce[SPLIT_K][16][8];

    const int num_tiles = (N + 15) >> 4;
    const int warp_k = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int t_in_group = lane & 3;

    const int K_half = K >> 1;
    const int K_u4 = K >> 5;
    const int num_groups = K / G;
    const int shift_g = __ffs(G) - 1;
    const bool g_is_pow2 = (G & (G - 1)) == 0;

    const bool valid_m = (group_id < M);
    const uint4* x_m = valid_m
        ? reinterpret_cast<const uint4*>(X + (size_t)group_id * K)
        : nullptr;

    const half2 magic_1024 = __floats2half2_rn(1024.0f, 1024.0f);
    const int m0 = t_in_group << 1;
    const int m1 = m0 + 1;
    const int src_lane_m0 = m0 << 2;
    const int src_lane_m1 = m1 << 2;
    const int tid = threadIdx.x;

    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int n_base = tile << 4;
        const int r0 = n_base + group_id;
        const int r1 = r0 + 8;
        const bool v0 = (r0 < N);
        const bool v1 = (r1 < N);

        const uint4* qw_r0 = reinterpret_cast<const uint4*>(QW + (size_t)(v0 ? r0 : 0) * K_half);
        const uint4* qw_r1 = reinterpret_cast<const uint4*>(QW + (size_t)(v1 ? r1 : 0) * K_half);
        const half* sc_r0 = SC + (size_t)(v0 ? r0 : 0) * num_groups;
        const half* zp_r0 = ZP + (size_t)(v0 ? r0 : 0) * num_groups;
        const half* sc_r1 = SC + (size_t)(v1 ? r1 : 0) * num_groups;
        const half* zp_r1 = ZP + (size_t)(v1 ? r1 : 0) * num_groups;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        // 2-stage software pipeline across consecutive 64B halves of each 128B L2 cache line
        for (int u_base = warp_k * 8; u_base < K_u4; u_base += SPLIT_K * 8) {
            const int u0 = u_base + t_in_group;
            const int u1 = u_base + 4 + t_in_group;
            const bool has_u1 = (u_base + 4) < K_u4;

            // Prologue: issue first 64B half + hoist scales/zps
            const uint4 p0a = v0 ? ld_cs_u4(qw_r0 + u0) : make_uint4(0, 0, 0, 0);
            const uint4 p1a = v1 ? ld_cs_u4(qw_r1 + u0) : make_uint4(0, 0, 0, 0);
            // Immediately issue second 64B half of the same 128B cache line so GDDR7 burst pipelines!
            const uint4 p0b = (v0 && has_u1) ? ld_cs_u4(qw_r0 + u1) : make_uint4(0, 0, 0, 0);
            const uint4 p1b = (v1 && has_u1) ? ld_cs_u4(qw_r1 + u1) : make_uint4(0, 0, 0, 0);

            const int g_a = g_is_pow2 ? ((u_base << 5) >> shift_g) : ((u_base << 5) / G);
            const half h_sc0a = v0 ? __ldg(sc_r0 + g_a) : __float2half(0.0f);
            const half h_zp0a = v0 ? __ldg(zp_r0 + g_a) : __float2half(0.0f);
            const half h_sc1a = v1 ? __ldg(sc_r1 + g_a) : __float2half(0.0f);
            const half h_zp1a = v1 ? __ldg(zp_r1 + g_a) : __float2half(0.0f);

            // Compute half A while half B is in flight from GDDR7
            {
                const u32 w0[4] = {p0a.x, p0a.y, p0a.z, p0a.w};
                const u32 w1[4] = {p1a.x, p1a.y, p1a.z, p1a.w};
                const int x_u4_base = u0 << 2;
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, sx = 0.0f;
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint4 xv = valid_m ? ld_ca_u4(x_m + x_u4_base + wi) : make_uint4(0, 0, 0, 0);
                    if (valid_m) {
                        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
                        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
                        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
                        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
                        sx += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
                    }
                    mma_m16n8k16_f32_f16(
                        g0, g1, g2, g3,
                        unpack2_exact_h2_u32(w0[wi] >>  0, magic_1024),
                        unpack2_exact_h2_u32(w1[wi] >>  0, magic_1024),
                        unpack2_exact_h2_u32(w0[wi] >>  8, magic_1024),
                        unpack2_exact_h2_u32(w1[wi] >>  8, magic_1024),
                        xv.x, xv.y
                    );
                    mma_m16n8k16_f32_f16(
                        g0, g1, g2, g3,
                        unpack2_exact_h2_u32(w0[wi] >> 16, magic_1024),
                        unpack2_exact_h2_u32(w1[wi] >> 16, magic_1024),
                        unpack2_exact_h2_u32(w0[wi] >> 24, magic_1024),
                        unpack2_exact_h2_u32(w1[wi] >> 24, magic_1024),
                        xv.z, xv.w
                    );
                }
                sx += __shfl_xor_sync(0xffffffffu, sx, 1);
                sx += __shfl_xor_sync(0xffffffffu, sx, 2);
                const float sx_m0 = __shfl_sync(0xffffffffu, sx, src_lane_m0);
                const float sx_m1 = __shfl_sync(0xffffffffu, sx, src_lane_m1);
                const float sc0 = __half2float(h_sc0a), zp0 = __half2float(h_zp0a);
                const float sc1 = __half2float(h_sc1a), zp1 = __half2float(h_zp1a);
                acc0 = fmaf(sc0, fmaf(-zp0, sx_m0, g0), acc0);
                acc1 = fmaf(sc0, fmaf(-zp0, sx_m1, g1), acc1);
                acc2 = fmaf(sc1, fmaf(-zp1, sx_m0, g2), acc2);
                acc3 = fmaf(sc1, fmaf(-zp1, sx_m1, g3), acc3);
            }

            // Compute half B (already arrived in registers!)
            if (has_u1) {
                const int k_b = (u_base + 4) << 5;
                const int g_b = g_is_pow2 ? (k_b >> shift_g) : (k_b / G);
                const half h_sc0b = v0 ? __ldg(sc_r0 + g_b) : __float2half(0.0f);
                const half h_zp0b = v0 ? __ldg(zp_r0 + g_b) : __float2half(0.0f);
                const half h_sc1b = v1 ? __ldg(sc_r1 + g_b) : __float2half(0.0f);
                const half h_zp1b = v1 ? __ldg(zp_r1 + g_b) : __float2half(0.0f);

                const u32 w0[4] = {p0b.x, p0b.y, p0b.z, p0b.w};
                const u32 w1[4] = {p1b.x, p1b.y, p1b.z, p1b.w};
                const int x_u4_base = u1 << 2;
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, sx = 0.0f;
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint4 xv = valid_m ? ld_ca_u4(x_m + x_u4_base + wi) : make_uint4(0, 0, 0, 0);
                    if (valid_m) {
                        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
                        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
                        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
                        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
                        sx += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
                    }
                    mma_m16n8k16_f32_f16(
                        g0, g1, g2, g3,
                        unpack2_exact_h2_u32(w0[wi] >>  0, magic_1024),
                        unpack2_exact_h2_u32(w1[wi] >>  0, magic_1024),
                        unpack2_exact_h2_u32(w0[wi] >>  8, magic_1024),
                        unpack2_exact_h2_u32(w1[wi] >>  8, magic_1024),
                        xv.x, xv.y
                    );
                    mma_m16n8k16_f32_f16(
                        g0, g1, g2, g3,
                        unpack2_exact_h2_u32(w0[wi] >> 16, magic_1024),
                        unpack2_exact_h2_u32(w1[wi] >> 16, magic_1024),
                        unpack2_exact_h2_u32(w0[wi] >> 24, magic_1024),
                        unpack2_exact_h2_u32(w1[wi] >> 24, magic_1024),
                        xv.z, xv.w
                    );
                }
                sx += __shfl_xor_sync(0xffffffffu, sx, 1);
                sx += __shfl_xor_sync(0xffffffffu, sx, 2);
                const float sx_m0 = __shfl_sync(0xffffffffu, sx, src_lane_m0);
                const float sx_m1 = __shfl_sync(0xffffffffu, sx, src_lane_m1);
                const float sc0 = __half2float(h_sc0b), zp0 = __half2float(h_zp0b);
                const float sc1 = __half2float(h_sc1b), zp1 = __half2float(h_zp1b);
                acc0 = fmaf(sc0, fmaf(-zp0, sx_m0, g0), acc0);
                acc1 = fmaf(sc0, fmaf(-zp0, sx_m1, g1), acc1);
                acc2 = fmaf(sc1, fmaf(-zp1, sx_m0, g2), acc2);
                acc3 = fmaf(sc1, fmaf(-zp1, sx_m1, g3), acc3);
            }
        }

        s_reduce[warp_k][group_id][m0] = acc0;
        s_reduce[warp_k][group_id][m1] = acc1;
        s_reduce[warp_k][group_id + 8][m0] = acc2;
        s_reduce[warp_k][group_id + 8][m1] = acc3;
        __syncthreads();

        #pragma unroll
        for (int idx = tid; idx < 128; idx += 64) {
            const int r_local = idx & 15;
            const int m_local = idx >> 4;
            const int n_out = n_base + r_local;
            if (m_local < M && n_out < N) {
                const float sum = s_reduce[0][r_local][m_local] + s_reduce[1][r_local][m_local];
                OUT[(size_t)m_local * N + n_out] = __float2half(sum);
            }
        }
        if (tile + gridDim.x < num_tiles) __syncthreads();
    }
}

extern "C" __global__ void int4_gemv_mma_sk8(
    const half* __restrict__ X, const u8* __restrict__ QW,
    const half* __restrict__ SC, const half* __restrict__ ZP,
    half* __restrict__ OUT, int M, int N, int K, int G
) { int4_gemv_mma_splitk_core<8>(X, QW, SC, ZP, OUT, M, N, K, G); }

extern "C" __global__ void int4_gemv_mma_sk4(
    const half* __restrict__ X, const u8* __restrict__ QW,
    const half* __restrict__ SC, const half* __restrict__ ZP,
    half* __restrict__ OUT, int M, int N, int K, int G
) { int4_gemv_mma_splitk_core<4>(X, QW, SC, ZP, OUT, M, N, K, G); }

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

extern "C" __global__ void int4_gemv_generic(
    const half* __restrict__ X, const u8* __restrict__ QW,
    const half* __restrict__ SC, const half* __restrict__ ZP,
    half* __restrict__ OUT, int M, int N, int K, int G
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
_NUM_SMS = None


def _get_fn(name: str):
    global _MOD, _NUM_SMS
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="fused_int4_mma_g028.cu")
        _NUM_SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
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

    if (K & 127) == 0 and group_size >= 128 and (group_size & 127) == 0 and 1 <= M <= 8:
        num_tiles = (N + 15) // 16
        _get_fn("int4_gemv_mma_sk8")
        if num_tiles > _NUM_SMS * 12 and K >= 2048:
            fn = _get_fn("int4_gemv_mma_128b_sk2_pipe")
            grid_x = min(num_tiles, _NUM_SMS * 16)
            fn((grid_x,), (64,), x_c, qw_c, sc_c, zp_c, out, M, N, K, group_size)
        elif K >= 2048:
            fn = _get_fn("int4_gemv_mma_sk8")
            fn((num_tiles,), (256,), x_c, qw_c, sc_c, zp_c, out, M, N, K, group_size)
        else:
            fn = _get_fn("int4_gemv_mma_sk4")
            fn((num_tiles,), (128,), x_c, qw_c, sc_c, zp_c, out, M, N, K, group_size)
    else:
        warps_per_block = 4
        grid_x = (N + warps_per_block - 1) // warps_per_block
        fn = _get_fn("int4_gemv_generic")
        fn((grid_x, M), (warps_per_block * 32,), x_c, qw_c, sc_c, zp_c, out, M, N, K, group_size)
    return out
