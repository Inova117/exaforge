"""Island 3 Gen 27 (CUDA C++/PTX via NVRTC): Exact-FP32 512B-Coalesced 2-Stage Pipelined LOP3 INT4 GEMV/GEMM.

Fixes g026's FP16 intermediate rounding on extreme (sigma=8.0) OOD distributions by reusing
the already-converted `float2` activations from `sx` directly in exact FP32 `fmaf` (zero extra
X conversion cost, exact FP32 precision, 100% 512B coalesced HBM bursts, 2-stage prefetch,
zero SMEM, zero `__syncthreads()`).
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

// Single-instruction LOP3.B32 (0xEA = (a & b) | c) Marlin-style INT4 -> FP16(1024+q) unpack
__device__ __forceinline__ u32 lop3_and_or(u32 a, u32 b, u32 c) {
    u32 d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float2 unpack_lo4_hi4_f2(u32 q_shifted, const half2 magic_1024) {
    u32 bits = lop3_and_or(q_shifted, 0x000F000Fu, 0x64006400u);
    half2 q = __hsub2(*reinterpret_cast<const half2*>(&bits), magic_1024);
    return __half22float2(q);
}

__device__ __forceinline__ void load_x8_f2(
    const uint4 xv,
    float2& x04, float2& x15, float2& x26, float2& x37,
    float& sx
) {
    // xv.x=(x0,x1), xv.y=(x2,x3), xv.z=(x4,x5), xv.w=(x6,x7)
    const float2 a01 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
    const float2 a23 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
    const float2 a45 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
    const float2 a67 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
    x04 = make_float2(a01.x, a45.x);
    x15 = make_float2(a01.y, a45.y);
    x26 = make_float2(a23.x, a67.x);
    x37 = make_float2(a23.y, a67.y);
    sx += (a01.x + a01.y) + (a23.x + a23.y) + (a45.x + a45.y) + (a67.x + a67.y);
}

__device__ __forceinline__ float dot8_q_x_exact_fp32(
    u32 w_word,
    const float2 x04, const float2 x15, const float2 x26, const float2 x37,
    const half2 magic_1024
) {
    const float2 q04 = unpack_lo4_hi4_f2(w_word,       magic_1024);
    const float2 q15 = unpack_lo4_hi4_f2(w_word >> 4,  magic_1024);
    const float2 q26 = unpack_lo4_hi4_f2(w_word >> 8,  magic_1024);
    const float2 q37 = unpack_lo4_hi4_f2(w_word >> 12, magic_1024);

    float s0 = fmaf(q04.x, x04.x, fmaf(q04.y, x04.y, fmaf(q15.x, x15.x, q15.y * x15.y)));
    float s1 = fmaf(q26.x, x26.x, fmaf(q26.y, x26.y, fmaf(q37.x, x37.x, q37.y * x37.y)));
    return s0 + s1;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

// ============================================================================
// KERNEL 1: 512B-Coalesced 2-Stage Register-Pipelined Persistent Warp-Per-Row
// ============================================================================
template <int M_VAL, int R_PER_WARP>
__device__ __forceinline__ void int4_gemv_512b_pipelined_core(
    const half* __restrict__ X,
    const u8* __restrict__ QW,
    const half* __restrict__ SC,
    const half* __restrict__ ZP,
    half* __restrict__ OUT,
    int N, int K, int G
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_cta;
    const int global_warp = blockIdx.x * warps_per_cta + warp_in_cta;

    const int K_half = K >> 1;
    const int K_u4 = K >> 5;
    const int num_iters = K_u4 >> 5;
    const int num_groups = K / G;
    const int shift_g = __ffs(G) - 1;
    const bool g_is_pow2 = (G & (G - 1)) == 0;
    const int num_row_groups = (N + R_PER_WARP - 1) / R_PER_WARP;

    const half2 magic_1024 = __floats2half2_rn(1024.0f, 1024.0f);

    const uint4* x_ptrs[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        x_ptrs[m] = reinterpret_cast<const uint4*>(X + (size_t)m * K);
    }

    for (int rg = global_warp; rg < num_row_groups; rg += total_warps) {
        const int r_base = rg * R_PER_WARP;
        const uint4* qw_r[R_PER_WARP];
        const half* sc_r[R_PER_WARP];
        const half* zp_r[R_PER_WARP];
        bool valid_r[R_PER_WARP];

        #pragma unroll
        for (int r = 0; r < R_PER_WARP; ++r) {
            const int row = r_base + r;
            valid_r[r] = (row < N);
            const size_t safe_row = valid_r[r] ? (size_t)row : 0;
            qw_r[r] = reinterpret_cast<const uint4*>(QW + safe_row * K_half);
            sc_r[r] = SC + safe_row * num_groups;
            zp_r[r] = ZP + safe_row * num_groups;
        }

        float acc[M_VAL][R_PER_WARP];
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            #pragma unroll
            for (int r = 0; r < R_PER_WARP; ++r) {
                acc[m][r] = 0.0f;
            }
        }

        if (num_iters > 0) {
            uint4 p_curr[R_PER_WARP];
            #pragma unroll
            for (int r = 0; r < R_PER_WARP; ++r) {
                p_curr[r] = valid_r[r] ? ld_cs_u4(qw_r[r] + lane) : make_uint4(0, 0, 0, 0);
            }

            for (int it = 0; it < num_iters; ++it) {
                uint4 p_next[R_PER_WARP];
                const int next_u = ((it + 1) << 5) + lane;
                if (it + 1 < num_iters) {
                    #pragma unroll
                    for (int r = 0; r < R_PER_WARP; ++r) {
                        p_next[r] = valid_r[r] ? ld_cs_u4(qw_r[r] + next_u) : make_uint4(0, 0, 0, 0);
                    }
                }

                const int u = (it << 5) + lane;
                const int k_elem = u << 5;
                const int g = g_is_pow2 ? (k_elem >> shift_g) : (k_elem / G);
                const int x_u4_base = u << 2;

                float sc_v[R_PER_WARP];
                float zp_v[R_PER_WARP];
                #pragma unroll
                for (int r = 0; r < R_PER_WARP; ++r) {
                    sc_v[r] = valid_r[r] ? __half2float(__ldg(sc_r[r] + g)) : 0.0f;
                    zp_v[r] = valid_r[r] ? __half2float(__ldg(zp_r[r] + g)) : 0.0f;
                }

                #pragma unroll
                for (int m = 0; m < M_VAL; ++m) {
                    const uint4 xv0 = ld_ca_u4(x_ptrs[m] + x_u4_base + 0);
                    const uint4 xv1 = ld_ca_u4(x_ptrs[m] + x_u4_base + 1);
                    const uint4 xv2 = ld_ca_u4(x_ptrs[m] + x_u4_base + 2);
                    const uint4 xv3 = ld_ca_u4(x_ptrs[m] + x_u4_base + 3);

                    float sx = 0.0f;
                    float2 x0_04, x0_15, x0_26, x0_37;
                    float2 x1_04, x1_15, x1_26, x1_37;
                    float2 x2_04, x2_15, x2_26, x2_37;
                    float2 x3_04, x3_15, x3_26, x3_37;

                    load_x8_f2(xv0, x0_04, x0_15, x0_26, x0_37, sx);
                    load_x8_f2(xv1, x1_04, x1_15, x1_26, x1_37, sx);
                    load_x8_f2(xv2, x2_04, x2_15, x2_26, x2_37, sx);
                    load_x8_f2(xv3, x3_04, x3_15, x3_26, x3_37, sx);

                    #pragma unroll
                    for (int r = 0; r < R_PER_WARP; ++r) {
                        float dot_q = 0.0f;
                        dot_q += dot8_q_x_exact_fp32(p_curr[r].x, x0_04, x0_15, x0_26, x0_37, magic_1024);
                        dot_q += dot8_q_x_exact_fp32(p_curr[r].y, x1_04, x1_15, x1_26, x1_37, magic_1024);
                        dot_q += dot8_q_x_exact_fp32(p_curr[r].z, x2_04, x2_15, x2_26, x2_37, magic_1024);
                        dot_q += dot8_q_x_exact_fp32(p_curr[r].w, x3_04, x3_15, x3_26, x3_37, magic_1024);
                        acc[m][r] = fmaf(sc_v[r], fmaf(-zp_v[r], sx, dot_q), acc[m][r]);
                    }
                }

                if (it + 1 < num_iters) {
                    #pragma unroll
                    for (int r = 0; r < R_PER_WARP; ++r) {
                        p_curr[r] = p_next[r];
                    }
                }
            }
        }

        const int u_rem = (num_iters << 5) + lane;
        if (u_rem < K_u4) {
            const int k_elem = u_rem << 5;
            const int g = g_is_pow2 ? (k_elem >> shift_g) : (k_elem / G);
            const int x_u4_base = u_rem << 2;
            uint4 p_rem[R_PER_WARP];
            float sc_v[R_PER_WARP];
            float zp_v[R_PER_WARP];
            #pragma unroll
            for (int r = 0; r < R_PER_WARP; ++r) {
                p_rem[r] = valid_r[r] ? ld_cs_u4(qw_r[r] + u_rem) : make_uint4(0, 0, 0, 0);
                sc_v[r] = valid_r[r] ? __half2float(__ldg(sc_r[r] + g)) : 0.0f;
                zp_v[r] = valid_r[r] ? __half2float(__ldg(zp_r[r] + g)) : 0.0f;
            }
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                const uint4 xv0 = ld_ca_u4(x_ptrs[m] + x_u4_base + 0);
                const uint4 xv1 = ld_ca_u4(x_ptrs[m] + x_u4_base + 1);
                const uint4 xv2 = ld_ca_u4(x_ptrs[m] + x_u4_base + 2);
                const uint4 xv3 = ld_ca_u4(x_ptrs[m] + x_u4_base + 3);
                float sx = 0.0f;
                float2 x0_04, x0_15, x0_26, x0_37;
                float2 x1_04, x1_15, x1_26, x1_37;
                float2 x2_04, x2_15, x2_26, x2_37;
                float2 x3_04, x3_15, x3_26, x3_37;
                load_x8_f2(xv0, x0_04, x0_15, x0_26, x0_37, sx);
                load_x8_f2(xv1, x1_04, x1_15, x1_26, x1_37, sx);
                load_x8_f2(xv2, x2_04, x2_15, x2_26, x2_37, sx);
                load_x8_f2(xv3, x3_04, x3_15, x3_26, x3_37, sx);
                #pragma unroll
                for (int r = 0; r < R_PER_WARP; ++r) {
                    float dot_q = 0.0f;
                    dot_q += dot8_q_x_exact_fp32(p_rem[r].x, x0_04, x0_15, x0_26, x0_37, magic_1024);
                    dot_q += dot8_q_x_exact_fp32(p_rem[r].y, x1_04, x1_15, x1_26, x1_37, magic_1024);
                    dot_q += dot8_q_x_exact_fp32(p_rem[r].z, x2_04, x2_15, x2_26, x2_37, magic_1024);
                    dot_q += dot8_q_x_exact_fp32(p_rem[r].w, x3_04, x3_15, x3_26, x3_37, magic_1024);
                    acc[m][r] = fmaf(sc_v[r], fmaf(-zp_v[r], sx, dot_q), acc[m][r]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            #pragma unroll
            for (int r = 0; r < R_PER_WARP; ++r) {
                float total = warp_reduce_sum(acc[m][r]);
                if (lane == 0 && valid_r[r]) {
                    OUT[(size_t)m * N + (r_base + r)] = __float2half(total);
                }
            }
        }
    }
}

extern "C" __global__ void int4_512b_m1_r1(const half* X, const u8* QW, const half* SC, const half* ZP, half* OUT, int N, int K, int G) {
    int4_gemv_512b_pipelined_core<1, 1>(X, QW, SC, ZP, OUT, N, K, G);
}
extern "C" __global__ void int4_512b_m1_r2(const half* X, const u8* QW, const half* SC, const half* ZP, half* OUT, int N, int K, int G) {
    int4_gemv_512b_pipelined_core<1, 2>(X, QW, SC, ZP, OUT, N, K, G);
}
extern "C" __global__ void int4_512b_m2_r1(const half* X, const u8* QW, const half* SC, const half* ZP, half* OUT, int N, int K, int G) {
    int4_gemv_512b_pipelined_core<2, 1>(X, QW, SC, ZP, OUT, N, K, G);
}
extern "C" __global__ void int4_512b_m3_r1(const half* X, const u8* QW, const half* SC, const half* ZP, half* OUT, int N, int K, int G) {
    int4_gemv_512b_pipelined_core<3, 1>(X, QW, SC, ZP, OUT, N, K, G);
}
extern "C" __global__ void int4_512b_m4_r1(const half* X, const u8* QW, const half* SC, const half* ZP, half* OUT, int N, int K, int G) {
    int4_gemv_512b_pipelined_core<4, 1>(X, QW, SC, ZP, OUT, N, K, G);
}

// ============================================================================
// KERNEL 2: 2-Stage Pipelined 128B-Burst Tensor Core MMA for M in {4..8}
// ============================================================================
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

extern "C" __global__ void int4_gemv_mma_pipe_sk2_pers(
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
    const uint4* x_m = valid_m ? reinterpret_cast<const uint4*>(X + (size_t)group_id * K) : nullptr;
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

        for (int u_base = warp_k * 8; u_base < K_u4; u_base += SPLIT_K * 8) {
            const int ub0 = u_base;
            const int ub1 = u_base + 4;
            const uint4 p0_a = (v0 && ub0 < K_u4) ? ld_cs_u4(qw_r0 + ub0 + t_in_group) : make_uint4(0, 0, 0, 0);
            const uint4 p1_a = (v1 && ub0 < K_u4) ? ld_cs_u4(qw_r1 + ub0 + t_in_group) : make_uint4(0, 0, 0, 0);
            const uint4 p0_b = (v0 && ub1 < K_u4) ? ld_cs_u4(qw_r0 + ub1 + t_in_group) : make_uint4(0, 0, 0, 0);
            const uint4 p1_b = (v1 && ub1 < K_u4) ? ld_cs_u4(qw_r1 + ub1 + t_in_group) : make_uint4(0, 0, 0, 0);

            #pragma unroll
            for (int lp = 0; lp < 2; ++lp) {
                const int ub = (lp == 0) ? ub0 : ub1;
                if (ub < K_u4) {
                    const uint4 p0 = (lp == 0) ? p0_a : p0_b;
                    const uint4 p1 = (lp == 0) ? p1_a : p1_b;
                    const int u = ub + t_in_group;
                    const int k_group = ub << 5;
                    const int g = g_is_pow2 ? (k_group >> shift_g) : (k_group / G);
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

                    const float sc0 = v0 ? __half2float(__ldg(sc_r0 + g)) : 0.0f;
                    const float zp0 = v0 ? __half2float(__ldg(zp_r0 + g)) : 0.0f;
                    const float sc1 = v1 ? __half2float(__ldg(sc_r1 + g)) : 0.0f;
                    const float zp1 = v1 ? __half2float(__ldg(zp_r1 + g)) : 0.0f;

                    acc0 = fmaf(sc0, fmaf(-zp0, sx_m0, g0), acc0);
                    acc1 = fmaf(sc0, fmaf(-zp0, sx_m1, g1), acc1);
                    acc2 = fmaf(sc1, fmaf(-zp1, sx_m0, g2), acc2);
                    acc3 = fmaf(sc1, fmaf(-zp1, sx_m1, g3), acc3);
                }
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
        _MOD = compile_cuda_source(CUDA_SRC, name="fused_int4_datacenter_g027.cu")
        _NUM_SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    if name not in _FNS:
        _FNS[name] = _MOD.get_function(name)
    return _FNS[name]


def run_kernel(x, qweight, scales, zeros, group_size: int):
    x_c = x if x.is_contiguous() else x.contiguous()
    qw_c = qweight if qweight.is_contiguous() else qweight.contiguous()
    sc_c = scales if scales.is_contiguous() else scales.contiguous()
    zp_c = zeros if zeros.is_contiguous() else zeros.contiguous()
    M, K = x_c.shape
    N = qw_c.shape[0]
    out = torch.empty((M, N), dtype=torch.float16, device=x_c.device)

    if (K & 31) == 0 and group_size >= 32 and (group_size & 31) == 0 and 1 <= M <= 3:
        _get_fn("int4_512b_m1_r1")
        warps_per_cta = 4
        if M == 1:
            if N >= _NUM_SMS * 64:
                fn = _get_fn("int4_512b_m1_r2")
                row_groups = (N + 1) // 2
            else:
                fn = _get_fn("int4_512b_m1_r1")
                row_groups = N
        elif M == 2:
            fn = _get_fn("int4_512b_m2_r1")
            row_groups = N
        else:
            fn = _get_fn("int4_512b_m3_r1")
            row_groups = N

        total_ctas = (row_groups + warps_per_cta - 1) // warps_per_cta
        grid_x = min(total_ctas, _NUM_SMS * 8)
        fn((grid_x,), (warps_per_cta * 32,), x_c, qw_c, sc_c, zp_c, out, N, K, group_size)
    elif (K & 127) == 0 and group_size >= 128 and (group_size & 127) == 0 and 4 <= M <= 8:
        _get_fn("int4_gemv_mma_pipe_sk2_pers")
        num_tiles = (N + 15) // 16
        grid_x = min(num_tiles, _NUM_SMS * 16)
        fn = _get_fn("int4_gemv_mma_pipe_sk2_pers")
        fn((grid_x,), (64,), x_c, qw_c, sc_c, zp_c, out, M, N, K, group_size)
    else:
        warps_per_block = 4
        grid_x = (N + warps_per_block - 1) // warps_per_block
        fn = _get_fn("int4_gemv_generic")
        fn((grid_x, M), (warps_per_block * 32,), x_c, qw_c, sc_c, zp_c, out, M, N, K, group_size)
    return out
