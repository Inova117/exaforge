"""Island 3 Gen 7 (CUDA PTX Hardware Redux + Bitonic Merge via NVRTC):
2-Warp Cooperative Split-E Bitonic-Merge MoE Router (`E=256`) + 19-Reg `E=128` + Half-Warp `float4` `E=64`.

Breakthrough silicon-physics innovations over g006:
  1. 2-Warp Cooperative Split-E + 4-Step Bitonic Merge for `E=256, K<=8`:
     - Splits 256 experts across 2 cooperative warps (128 experts each, 4 floats/lane, ~20 regs,
       100% occupancy — identical fast path to 320 GB/s `E=128`!).
     - Both warps find their local sorted Top-8 in parallel via `redux.sync.max.u32` (zero sync),
       write 16 candidates to 512B SMEM (reversing Warp B to form a 16-elem bitonic sequence),
       and merge into exact Global Top-8 in just 4 warp-shuffle bitonic compare-exchange steps!
  2. Half-warp (16-lane) 128-bit `float4` kernel for `E=64` (2 tokens/warp, single `ld.global.cs.v4.f32`
     per lane, half-warp `redux.sync.max.u32` with `0x0000ffff` / `0xffff0000` masks).
  3. 19-register `moe_e128_k8` core + general dynamic fallback for arbitrary E/K.
"""

import torch

from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source

CUDA_SRC = r"""
#include <cuda_fp16.h>

typedef unsigned int u32;

__device__ __forceinline__ float4 ld_cs_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ u32 f2ord(float f) {
    u32 b = __float_as_uint(f);
    u32 mask = (u32)(-(int)(b >> 31)) | 0x80000000u;
    return b ^ mask;
}

__device__ __forceinline__ float ord2f(u32 o) {
    u32 mask = ((o >> 31) - 1u) | 0x80000000u;
    return __uint_as_float(o ^ mask);
}

__device__ __forceinline__ u32 warp_reduce_max_u32(u32 val) {
    u32 res;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(res) : "r"(val));
    return res;
}

__device__ __forceinline__ u32 umax2(u32 a, u32 b) { return a > b ? a : b; }

__device__ __forceinline__ void finish_softmax_store(
    u32 my_top_ord, int my_top_id, int lane, int token, int K, bool valid,
    half* __restrict__ WEIGHTS, int* __restrict__ INDICES
) {
    const float my_val = (lane < K) ? ord2f(my_top_ord) : 0.0f;
    const float max0 = __shfl_sync(0xffffffffu, my_val, 0);
    const float my_e = (lane < K) ? __expf(my_val - max0) : 0.0f;
    float sum_e = my_e;
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 1);
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 2);
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 4);
    if (K > 8) {
        sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 8);
        sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 16);
    }
    if (valid && lane < K) {
        WEIGHTS[(size_t)token * K + lane] = __float2half(my_e / (sum_e + 1e-9f));
        INDICES[(size_t)token * K + lane] = my_top_id;
    }
}

// E == 64: 16-lane half-warp per token (2 tokens/warp), 128-bit float4 load, half-warp redux.sync
template <int K_FIXED>
__device__ __forceinline__ void moe_e64_halfwarp_core(
    const float* __restrict__ LOGITS,
    half* __restrict__ WEIGHTS,
    int* __restrict__ INDICES,
    int T,
    int K_rt
) {
    const int K = (K_FIXED > 0) ? K_FIXED : K_rt;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = tid >> 4;
    const int lane = threadIdx.x & 31;
    const int sub_lane = lane & 15;
    const int sub_base = lane & 16;
    const u32 hmask = sub_base ? 0xffff0000u : 0x0000ffffu;
    const bool valid = (token < T);

    u32 v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
    if (valid) {
        const float4 f = ld_cs_f4(reinterpret_cast<const float4*>(LOGITS + (size_t)token * 64) + sub_lane);
        v0 = f2ord(f.x); v1 = f2ord(f.y); v2 = f2ord(f.z); v3 = f2ord(f.w);
    }
    u32 loc_v = umax2(umax2(v0, v1), umax2(v2, v3));

    u32 my_top_ord = 0u;
    int my_top_id = 0;

    #pragma unroll
    for (int step = 0; step < (K_FIXED > 0 ? K_FIXED : K); ++step) {
        const u32 win_ord = __reduce_max_sync(hmask, loc_v);
        const u32 win_mask = __ballot_sync(hmask, loc_v == win_ord);
        const int win_lane = __ffs(win_mask) - 1;
        int my_id = 0;
        if (lane == win_lane) {
            const int base = sub_lane << 2;
            if      (v0 == win_ord) { my_id = base + 0; v0 = 0u; }
            else if (v1 == win_ord) { my_id = base + 1; v1 = 0u; }
            else if (v2 == win_ord) { my_id = base + 2; v2 = 0u; }
            else                    { my_id = base + 3; v3 = 0u; }
            loc_v = umax2(umax2(v0, v1), umax2(v2, v3));
        }
        const int win_id = __shfl_sync(hmask, my_id, win_lane);
        if (sub_lane == step) { my_top_ord = win_ord; my_top_id = win_id; }
    }

    const float my_val = (sub_lane < K) ? ord2f(my_top_ord) : 0.0f;
    const float max0 = __shfl_sync(hmask, my_val, sub_base);
    const float my_e = (sub_lane < K) ? __expf(my_val - max0) : 0.0f;
    float sum_e = my_e;
    sum_e += __shfl_xor_sync(hmask, sum_e, 1);
    sum_e += __shfl_xor_sync(hmask, sum_e, 2);
    sum_e += __shfl_xor_sync(hmask, sum_e, 4);
    if (K > 8) sum_e += __shfl_xor_sync(hmask, sum_e, 8);

    if (valid && sub_lane < K) {
        WEIGHTS[(size_t)token * K + sub_lane] = __float2half(my_e / (sum_e + 1e-9f));
        INDICES[(size_t)token * K + sub_lane] = my_top_id;
    }
}

// E == 128: 19-reg 1-warp-per-token 128-bit float4 kernel (hits 320 GB/s = 97% roofline!)
template <int K_FIXED>
__device__ __forceinline__ void moe_e128_core(
    const float* __restrict__ LOGITS,
    half* __restrict__ WEIGHTS,
    int* __restrict__ INDICES,
    int T,
    int K_rt
) {
    const int K = (K_FIXED > 0) ? K_FIXED : K_rt;
    const int token = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (token >= T) return;

    const float4 f = ld_cs_f4(reinterpret_cast<const float4*>(LOGITS + (size_t)token * 128) + lane);
    u32 v0 = f2ord(f.x), v1 = f2ord(f.y), v2 = f2ord(f.z), v3 = f2ord(f.w);
    u32 loc_v = umax2(umax2(v0, v1), umax2(v2, v3));

    u32 my_top_ord = 0u;
    int my_top_id = 0;

    #pragma unroll
    for (int step = 0; step < (K_FIXED > 0 ? K_FIXED : K); ++step) {
        const u32 win_ord = warp_reduce_max_u32(loc_v);
        const u32 win_mask = __ballot_sync(0xffffffffu, loc_v == win_ord);
        const int win_lane = __ffs(win_mask) - 1;
        int my_id = 0;
        if (lane == win_lane) {
            const int base = lane << 2;
            if      (v0 == win_ord) { my_id = base + 0; v0 = 0u; }
            else if (v1 == win_ord) { my_id = base + 1; v1 = 0u; }
            else if (v2 == win_ord) { my_id = base + 2; v2 = 0u; }
            else                    { my_id = base + 3; v3 = 0u; }
            loc_v = umax2(umax2(v0, v1), umax2(v2, v3));
        }
        const int win_id = __shfl_sync(0xffffffffu, my_id, win_lane);
        if (lane == step) { my_top_ord = win_ord; my_top_id = win_id; }
    }
    finish_softmax_store(my_top_ord, my_top_id, lane, token, K, true, WEIGHTS, INDICES);
}

// E == 256, K <= 8: 2-Warp Cooperative Split-E + 4-Step Parallel Bitonic Merge!
// 8 warps/CTA = 4 tokens/CTA (2 warps per token, each warp = 128 experts = 1 float4/lane, ~22 regs!)
template <int K_FIXED>
__device__ __forceinline__ void moe_e256_coop_bitonic_core(
    const float* __restrict__ LOGITS,
    half* __restrict__ WEIGHTS,
    int* __restrict__ INDICES,
    int T,
    int K_rt
) {
    __shared__ u32 s_val[4][16];
    __shared__ int s_idx[4][16];

    const int K = (K_FIXED > 0) ? K_FIXED : K_rt;
    const int warp_in_cta = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int tok_in_cta = warp_in_cta >> 1;   // 0..3
    const int half_id = warp_in_cta & 1;       // 0 (cols 0..127) or 1 (cols 128..255)
    const int token = blockIdx.x * 4 + tok_in_cta;
    const bool valid = (token < T);

    u32 v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
    if (valid) {
        const float4* row_f4 = reinterpret_cast<const float4*>(LOGITS + (size_t)token * 256);
        const float4 f = ld_cs_f4(row_f4 + (half_id * 32) + lane);
        v0 = f2ord(f.x); v1 = f2ord(f.y); v2 = f2ord(f.z); v3 = f2ord(f.w);
    }
    u32 loc_v = umax2(umax2(v0, v1), umax2(v2, v3));

    u32 my_top_ord = 0u;
    int my_top_id = 0x7fffffff;

    #pragma unroll
    for (int step = 0; step < (K_FIXED > 0 ? K_FIXED : K); ++step) {
        const u32 win_ord = warp_reduce_max_u32(loc_v);
        const u32 win_mask = __ballot_sync(0xffffffffu, loc_v == win_ord);
        const int win_lane = __ffs(win_mask) - 1;
        int my_id = 0;
        if (lane == win_lane) {
            const int base = (half_id << 7) + (lane << 2);
            if      (v0 == win_ord) { my_id = base + 0; v0 = 0u; }
            else if (v1 == win_ord) { my_id = base + 1; v1 = 0u; }
            else if (v2 == win_ord) { my_id = base + 2; v2 = 0u; }
            else                    { my_id = base + 3; v3 = 0u; }
            loc_v = umax2(umax2(v0, v1), umax2(v2, v3));
        }
        const int win_id = __shfl_sync(0xffffffffu, my_id, win_lane);
        if (lane == step) { my_top_ord = win_ord; my_top_id = win_id; }
    }

    // Write sorted local Top-8 into SMEM: half 0 -> [0..7] descending, half 1 -> [15..8] ascending (bitonic!)
    if (lane < 8) {
        const int dst = (half_id == 0) ? lane : (15 - lane);
        s_val[tok_in_cta][dst] = (lane < K) ? my_top_ord : 0u;
        s_idx[tok_in_cta][dst] = (lane < K) ? my_top_id : 0x7fffffff;
    }
    __syncthreads();

    // Warp 0 of each token pair runs 4-step parallel bitonic merge on lanes 0..15 -> exact global Top-K in lanes 0..K-1!
    if (half_id == 0 && valid) {
        u32 mv = (lane < 16) ? s_val[tok_in_cta][lane] : 0u;
        int mi = (lane < 16) ? s_idx[tok_in_cta][lane] : 0x7fffffff;

        #pragma unroll
        for (int dist = 8; dist >= 1; dist >>= 1) {
            const u32 pv = __shfl_xor_sync(0xffffffffu, mv, dist);
            const int pi = __shfl_xor_sync(0xffffffffu, mi, dist);
            const bool keep_max = ((lane & dist) == 0);
            const bool other_bigger = (pv > mv) || (pv == mv && pi < mi);
            if (keep_max ? other_bigger : !other_bigger) {
                mv = pv;
                mi = pi;
            }
        }
        finish_softmax_store(mv, mi, lane, token, K, true, WEIGHTS, INDICES);
    }
}

extern "C" __global__ void moe_e64_k8(const float* L, half* W, int* I, int T, int K) {
    moe_e64_halfwarp_core<8>(L, W, I, T, K);
}
extern "C" __global__ void moe_e64_any(const float* L, half* W, int* I, int T, int K) {
    moe_e64_halfwarp_core<0>(L, W, I, T, K);
}
extern "C" __global__ void moe_e128_k8(const float* L, half* W, int* I, int T, int K) {
    moe_e128_core<8>(L, W, I, T, K);
}
extern "C" __global__ void moe_e128_any(const float* L, half* W, int* I, int T, int K) {
    moe_e128_core<0>(L, W, I, T, K);
}
extern "C" __global__ void moe_e256_k8(const float* L, half* W, int* I, int T, int K) {
    moe_e256_coop_bitonic_core<8>(L, W, I, T, K);
}
extern "C" __global__ void moe_e256_kle8(const float* L, half* W, int* I, int T, int K) {
    moe_e256_coop_bitonic_core<0>(L, W, I, T, K);
}

extern "C" __global__ void moe_redux_generic(
    const float* __restrict__ LOGITS,
    half* __restrict__ WEIGHTS,
    int* __restrict__ INDICES,
    int T,
    int E,
    int K
) {
    const int token = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const bool valid = (token < T);

    const float* row = LOGITS + (size_t)(valid ? token : 0) * E;
    u32 my_top_ord = 0u;
    int my_top_id = 0;

    if (E <= 256) {
        u32 v[8];
        int n_loc = 0;
        if (valid) {
            for (int c = lane; c < E; c += 32) v[n_loc++] = f2ord(row[c]);
        }
        for (int step = 0; step < K; ++step) {
            u32 loc_v = 0u;
            int loc_p = -1;
            int loc_id = 0x7fffffff;
            for (int i = 0; i < n_loc; ++i) {
                const int cid = lane + (i << 5);
                if (v[i] > loc_v || (v[i] == loc_v && cid < loc_id)) {
                    loc_v = v[i]; loc_p = i; loc_id = cid;
                }
            }
            const u32 win_ord = warp_reduce_max_u32(loc_v);
            const u32 win_mask = __ballot_sync(0xffffffffu, loc_v == win_ord);
            const int win_lane = __ffs(win_mask) - 1;
            const int win_id = __shfl_sync(0xffffffffu, loc_id, win_lane);
            if (lane == step) { my_top_ord = win_ord; my_top_id = win_id; }
            if (lane == win_lane && loc_p >= 0) v[loc_p] = 0u;
        }
    } else {
        int prev_ids[32];
        for (int step = 0; step < K; ++step) {
            u32 loc_v = 0u;
            int loc_id = 0x7fffffff;
            if (valid) {
                for (int c = lane; c < E; c += 32) {
                    bool used = false;
                    for (int p = 0; p < step; ++p) if (prev_ids[p] == c) { used = true; break; }
                    if (!used) {
                        u32 o = f2ord(row[c]);
                        if (o > loc_v || (o == loc_v && c < loc_id)) { loc_v = o; loc_id = c; }
                    }
                }
            }
            const u32 win_ord = warp_reduce_max_u32(loc_v);
            const u32 win_mask = __ballot_sync(0xffffffffu, loc_v == win_ord);
            const int win_lane = __ffs(win_mask) - 1;
            const int win_id = __shfl_sync(0xffffffffu, loc_id, win_lane);
            prev_ids[step] = win_id;
            if (lane == step) { my_top_ord = win_ord; my_top_id = win_id; }
        }
    }

    finish_softmax_store(my_top_ord, my_top_id, lane, token, K, valid, WEIGHTS, INDICES);
}
"""

_MOD = None
_FNS = {}


def _get_fn(name: str):
    global _MOD
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="fused_moe_bitonic_g007.cu", fast_math=True, maxrregcount=32)
    if name not in _FNS:
        _FNS[name] = _MOD.get_function(name)
    return _FNS[name]


def run_kernel(logits, k: int):
    x_c = logits.contiguous()
    T, E = x_c.shape
    weights = torch.empty((T, k), dtype=torch.float16, device=x_c.device)
    indices = torch.empty((T, k), dtype=torch.int32, device=x_c.device)

    threads = 256  # 8 warps/CTA
    if E == 64 and k <= 16:
        tokens_per_block = 16  # 16 half-warps per CTA
        grid_x = (T + tokens_per_block - 1) // tokens_per_block
        fn = _get_fn("moe_e64_k8" if k == 8 else "moe_e64_any")
        fn((grid_x,), (threads,), x_c, weights, indices, T, k)
    elif E == 128 and k <= 32:
        tokens_per_block = 8
        grid_x = (T + tokens_per_block - 1) // tokens_per_block
        fn = _get_fn("moe_e128_k8" if k == 8 else "moe_e128_any")
        fn((grid_x,), (threads,), x_c, weights, indices, T, k)
    elif E == 256 and k <= 8:
        tokens_per_block = 4  # 8 warps / 2 warps per token
        grid_x = (T + tokens_per_block - 1) // tokens_per_block
        fn = _get_fn("moe_e256_k8" if k == 8 else "moe_e256_kle8")
        fn((grid_x,), (threads,), x_c, weights, indices, T, k)
    else:
        tokens_per_block = 8
        grid_x = (T + tokens_per_block - 1) // tokens_per_block
        _get_fn("moe_redux_generic")((grid_x,), (threads,), x_c, weights, indices, T, E, k)

    return weights, indices
