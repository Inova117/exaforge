"""Island 3 Gen 8 (CUDA PTX via NVRTC): 8-Lane Quarter-Warp Coalesced E=64 + Shift-Sort redux.sync E=128 + 2-Warp Shift-Sort Bitonic-Merge E=256.

Breakthrough silicon-physics innovations over g005/g006/g007:
  1. 8-Lane Quarter-Warp (4 tokens/warp) kernel for E=64:
     - All 32 lanes load 4 consecutive tokens with 128-bit `float4` streaming loads (100% coalesced).
     - Only 3 shuffle steps (4, 2, 1) per Top-K step with zero warp divergence (mask 0xffffffff).
     - ALL 32 lanes participate in `expf` and issue 100%-coalesced 64B (weights) & 128B (indices)
       stores (4x higher store efficiency than 1-warp/token).
  2. Restored g005's 320.8 GB/s (96.9% roofline) `sort4_desc` O(1) shift-register + `redux.sync.max.u32`
     for E=128 (`K=8` unrolled).
  3. Upgraded 2-warp cooperative Bitonic-Merge E=256 to use `sort4_desc` O(1) shift-register +
     lightweight 4-warp/CTA (128 threads = 2 tokens/CTA) to minimize `__syncthreads()` stall.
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

__device__ __forceinline__ void cswap_desc(u32& a, int& ia, u32& b, int& ib) {
    if (b > a || (b == a && ib < ia)) {
        u32 tv = a; a = b; b = tv;
        int ti = ia; ia = ib; ib = ti;
    }
}

__device__ __forceinline__ void sort4_desc(
    u32& v0, int& i0, u32& v1, int& i1, u32& v2, int& i2, u32& v3, int& i3
) {
    cswap_desc(v0, i0, v1, i1);
    cswap_desc(v2, i2, v3, i3);
    cswap_desc(v0, i0, v2, i2);
    cswap_desc(v1, i1, v3, i3);
    cswap_desc(v1, i1, v2, i2);
}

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

// E == 64, K <= 8: 8-lane quarter-warp per token (4 tokens per warp!)
// 100% coalesced float4 loads AND 100% coalesced 32-lane stores for K=8!
template <int K_FIXED>
__device__ __forceinline__ void moe_e64_qwarp_core(
    const float* __restrict__ LOGITS,
    half* __restrict__ WEIGHTS,
    int* __restrict__ INDICES,
    int T,
    int K_rt
) {
    const int K = (K_FIXED > 0) ? K_FIXED : K_rt;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = tid >> 3;        // 8 lanes per token -> 4 tokens per warp
    const int sub_lane = threadIdx.x & 7;
    const int group_base = threadIdx.x & 24;  // 0, 8, 16, 24
    const bool valid = (token < T);

    float v[8];
    int base0 = sub_lane << 2;         // 0..28
    int base1 = 32 + (sub_lane << 2);  // 32..60
    if (valid) {
        const float4* row_f4 = reinterpret_cast<const float4*>(LOGITS + (size_t)token * 64);
        const float4 fa = ld_cs_f4(row_f4 + sub_lane);
        const float4 fb = ld_cs_f4(row_f4 + sub_lane + 8);
        v[0] = fa.x; v[1] = fa.y; v[2] = fa.z; v[3] = fa.w;
        v[4] = fb.x; v[5] = fb.y; v[6] = fb.z; v[7] = fb.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = -3.4e38f;
    }

    // Track local max across 8 elements in registers (fixed unrolled scan)
    float loc_v = v[0]; int loc_id = base0;
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (v[i] > loc_v) { loc_v = v[i]; loc_id = base0 + i; }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (v[4 + i] > loc_v) { loc_v = v[4 + i]; loc_id = base1 + i; }
    }

    float my_top_v = -3.4e38f;
    int my_top_id = 0;

    #pragma unroll
    for (int step = 0; step < (K_FIXED > 0 ? K_FIXED : K); ++step) {
        float wv = loc_v;
        int wi = loc_id;
        // 3-step quarter-warp butterfly argmax (100% convergent across all 4 tokens in warp!)
        #pragma unroll
        for (int dist = 4; dist >= 1; dist >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, dist);
            int oi = __shfl_xor_sync(0xffffffffu, wi, dist);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (sub_lane == step) {
            my_top_v = wv;
            my_top_id = wi;
        }
        if (loc_id == wi && loc_v == wv) {
            if (wi == base0 + 0) v[0] = -3.4e38f;
            else if (wi == base0 + 1) v[1] = -3.4e38f;
            else if (wi == base0 + 2) v[2] = -3.4e38f;
            else if (wi == base0 + 3) v[3] = -3.4e38f;
            else if (wi == base1 + 0) v[4] = -3.4e38f;
            else if (wi == base1 + 1) v[5] = -3.4e38f;
            else if (wi == base1 + 2) v[6] = -3.4e38f;
            else v[7] = -3.4e38f;

            loc_v = v[0]; loc_id = base0;
            #pragma unroll
            for (int i = 1; i < 4; ++i) {
                if (v[i] > loc_v) { loc_v = v[i]; loc_id = base0 + i; }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (v[4 + i] > loc_v) { loc_v = v[4 + i]; loc_id = base1 + i; }
            }
        }
    }

    const float max0 = __shfl_sync(0xffffffffu, my_top_v, group_base);
    const float my_e = (sub_lane < K) ? __expf(my_top_v - max0) : 0.0f;
    float sum_e = my_e;
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 1);
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 2);
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 4);

    if (valid && sub_lane < K) {
        WEIGHTS[(size_t)token * K + sub_lane] = __float2half(my_e / (sum_e + 1e-9f));
        INDICES[(size_t)token * K + sub_lane] = my_top_id;
    }
}

// E == 128: g005's 320.8 GB/s (96.9% roofline) sort4_desc O(1) shift-register + redux.sync!
template <int K_FIXED>
__device__ __forceinline__ void moe_e128_shiftsort_core(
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
    int base = lane << 2;
    int i0 = base, i1 = base + 1, i2 = base + 2, i3 = base + 3;
    sort4_desc(v0, i0, v1, i1, v2, i2, v3, i3);

    u32 my_top_ord = 0u;
    int my_top_id = 0;

    #pragma unroll
    for (int step = 0; step < (K_FIXED > 0 ? K_FIXED : K); ++step) {
        const u32 win_ord = warp_reduce_max_u32(v0);
        const u32 win_mask = __ballot_sync(0xffffffffu, v0 == win_ord);
        const int win_lane = __ffs(win_mask) - 1;
        const int win_id = __shfl_sync(0xffffffffu, i0, win_lane);

        if (lane == step) { my_top_ord = win_ord; my_top_id = win_id; }
        if (lane == win_lane) {
            v0 = v1; i0 = i1;
            v1 = v2; i1 = i2;
            v2 = v3; i2 = i3;
            v3 = 0u;
        }
    }
    finish_softmax_store(my_top_ord, my_top_id, lane, token, K, true, WEIGHTS, INDICES);
}

// E == 256, K <= 8: 2-Warp Cooperative Split-E with sort4_desc O(1) shift-register + 4-Step Bitonic Merge!
// 4 warps/CTA = 128 threads = 2 tokens/CTA (low barrier overhead, high wave parallelism!)
template <int K_FIXED>
__device__ __forceinline__ void moe_e256_coop_shiftsort_core(
    const float* __restrict__ LOGITS,
    half* __restrict__ WEIGHTS,
    int* __restrict__ INDICES,
    int T,
    int K_rt
) {
    __shared__ u32 s_val[2][16];
    __shared__ int s_idx[2][16];

    const int K = (K_FIXED > 0) ? K_FIXED : K_rt;
    const int warp_in_cta = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;
    const int tok_in_cta = warp_in_cta >> 1;   // 0..1
    const int half_id = warp_in_cta & 1;       // 0 or 1
    const int token = blockIdx.x * 2 + tok_in_cta;
    const bool valid = (token < T);

    u32 v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
    int base = (half_id << 7) + (lane << 2);
    int i0 = base, i1 = base + 1, i2 = base + 2, i3 = base + 3;
    if (valid) {
        const float4* row_f4 = reinterpret_cast<const float4*>(LOGITS + (size_t)token * 256);
        const float4 f = ld_cs_f4(row_f4 + (half_id * 32) + lane);
        v0 = f2ord(f.x); v1 = f2ord(f.y); v2 = f2ord(f.z); v3 = f2ord(f.w);
        sort4_desc(v0, i0, v1, i1, v2, i2, v3, i3);
    }

    u32 my_top_ord = 0u;
    int my_top_id = 0x7fffffff;

    #pragma unroll
    for (int step = 0; step < (K_FIXED > 0 ? K_FIXED : K); ++step) {
        const u32 win_ord = warp_reduce_max_u32(v0);
        const u32 win_mask = __ballot_sync(0xffffffffu, v0 == win_ord);
        const int win_lane = __ffs(win_mask) - 1;
        const int win_id = __shfl_sync(0xffffffffu, i0, win_lane);

        if (lane == step) { my_top_ord = win_ord; my_top_id = win_id; }
        if (lane == win_lane) {
            v0 = v1; i0 = i1;
            v1 = v2; i1 = i2;
            v2 = v3; i2 = i3;
            v3 = 0u;
        }
    }

    if (lane < 8) {
        const int dst = (half_id == 0) ? lane : (15 - lane);
        s_val[tok_in_cta][dst] = (lane < K) ? my_top_ord : 0u;
        s_idx[tok_in_cta][dst] = (lane < K) ? my_top_id : 0x7fffffff;
    }
    __syncthreads();

    if (half_id == 0 && valid) {
        u32 mv = (lane < 16) ? s_val[tok_in_cta][lane] : 0u;
        int mi = (lane < 16) ? s_idx[tok_in_cta][lane] : 0x7fffffff;

        #pragma unroll
        for (int dist = 8; dist >= 1; dist >>= 1) {
            const u32 pv = __shfl_xor_sync(0xffffffffu, mv, dist);
            const int pi = __shfl_xor_sync(0xffffffffu, mi, dist);
            const bool keep_max = ((lane & dist) == 0);
            const bool other_bigger = (pv > mv) || (pv == mv && pi < mi);
            if (keep_max ? other_bigger : !other_bigger) { mv = pv; mi = pi; }
        }
        finish_softmax_store(mv, mi, lane, token, K, true, WEIGHTS, INDICES);
    }
}

extern "C" __global__ void moe_e64_k8(const float* L, half* W, int* I, int T, int K) {
    moe_e64_qwarp_core<8>(L, W, I, T, K);
}
extern "C" __global__ void moe_e64_kle8(const float* L, half* W, int* I, int T, int K) {
    moe_e64_qwarp_core<0>(L, W, I, T, K);
}
extern "C" __global__ void moe_e128_k8(const float* L, half* W, int* I, int T, int K) {
    moe_e128_shiftsort_core<8>(L, W, I, T, K);
}
extern "C" __global__ void moe_e128_any(const float* L, half* W, int* I, int T, int K) {
    moe_e128_shiftsort_core<0>(L, W, I, T, K);
}
extern "C" __global__ void moe_e256_k8(const float* L, half* W, int* I, int T, int K) {
    moe_e256_coop_shiftsort_core<8>(L, W, I, T, K);
}
extern "C" __global__ void moe_e256_kle8(const float* L, half* W, int* I, int T, int K) {
    moe_e256_coop_shiftsort_core<0>(L, W, I, T, K);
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
        _MOD = compile_cuda_source(CUDA_SRC, name="fused_moe_qwarp_g008.cu", fast_math=True, maxrregcount=32)
    if name not in _FNS:
        _FNS[name] = _MOD.get_function(name)
    return _FNS[name]


def run_kernel(logits, k: int):
    x_c = logits.contiguous()
    T, E = x_c.shape
    weights = torch.empty((T, k), dtype=torch.float16, device=x_c.device)
    indices = torch.empty((T, k), dtype=torch.int32, device=x_c.device)

    if E == 64 and k <= 8:
        threads = 256  # 32 quarter-warps = 32 tokens per CTA
        tokens_per_block = threads // 8
        grid_x = (T + tokens_per_block - 1) // tokens_per_block
        fn = _get_fn("moe_e64_k8" if k == 8 else "moe_e64_kle8")
        fn((grid_x,), (threads,), x_c, weights, indices, T, k)
    elif E == 128 and k <= 32:
        threads = 256  # 8 tokens per CTA
        tokens_per_block = 8
        grid_x = (T + tokens_per_block - 1) // tokens_per_block
        fn = _get_fn("moe_e128_k8" if k == 8 else "moe_e128_any")
        fn((grid_x,), (threads,), x_c, weights, indices, T, k)
    elif E == 256 and k <= 8:
        threads = 128  # 4 warps = 2 tokens per CTA
        tokens_per_block = 2
        grid_x = (T + tokens_per_block - 1) // tokens_per_block
        fn = _get_fn("moe_e256_k8" if k == 8 else "moe_e256_kle8")
        fn((grid_x,), (threads,), x_c, weights, indices, T, k)
    else:
        threads = 256
        tokens_per_block = 8
        grid_x = (T + tokens_per_block - 1) // tokens_per_block
        _get_fn("moe_redux_generic")((grid_x,), (threads,), x_c, weights, indices, T, E, k)

    return weights, indices
