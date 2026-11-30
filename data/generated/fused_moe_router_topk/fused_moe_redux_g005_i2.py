"""Island 2 Gen 5 (CUDA PTX Hardware Redux via NVRTC): redux.sync.max.u32 + Order-Preserving IEEE-754 Bijection + Register Shift-Sort MoE Router.

Breakthrough silicon-physics innovations over g004:
  1. Diagnosed 80-SHFL MIO-pipe bottleneck in g004 (5 butterfly shuffles x 2 values x 8 steps).
  2. Order-preserving IEEE-754 float<->uint32 bijection (`f2ord`/`ord2f`) enables Blackwell's
     dedicated single-instruction hardware warp reduction `redux.sync.max.u32` + `__ballot_sync`:
     cuts warp shuffles 10x (from 80 SHFLs down to 8 SHFLs per token!).
  3. Zero-array pure scalar register sorting networks (2-elem for E=64, 4-elem for E=128,
     dual 4-elem halves for E=256) with O(1) shift-register pop: zero local memory spills,
     zero inner-loop rescans, 100% coalesced 64-bit/128-bit loads.
  4. Reuses `partition_fn_cancellation_moe` (parallel lane 0..K-1 expf + 3-step shuffle sum).
"""

import torch

from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source

CUDA_SRC = r"""
#include <cuda_fp16.h>

typedef unsigned int u32;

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

// E == 64: 1 warp (32 lanes) per token, 1 float2 (2 floats) per lane -> 256B coalesced load
extern "C" __global__ void moe_redux_e64(
    const float* __restrict__ LOGITS,
    half* __restrict__ WEIGHTS,
    int* __restrict__ INDICES,
    int T,
    int K
) {
    const int token = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const bool valid = (token < T);

    u32 v0 = 0u, v1 = 0u;
    int i0 = lane << 1;
    int i1 = i0 + 1;
    if (valid) {
        const float2 f = reinterpret_cast<const float2*>(LOGITS + (size_t)token * 64)[lane];
        v0 = f2ord(f.x);
        v1 = f2ord(f.y);
        cswap_desc(v0, i0, v1, i1);
    }

    u32 my_top_ord = 0u;
    int my_top_id = 0;

    for (int step = 0; step < K; ++step) {
        const u32 win_ord = warp_reduce_max_u32(v0);
        const u32 win_mask = __ballot_sync(0xffffffffu, v0 == win_ord);
        const int win_lane = __ffs(win_mask) - 1;
        const int win_id = __shfl_sync(0xffffffffu, i0, win_lane);

        if (lane == step) {
            my_top_ord = win_ord;
            my_top_id = win_id;
        }
        if (lane == win_lane) {
            v0 = v1; i0 = i1;
            v1 = 0u;
        }
    }

    finish_softmax_store(my_top_ord, my_top_id, lane, token, K, valid, WEIGHTS, INDICES);
}

// E == 128: 1 warp (32 lanes) per token, 1 float4 (4 floats) per lane -> 512B coalesced load
extern "C" __global__ void moe_redux_e128(
    const float* __restrict__ LOGITS,
    half* __restrict__ WEIGHTS,
    int* __restrict__ INDICES,
    int T,
    int K
) {
    const int token = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const bool valid = (token < T);

    u32 v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
    int base = lane << 2;
    int i0 = base, i1 = base + 1, i2 = base + 2, i3 = base + 3;
    if (valid) {
        const float4 f = reinterpret_cast<const float4*>(LOGITS + (size_t)token * 128)[lane];
        v0 = f2ord(f.x); v1 = f2ord(f.y); v2 = f2ord(f.z); v3 = f2ord(f.w);
        sort4_desc(v0, i0, v1, i1, v2, i2, v3, i3);
    }

    u32 my_top_ord = 0u;
    int my_top_id = 0;

    for (int step = 0; step < K; ++step) {
        const u32 win_ord = warp_reduce_max_u32(v0);
        const u32 win_mask = __ballot_sync(0xffffffffu, v0 == win_ord);
        const int win_lane = __ffs(win_mask) - 1;
        const int win_id = __shfl_sync(0xffffffffu, i0, win_lane);

        if (lane == step) {
            my_top_ord = win_ord;
            my_top_id = win_id;
        }
        if (lane == win_lane) {
            v0 = v1; i0 = i1;
            v1 = v2; i1 = i2;
            v2 = v3; i2 = i3;
            v3 = 0u;
        }
    }

    finish_softmax_store(my_top_ord, my_top_id, lane, token, K, valid, WEIGHTS, INDICES);
}

// E == 256: 1 warp (32 lanes) per token, 2 float4 (8 floats) per lane -> 1024B coalesced load
// Dual 4-element sorted shift registers (a0..a3, b0..b3) -> O(1) top pop with 0 arrays/spills!
extern "C" __global__ void moe_redux_e256(
    const float* __restrict__ LOGITS,
    half* __restrict__ WEIGHTS,
    int* __restrict__ INDICES,
    int T,
    int K
) {
    const int token = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const bool valid = (token < T);

    u32 a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    u32 b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
    int ia0 = lane << 2, ia1 = ia0 + 1, ia2 = ia0 + 2, ia3 = ia0 + 3;
    int ib0 = 128 + (lane << 2), ib1 = ib0 + 1, ib2 = ib0 + 2, ib3 = ib0 + 3;

    if (valid) {
        const float4* row_f4 = reinterpret_cast<const float4*>(LOGITS + (size_t)token * 256);
        const float4 fa = row_f4[lane];
        const float4 fb = row_f4[lane + 32];
        a0 = f2ord(fa.x); a1 = f2ord(fa.y); a2 = f2ord(fa.z); a3 = f2ord(fa.w);
        b0 = f2ord(fb.x); b1 = f2ord(fb.y); b2 = f2ord(fb.z); b3 = f2ord(fb.w);
        sort4_desc(a0, ia0, a1, ia1, a2, ia2, a3, ia3);
        sort4_desc(b0, ib0, b1, ib1, b2, ib2, b3, ib3);
    }

    u32 my_top_ord = 0u;
    int my_top_id = 0;

    for (int step = 0; step < K; ++step) {
        const bool pick_a = (a0 > b0) || (a0 == b0 && ia0 < ib0);
        const u32 cur_v = pick_a ? a0 : b0;
        const int cur_i = pick_a ? ia0 : ib0;

        const u32 win_ord = warp_reduce_max_u32(cur_v);
        const u32 win_mask = __ballot_sync(0xffffffffu, cur_v == win_ord);
        const int win_lane = __ffs(win_mask) - 1;
        const int win_id = __shfl_sync(0xffffffffu, cur_i, win_lane);

        if (lane == step) {
            my_top_ord = win_ord;
            my_top_id = win_id;
        }
        if (lane == win_lane) {
            if (pick_a) {
                a0 = a1; ia0 = ia1; a1 = a2; ia1 = ia2; a2 = a3; ia2 = ia3; a3 = 0u;
            } else {
                b0 = b1; ib0 = ib1; b1 = b2; ib1 = ib2; b2 = b3; ib2 = ib3; b3 = 0u;
            }
        }
    }

    finish_softmax_store(my_top_ord, my_top_id, lane, token, K, valid, WEIGHTS, INDICES);
}

// General dynamic kernel for arbitrary E (including non-power-of-2 like E=96, or E>256)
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
        _MOD = compile_cuda_source(CUDA_SRC, name="fused_moe_redux_g005.cu", fast_math=True)
    if name not in _FNS:
        _FNS[name] = _MOD.get_function(name)
    return _FNS[name]


def run_kernel(logits, k: int):
    x_c = logits.contiguous()
    T, E = x_c.shape
    weights = torch.empty((T, k), dtype=torch.float16, device=x_c.device)
    indices = torch.empty((T, k), dtype=torch.int32, device=x_c.device)

    threads = 256  # 8 warps = 8 tokens per CTA
    tokens_per_block = threads // 32
    grid_x = (T + tokens_per_block - 1) // tokens_per_block

    if E == 64 and k <= 32:
        _get_fn("moe_redux_e64")((grid_x,), (threads,), x_c, weights, indices, T, k)
    elif E == 128 and k <= 32:
        _get_fn("moe_redux_e128")((grid_x,), (threads,), x_c, weights, indices, T, k)
    elif E == 256 and k <= 32:
        _get_fn("moe_redux_e256")((grid_x,), (threads,), x_c, weights, indices, T, k)
    else:
        _get_fn("moe_redux_generic")((grid_x,), (threads,), x_c, weights, indices, T, E, k)

    return weights, indices
