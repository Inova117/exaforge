"""Island 2 Gen 4 (CUDA C++/PTX via NVRTC): Vectorized float4 Sub-Warp/Warp-Shuffle Top-K + Partition-Function Cancellation MoE Router.

Silicon-physics innovations over Triton v2 (g003):
  1. 128-bit coalesced `float4` loads (`LDG.E.128`) with zero shared memory and zero spills:
     - E == 64: 16-lane half-warp per token (2 tokens/warp, 1 float4/lane, 4-step shuffle).
     - E == 128: 32-lane warp per token (1 float4/lane, 5-step shuffle).
     - E == 256: 32-lane warp per token (2 float4/lane, 5-step shuffle).
     - Arbitrary dynamic E (e.g., E=96 or E>256): general warp-per-token kernel.
  2. Local-max + Warp-Shuffle Argmax + Partition-Function Cancellation:
     - Each lane maintains its local max over its r (4 or 8) register values; only the single
       winning lane per step masks its winner and updates its local max.
     - Lane `step` captures the winning `(val, idx)` directly in a scalar register; after K steps,
       lanes `0..K-1` compute `expf(val - max0)` in parallel, warp-reduce the sum, and issue
       ONE coalesced write per output tensor.
"""

import torch

from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source

CUDA_SRC = r"""
#include <cuda_fp16.h>

#define NEG_INF (-3.402823466e+38f)

__device__ __forceinline__ void argmax_reduce_step(
    float& val, int& idx, int offset
) {
    float other_v = __shfl_xor_sync(0xffffffffu, val, offset);
    int other_i = __shfl_xor_sync(0xffffffffu, idx, offset);
    if (other_v > val || (other_v == val && other_i < idx)) {
        val = other_v;
        idx = other_i;
    }
}

// Fast half-warp (16 lanes/token, 2 tokens/warp) kernel for E == 64, K <= 16
extern "C" __global__ void moe_router_e64(
    const float* __restrict__ LOGITS,
    half* __restrict__ WEIGHTS,
    int* __restrict__ INDICES,
    int T,
    int E,
    int K
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = tid >> 4;        // 16 lanes per token
    const int sub_lane = threadIdx.x & 15;
    const int sub_base = threadIdx.x & 16;  // 0 or 16 within warp
    const bool valid = (token < T);

    float v[4] = {NEG_INF, NEG_INF, NEG_INF, NEG_INF};
    int id[4] = {0, 1, 2, 3};

    if (valid) {
        const float4 f = reinterpret_cast<const float4*>(LOGITS + (size_t)token * 64)[sub_lane];
        v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
        const int base = sub_lane << 2;
        id[0] = base + 0; id[1] = base + 1; id[2] = base + 2; id[3] = base + 3;
    }

    // Initial local max over 4 elements
    float loc_v = v[0];
    int loc_p = 0;
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (v[i] > loc_v) { loc_v = v[i]; loc_p = i; }
    }
    int loc_id = id[loc_p];

    float my_top_v = NEG_INF;
    int my_top_id = 0;

    for (int step = 0; step < K; ++step) {
        float win_v = loc_v;
        int win_id = loc_id;
        argmax_reduce_step(win_v, win_id, 8);
        argmax_reduce_step(win_v, win_id, 4);
        argmax_reduce_step(win_v, win_id, 2);
        argmax_reduce_step(win_v, win_id, 1);

        if (sub_lane == step) {
            my_top_v = win_v;
            my_top_id = win_id;
        }
        if (loc_id == win_id && loc_v == win_v) {
            v[loc_p] = NEG_INF;
            loc_v = v[0]; loc_p = 0;
            #pragma unroll
            for (int i = 1; i < 4; ++i) {
                if (v[i] > loc_v) { loc_v = v[i]; loc_p = i; }
            }
            loc_id = id[loc_p];
        }
    }

    const float max0 = __shfl_sync(0xffffffffu, my_top_v, sub_base);
    const float my_e = (sub_lane < K) ? expf(my_top_v - max0) : 0.0f;
    float sum_e = my_e;
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 8);
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 4);
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 2);
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 1);

    if (valid && sub_lane < K) {
        WEIGHTS[(size_t)token * K + sub_lane] = __float2half(my_e / (sum_e + 1e-9f));
        INDICES[(size_t)token * K + sub_lane] = my_top_id;
    }
}

// Fast full-warp (32 lanes/token) kernel for E == 128 (R=4) and E == 256 (R=8), K <= 32
template <int R_PER_LANE>
__device__ __forceinline__ void moe_router_warp_fixed(
    const float* __restrict__ LOGITS,
    half* __restrict__ WEIGHTS,
    int* __restrict__ INDICES,
    int T,
    int E,
    int K
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int token = warp_id;
    const bool valid = (token < T);

    float v[R_PER_LANE];
    int id[R_PER_LANE];

    const float4* row_f4 = reinterpret_cast<const float4*>(LOGITS + (size_t)(valid ? token : 0) * E);

    #pragma unroll
    for (int r = 0; r < R_PER_LANE / 4; ++r) {
        const int f4_idx = r * 32 + lane;
        const float4 f = valid ? row_f4[f4_idx] : make_float4(NEG_INF, NEG_INF, NEG_INF, NEG_INF);
        const int base = f4_idx << 2;
        v[r * 4 + 0] = f.x; id[r * 4 + 0] = base + 0;
        v[r * 4 + 1] = f.y; id[r * 4 + 1] = base + 1;
        v[r * 4 + 2] = f.z; id[r * 4 + 2] = base + 2;
        v[r * 4 + 3] = f.w; id[r * 4 + 3] = base + 3;
    }

    float loc_v = v[0];
    int loc_p = 0;
    #pragma unroll
    for (int i = 1; i < R_PER_LANE; ++i) {
        if (v[i] > loc_v) { loc_v = v[i]; loc_p = i; }
    }
    int loc_id = id[loc_p];

    float my_top_v = NEG_INF;
    int my_top_id = 0;

    for (int step = 0; step < K; ++step) {
        float win_v = loc_v;
        int win_id = loc_id;
        argmax_reduce_step(win_v, win_id, 16);
        argmax_reduce_step(win_v, win_id, 8);
        argmax_reduce_step(win_v, win_id, 4);
        argmax_reduce_step(win_v, win_id, 2);
        argmax_reduce_step(win_v, win_id, 1);

        if (lane == step) {
            my_top_v = win_v;
            my_top_id = win_id;
        }
        if (loc_id == win_id && loc_v == win_v) {
            v[loc_p] = NEG_INF;
            loc_v = v[0]; loc_p = 0;
            #pragma unroll
            for (int i = 1; i < R_PER_LANE; ++i) {
                if (v[i] > loc_v) { loc_v = v[i]; loc_p = i; }
            }
            loc_id = id[loc_p];
        }
    }

    const float max0 = __shfl_sync(0xffffffffu, my_top_v, 0);
    const float my_e = (lane < K) ? expf(my_top_v - max0) : 0.0f;
    float sum_e = my_e;
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 16);
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 8);
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 4);
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 2);
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 1);

    if (valid && lane < K) {
        WEIGHTS[(size_t)token * K + lane] = __float2half(my_e / (sum_e + 1e-9f));
        INDICES[(size_t)token * K + lane] = my_top_id;
    }
}

extern "C" __global__ void moe_router_e128(
    const float* __restrict__ LOGITS, half* __restrict__ WEIGHTS,
    int* __restrict__ INDICES, int T, int E, int K
) { moe_router_warp_fixed<4>(LOGITS, WEIGHTS, INDICES, T, E, K); }

extern "C" __global__ void moe_router_e256(
    const float* __restrict__ LOGITS, half* __restrict__ WEIGHTS,
    int* __restrict__ INDICES, int T, int E, int K
) { moe_router_warp_fixed<8>(LOGITS, WEIGHTS, INDICES, T, E, K); }

// Dynamic general kernel for any arbitrary E (including non-power-of-2 like E=96) and K <= 32
extern "C" __global__ void moe_router_generic(
    const float* __restrict__ LOGITS,
    half* __restrict__ WEIGHTS,
    int* __restrict__ INDICES,
    int T,
    int E,
    int K
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int token = warp_id;
    const bool valid = (token < T);

    const float* row = LOGITS + (size_t)(valid ? token : 0) * E;

    // For E <= 512, hold elements in registers (up to 16 per lane)
    float v[16];
    int n_loc = 0;
    if (valid && E <= 512) {
        for (int c = lane; c < E; c += 32) {
            v[n_loc++] = row[c];
        }
    }

    float my_top_v = NEG_INF;
    int my_top_id = 0;

    if (E <= 512) {
        for (int step = 0; step < K; ++step) {
            float loc_v = NEG_INF;
            int loc_p = -1;
            int loc_id = 0x7fffffff;
            for (int i = 0; i < n_loc; ++i) {
                const int cid = lane + (i << 5);
                if (v[i] > loc_v || (v[i] == loc_v && cid < loc_id)) {
                    loc_v = v[i];
                    loc_p = i;
                    loc_id = cid;
                }
            }
            float win_v = loc_v;
            int win_id = loc_id;
            argmax_reduce_step(win_v, win_id, 16);
            argmax_reduce_step(win_v, win_id, 8);
            argmax_reduce_step(win_v, win_id, 4);
            argmax_reduce_step(win_v, win_id, 2);
            argmax_reduce_step(win_v, win_id, 1);

            if (lane == step) {
                my_top_v = win_v;
                my_top_id = win_id;
            }
            if (loc_p >= 0 && loc_id == win_id) {
                v[loc_p] = NEG_INF;
            }
        }
    } else {
        // Arbitrary E > 512 streaming fallback
        int prev_ids[32];
        for (int step = 0; step < K; ++step) {
            float loc_v = NEG_INF;
            int loc_id = 0x7fffffff;
            if (valid) {
                for (int c = lane; c < E; c += 32) {
                    bool used = false;
                    for (int p = 0; p < step; ++p) {
                        if (prev_ids[p] == c) { used = true; break; }
                    }
                    if (!used) {
                        float x = row[c];
                        if (x > loc_v || (x == loc_v && c < loc_id)) {
                            loc_v = x;
                            loc_id = c;
                        }
                    }
                }
            }
            float win_v = loc_v;
            int win_id = loc_id;
            argmax_reduce_step(win_v, win_id, 16);
            argmax_reduce_step(win_v, win_id, 8);
            argmax_reduce_step(win_v, win_id, 4);
            argmax_reduce_step(win_v, win_id, 2);
            argmax_reduce_step(win_v, win_id, 1);
            prev_ids[step] = win_id;
            if (lane == step) {
                my_top_v = win_v;
                my_top_id = win_id;
            }
        }
    }

    const float max0 = __shfl_sync(0xffffffffu, my_top_v, 0);
    const float my_e = (lane < K) ? expf(my_top_v - max0) : 0.0f;
    float sum_e = my_e;
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 16);
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 8);
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 4);
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 2);
    sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 1);

    if (valid && lane < K) {
        WEIGHTS[(size_t)token * K + lane] = __float2half(my_e / (sum_e + 1e-9f));
        INDICES[(size_t)token * K + lane] = my_top_id;
    }
}
"""

_MOD = None
_FNS = {}


def _get_fn(name: str):
    global _MOD
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="fused_moe_cuda_g004.cu", fast_math=True)
    if name not in _FNS:
        _FNS[name] = _MOD.get_function(name)
    return _FNS[name]


def run_kernel(logits, k: int):
    x_c = logits.contiguous()
    T, E = x_c.shape
    weights = torch.empty((T, k), dtype=torch.float16, device=x_c.device)
    indices = torch.empty((T, k), dtype=torch.int32, device=x_c.device)

    threads = 256
    if E == 64 and k <= 16:
        tokens_per_block = threads // 16  # 16 tokens per block
        grid_x = (T + tokens_per_block - 1) // tokens_per_block
        _get_fn("moe_router_e64")((grid_x,), (threads,), x_c, weights, indices, T, E, k)
    elif E == 128 and k <= 32:
        tokens_per_block = threads // 32  # 8 tokens per block
        grid_x = (T + tokens_per_block - 1) // tokens_per_block
        _get_fn("moe_router_e128")((grid_x,), (threads,), x_c, weights, indices, T, E, k)
    elif E == 256 and k <= 32:
        tokens_per_block = threads // 32  # 8 tokens per block
        grid_x = (T + tokens_per_block - 1) // tokens_per_block
        _get_fn("moe_router_e256")((grid_x,), (threads,), x_c, weights, indices, T, E, k)
    else:
        tokens_per_block = threads // 32
        grid_x = (T + tokens_per_block - 1) // tokens_per_block
        _get_fn("moe_router_generic")((grid_x,), (threads,), x_c, weights, indices, T, E, k)

    return weights, indices
