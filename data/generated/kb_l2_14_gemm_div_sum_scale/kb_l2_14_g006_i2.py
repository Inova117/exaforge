"""Gen 6 (Island 2 — CUDA C++/PTX via NVRTC FP32): Zero-Atomic 4x-Unrolled SMEM-Reduced 128-bit Column-Sum + Warp-Shuffle GEMV.

Silicon-physics innovations over g005:
  1. Eliminates `torch.zeros` launch and global `atomicAdd` overhead: each 8-warp CTA
     (256 threads) cooperatively reduces 32 float4s (128 columns) across all N rows with
     4x-unrolled 128-bit `ld.global.cs.v4.f32` MLP and a single SMEM epilogue write!
  2. Pairs with 4-warps/CTA 128-bit `float4` warp-shuffle GEMV.
"""

import torch

from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source

CUDA_SRC = r"""
__device__ __forceinline__ float4 ld_cs_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

extern "C" __global__ void col_sum_zero_atomic_f4(
    const float* __restrict__ W,
    float* __restrict__ WCOL,
    int N,
    int K,
    float scale_half
) {
    __shared__ float s_part[8][128];

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int K_f4 = K >> 2;
    const int k_f4 = blockIdx.x * 32 + lane;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (k_f4 < K_f4) {
        const float4* W_f4 = reinterpret_cast<const float4*>(W);
        int n = warp_id;
        for (; n + 24 < N; n += 32) {
            const float4 v0 = ld_cs_f4(W_f4 + (size_t)(n +  0) * K_f4 + k_f4);
            const float4 v1 = ld_cs_f4(W_f4 + (size_t)(n +  8) * K_f4 + k_f4);
            const float4 v2 = ld_cs_f4(W_f4 + (size_t)(n + 16) * K_f4 + k_f4);
            const float4 v3 = ld_cs_f4(W_f4 + (size_t)(n + 24) * K_f4 + k_f4);
            s0 += (v0.x + v1.x) + (v2.x + v3.x);
            s1 += (v0.y + v1.y) + (v2.y + v3.y);
            s2 += (v0.z + v1.z) + (v2.z + v3.z);
            s3 += (v0.w + v1.w) + (v2.w + v3.w);
        }
        for (; n < N; n += 8) {
            const float4 v = ld_cs_f4(W_f4 + (size_t)n * K_f4 + k_f4);
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
        }
    }

    const int col_local = lane << 2;
    s_part[warp_id][col_local + 0] = s0;
    s_part[warp_id][col_local + 1] = s1;
    s_part[warp_id][col_local + 2] = s2;
    s_part[warp_id][col_local + 3] = s3;
    __syncthreads();

    if (threadIdx.x < 128) {
        const int c = threadIdx.x;
        const int k_global = blockIdx.x * 128 + c;
        if (k_global < K) {
            float tot = (s_part[0][c] + s_part[1][c]) + (s_part[2][c] + s_part[3][c])
                      + (s_part[4][c] + s_part[5][c]) + (s_part[6][c] + s_part[7][c]);
            WCOL[k_global] = tot * scale_half;
        }
    }
}

extern "C" __global__ void col_sum_generic(
    const float* __restrict__ W, float* __restrict__ WCOL, int N, int K, float scale_half
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    float s = 0.0f;
    for (int n = 0; n < N; ++n) s += W[(size_t)n * K + k];
    WCOL[k] = s * scale_half;
}

extern "C" __global__ void gemv_f4_warp(
    const float* __restrict__ X,
    const float* __restrict__ WCOL,
    float* __restrict__ OUT,
    int M,
    int K
) {
    const int m = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (m >= M) return;

    const int K_f4 = K >> 2;
    const float4* x_row = reinterpret_cast<const float4*>(X + (size_t)m * K);
    const float4* wc_f4 = reinterpret_cast<const float4*>(WCOL);

    float acc = 0.0f;
    for (int u = lane; u < K_f4; u += 32) {
        const float4 xv = ld_cs_f4(x_row + u);
        const float4 wv = __ldg(wc_f4 + u);
        acc = fmaf(xv.x, wv.x, acc);
        acc = fmaf(xv.y, wv.y, acc);
        acc = fmaf(xv.z, wv.z, acc);
        acc = fmaf(xv.w, wv.w, acc);
    }
    for (int k = (K_f4 << 2) + lane; k < K; k += 32) {
        acc = fmaf(X[(size_t)m * K + k], __ldg(WCOL + k), acc);
    }
    float total = warp_reduce_sum(acc);
    if (lane == 0) OUT[m] = total;
}
"""

_MOD = None
_FNS = {}


def _get_fn(name: str):
    global _MOD
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l2_14_g006.cu")
    if name not in _FNS:
        _FNS[name] = _MOD.get_function(name)
    return _FNS[name]


def run_kernel(x, weight, scaling_factor: float):
    x_c = x.contiguous()
    w_c = weight.contiguous()
    M, K = x_c.shape
    N = w_c.shape[0]
    w_col = torch.empty((K,), dtype=torch.float32, device=x_c.device)
    out = torch.empty((M, 1), dtype=torch.float32, device=x_c.device)
    scale_half = float(scaling_factor) * 0.5

    if (K & 3) == 0:
        grid_x = (K + 127) // 128
        _get_fn("col_sum_zero_atomic_f4")((grid_x,), (256,), w_c, w_col, N, K, scale_half)
    else:
        _get_fn("col_sum_generic")(((K + 255) // 256,), (256,), w_c, w_col, N, K, scale_half)

    warps_per_block = 4
    _get_fn("gemv_f4_warp")(
        ((M + warps_per_block - 1) // warps_per_block,), (warps_per_block * 32,), x_c, w_col, out, M, K
    )
    return out
