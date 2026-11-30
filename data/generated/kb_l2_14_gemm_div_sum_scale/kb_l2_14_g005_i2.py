"""Gen 5 (Island 2 — CUDA C++/PTX via NVRTC FP32): 128-bit Streaming Split-N Column-Sum + Warp-Shuffle GEMV.

Silicon-physics innovations over g004:
  1. 128-bit streaming `ld.global.cs.v4.f32` (float4) Split-N column reduction saturating
     all 26 Blackwell SMs across GDDR7 channels with L2-resident `atomicAdd`.
  2. 128-bit `float4` warp-shuffle GEMV (`x @ w_col`) keeping `w_col` pinned in L1/L2 cache.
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

extern "C" __global__ void col_sum_splitn_f4(
    const float* __restrict__ W,
    float* __restrict__ WCOL,
    int N,
    int K,
    float scale_half,
    int rows_per_split
) {
    const int k_f4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int K_f4 = K >> 2;
    if (k_f4 >= K_f4) return;

    const int n_start = blockIdx.y * rows_per_split;
    const int n_end = min(n_start + rows_per_split, N);
    if (n_start >= n_end) return;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const float4* W_f4 = reinterpret_cast<const float4*>(W);
    for (int n = n_start; n < n_end; ++n) {
        const float4 v = ld_cs_f4(W_f4 + (size_t)n * K_f4 + k_f4);
        s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
    }

    const int k_base = k_f4 << 2;
    atomicAdd(&WCOL[k_base + 0], s0 * scale_half);
    atomicAdd(&WCOL[k_base + 1], s1 * scale_half);
    atomicAdd(&WCOL[k_base + 2], s2 * scale_half);
    atomicAdd(&WCOL[k_base + 3], s3 * scale_half);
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
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l2_14_g005.cu")
    if name not in _FNS:
        _FNS[name] = _MOD.get_function(name)
    return _FNS[name]


def run_kernel(x, weight, scaling_factor: float):
    x_c = x.contiguous()
    w_c = weight.contiguous()
    M, K = x_c.shape
    N = w_c.shape[0]
    out = torch.empty((M, 1), dtype=torch.float32, device=x_c.device)
    scale_half = float(scaling_factor) * 0.5

    if (K & 3) == 0:
        w_col = torch.zeros((K,), dtype=torch.float32, device=x_c.device)
        K_f4 = K >> 2
        threads = 256
        grid_x = (K_f4 + threads - 1) // threads
        splits = 16 if N >= 1024 else 4
        rows_per_split = (N + splits - 1) // splits
        _get_fn("col_sum_splitn_f4")(
            (grid_x, splits), (threads,), w_c, w_col, N, K, scale_half, rows_per_split
        )
    else:
        w_col = torch.empty((K,), dtype=torch.float32, device=x_c.device)
        _get_fn("col_sum_generic")(((K + 255) // 256,), (256,), w_c, w_col, N, K, scale_half)

    warps_per_block = 4
    _get_fn("gemv_f4_warp")(
        ((M + warps_per_block - 1) // warps_per_block,), (warps_per_block * 32,), x_c, w_col, out, M, K
    )
    return out
