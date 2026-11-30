"""Gen 8 (Island 1 — Hybrid Triton Fused GEMM+GELU+PartialStats + In-Place uint4 CUDA NVRTC Softmax Finalize): KB L2 #99.

Silicon-physics innovation:
  - TorchInductor disables online softmax on N=4096..8192 and splits reduction into multiple passes.
  - Pass 1 (Single Fused Triton 128x128x64 GEMM + Bias + GELU + Partial Online `(m_tile, l_tile)`):
    Computes `g = GELU(X @ W^T + bias)` directly in Tensor Core registers, writes FP16 `G` once,
    and emits tile-level `(m_tile, l_tile)` right from registers (zero extra DRAM read for max/sum!).
  - Pass 2 (In-Place `uint4` CUDA NVRTC Softmax Finalize): Reduces the tiny `NTILES` (~32-64)
    stats per row in 1 warp and normalizes `G` IN-PLACE via 128-bit `uint4` loads/stores (zero
    `erf()`, zero extra `(M, N)` allocation!).
"""

import torch
import triton
import triton.language as tl

from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source

CUDA_SRC = r"""
#include <cuda_fp16.h>

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

extern "C" __global__ void softmax_finalize_u4_inplace(
    half* __restrict__ G,
    const float* __restrict__ PM,
    const float* __restrict__ PL,
    int M,
    int N,
    int NTILES
) {
    __shared__ float s_row_max;
    __shared__ float s_inv_sum;

    const int row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;

    // Warp 0 reduces tiny NTILES (<= 128) partial (m_tile, l_tile) stats
    if (tid < 32) {
        const float* pm_row = PM + (size_t)row * NTILES;
        const float* pl_row = PL + (size_t)row * NTILES;
        float lm = -3.402823466e38f;
        for (int t = tid; t < NTILES; t += 32) lm = fmaxf(lm, pm_row[t]);
        const float rmax = warp_max(lm);
        float ls = 0.0f;
        for (int t = tid; t < NTILES; t += 32) ls += pl_row[t] * __expf(pm_row[t] - rmax);
        const float rsum = warp_sum(ls);
        if (tid == 0) {
            s_row_max = rmax;
            s_inv_sum = 1.0f / rsum;
        }
    }
    __syncthreads();

    const float rmax = s_row_max;
    const float inv_s = s_inv_sum;
    const int N_u4 = N >> 3;
    uint4* g_row = reinterpret_cast<uint4*>(G + (size_t)row * N);

    for (int u = tid; u < N_u4; u += nthreads) {
        uint4 gv = g_row[u];
        half2* gp = reinterpret_cast<half2*>(&gv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fg = __half22float2(gp[i]);
            gp[i] = __floats2half2_rn(__expf(fg.x - rmax) * inv_s, __expf(fg.y - rmax) * inv_s);
        }
        g_row[u] = gv;
    }
}

extern "C" __global__ void softmax_finalize_scalar_inplace(
    half* __restrict__ G,
    const float* __restrict__ PM,
    const float* __restrict__ PL,
    int M,
    int N,
    int NTILES
) {
    __shared__ float s_row_max;
    __shared__ float s_inv_sum;

    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;

    if (tid < 32) {
        const float* pm_row = PM + (size_t)row * NTILES;
        const float* pl_row = PL + (size_t)row * NTILES;
        float lm = -3.402823466e38f;
        for (int t = tid; t < NTILES; t += 32) lm = fmaxf(lm, pm_row[t]);
        const float rmax = warp_max(lm);
        float ls = 0.0f;
        for (int t = tid; t < NTILES; t += 32) ls += pl_row[t] * __expf(pm_row[t] - rmax);
        const float rsum = warp_sum(ls);
        if (tid == 0) {
            s_row_max = rmax;
            s_inv_sum = 1.0f / rsum;
        }
    }
    __syncthreads();

    const float rmax = s_row_max;
    const float inv_s = s_inv_sum;
    half* g_row = G + (size_t)row * N;
    for (int c = tid; c < N; c += nthreads) {
        g_row[c] = __float2half(__expf(__half2float(g_row[c]) - rmax) * inv_s);
    }
}
"""

_MOD = None
_FN_U4 = None
_FN_SC = None


def _init_cuda():
    global _MOD, _FN_U4, _FN_SC
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l2_99_g008.cu", fast_math=True)
        _FN_U4 = _MOD.get_function("softmax_finalize_u4_inplace")
        _FN_SC = _MOD.get_function("softmax_finalize_scalar_inplace")


@triton.jit
def _fused_gemm_gelu_stats_v8(
    X_ptr, W_ptr, B_ptr, G_ptr, PM_ptr, PL_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_gm, stride_gn,
    stride_pm, stride_pn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        if EVEN_K:
            a = tl.load(X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                        mask=mask_m[:, None], other=0.0)
            b = tl.load(W_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                        mask=mask_n[None, :], other=0.0)
        else:
            mask_k = offs_k < K
            a = tl.load(X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                        mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            b = tl.load(W_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                        mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)

    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    h = acc + bias[None, :]
    g = 0.5 * h * (1.0 + tl.extra.cuda.libdevice.erf(h * 0.7071067811865475))
    g_h = g.to(tl.float16)
    tl.store(G_ptr + offs_m[:, None] * stride_gm + offs_n[None, :] * stride_gn,
             g_h, mask=mask_m[:, None] & mask_n[None, :])

    g_f = tl.where(mask_n[None, :], g_h.to(tl.float32), -float("inf"))
    m_tile = tl.max(g_f, axis=1)
    l_tile = tl.sum(tl.exp(g_f - m_tile[:, None]), axis=1)
    tl.store(PM_ptr + offs_m * stride_pm + pid_n * stride_pn, m_tile, mask=mask_m)
    tl.store(PL_ptr + offs_m * stride_pm + pid_n * stride_pn, l_tile, mask=mask_m)


def run_kernel(x, weight, bias):
    _init_cuda()
    M, K = x.shape
    N = weight.shape[0]
    BLOCK_M = 128 if M >= 256 else 64
    BLOCK_N = 128
    BLOCK_K = 64
    nw = 8 if BLOCK_M == 128 else 4
    ntiles = triton.cdiv(N, BLOCK_N)

    g_buf = torch.empty((M, N), dtype=torch.float16, device=x.device)
    pm = torch.empty((M, ntiles), dtype=torch.float32, device=x.device)
    pl = torch.empty((M, ntiles), dtype=torch.float32, device=x.device)

    grid = (triton.cdiv(M, BLOCK_M) * ntiles,)
    _fused_gemm_gelu_stats_v8[grid](
        x, weight, bias, g_buf, pm, pl,
        M, N, K,
        x.stride(0), x.stride(1),
        weight.stride(0), weight.stride(1),
        g_buf.stride(0), g_buf.stride(1),
        pm.stride(0), pm.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        GROUP_M=8, EVEN_K=(K % BLOCK_K == 0),
        num_warps=nw, num_stages=3,
    )

    if (N & 7) == 0:
        _FN_U4((M,), (256,), g_buf, pm, pl, M, N, ntiles)
    else:
        _FN_SC((M,), (256,), g_buf, pm, pl, M, N, ntiles)
    return g_buf
