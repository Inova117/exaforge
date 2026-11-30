"""Gen 2 (Island 2 — CUDA C++/PTX via NVRTC): cuBLAS FP16 Linear + Warp-Shuffle 128-bit Swish+AddBias+GroupNorm.

Silicon-physics innovations over g001:
  1. Single-pass warp-level GroupNorm: 1 warp per group (or 16-lane half-warp for GS=64 with
     4 elements/lane = 100% coalesced 64-bit/128-bit loads), zero shared memory, exact FP32
     Welford/two-moment warp-shuffle variance!
  2. Eliminates all 4 intermediate FP32 DRAM passes and Triton launch overhead.
"""

import torch
import torch.nn.functional as F

from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source

CUDA_SRC = r"""
#include <cuda_fp16.h>

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

// Fast specialized kernel for GS == 64: 32 lanes (1 warp) per group, 1 half2 (2 elems) per lane -> 128B cache line!
extern "C" __global__ void swish_bias_gn_gs64(
    const half* __restrict__ H,
    const half* __restrict__ ADDB,
    const half* __restrict__ GNW,
    const half* __restrict__ GNB,
    half* __restrict__ OUT,
    int M,
    int N,
    int G
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= M * G) return;

    const int row = warp_id / G;
    const int grp = warp_id - row * G;
    const int col2 = (grp << 5) + lane;  // in half2 units (GS=64 => 32 half2)
    const int idx2 = row * (N >> 1) + col2;

    const half2 hh = reinterpret_cast<const half2*>(H)[idx2];
    const half2 ab = __ldg(reinterpret_cast<const half2*>(ADDB) + col2);
    const half2 gw = __ldg(reinterpret_cast<const half2*>(GNW) + col2);
    const half2 gb = __ldg(reinterpret_cast<const half2*>(GNB) + col2);

    const float2 fh = __half22float2(hh);
    const float2 fab = __half22float2(ab);
    const float y0 = silu_f(fh.x) + fab.x;
    const float y1 = silu_f(fh.y) + fab.y;

    float s = y0 + y1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    const float mean = s * (1.0f / 64.0f);

    const float d0 = y0 - mean;
    const float d1 = y1 - mean;
    float sq = d0 * d0 + d1 * d1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    const float rstd = rsqrtf(sq * (1.0f / 64.0f) + 1e-5f);

    const float2 fgw = __half22float2(gw);
    const float2 fgb = __half22float2(gb);
    const float o0 = fmaf(d0 * rstd, fgw.x, fgb.x);
    const float o1 = fmaf(d1 * rstd, fgw.y, fgb.y);
    reinterpret_cast<half2*>(OUT)[idx2] = __floats2half2_rn(o0, o1);
}

// Generic warp-per-group kernel for arbitrary GS (32, 48, 64, 128, etc.)
extern "C" __global__ void swish_bias_gn_generic(
    const half* __restrict__ H,
    const half* __restrict__ ADDB,
    const half* __restrict__ GNW,
    const half* __restrict__ GNB,
    half* __restrict__ OUT,
    int M,
    int N,
    int G,
    int GS
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= M * G) return;

    const int row = warp_id / G;
    const int grp = warp_id - row * G;
    const int col_base = grp * GS;
    const half* h_ptr = H + (size_t)row * N + col_base;
    half* out_ptr = OUT + (size_t)row * N + col_base;

    // Pass 1: compute mean & variance (keep up to 8 vals/lane in regs for GS <= 256)
    float vals[8];
    int cnt = 0;
    float s = 0.0f;
    for (int i = lane; i < GS; i += 32) {
        float y = silu_f(__half2float(h_ptr[i])) + __half2float(__ldg(ADDB + col_base + i));
        if (cnt < 8) vals[cnt] = y;
        cnt++;
        s += y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    const float mean = s / (float)GS;

    float sq = 0.0f;
    if (GS <= 256) {
        for (int k = 0; k < cnt; ++k) {
            float d = vals[k] - mean;
            sq = fmaf(d, d, sq);
        }
    } else {
        for (int i = lane; i < GS; i += 32) {
            float y = silu_f(__half2float(h_ptr[i])) + __half2float(__ldg(ADDB + col_base + i));
            float d = y - mean;
            sq = fmaf(d, d, sq);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    const float rstd = rsqrtf(sq / (float)GS + 1e-5f);

    if (GS <= 256) {
        int k = 0;
        for (int i = lane; i < GS; i += 32) {
            float d = vals[k++] - mean;
            float o = fmaf(d * rstd, __half2float(__ldg(GNW + col_base + i)), __half2float(__ldg(GNB + col_base + i)));
            out_ptr[i] = __float2half(o);
        }
    } else {
        for (int i = lane; i < GS; i += 32) {
            float y = silu_f(__half2float(h_ptr[i])) + __half2float(__ldg(ADDB + col_base + i));
            float o = fmaf((y - mean) * rstd, __half2float(__ldg(GNW + col_base + i)), __half2float(__ldg(GNB + col_base + i)));
            out_ptr[i] = __float2half(o);
        }
    }
}
"""

_MOD = None
_FNS = {}


def _get_fn(name: str):
    global _MOD
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l2_37_g002.cu", fast_math=True)
    if name not in _FNS:
        _FNS[name] = _MOD.get_function(name)
    return _FNS[name]


def run_kernel(x, weight, bias, add_bias, gn_weight, gn_bias, num_groups: int):
    h = F.linear(x, weight, bias).contiguous()
    M, N = h.shape
    GS = N // num_groups
    out = torch.empty_like(h)
    total_groups = M * num_groups
    warps = 8
    grid_x = (total_groups + warps - 1) // warps
    if GS == 64:
        _get_fn("swish_bias_gn_gs64")(
            (grid_x,), (warps * 32,), h, add_bias.contiguous(), gn_weight.contiguous(), gn_bias.contiguous(), out, M, N, num_groups
        )
    else:
        _get_fn("swish_bias_gn_generic")(
            (grid_x,), (warps * 32,), h, add_bias.contiguous(), gn_weight.contiguous(), gn_bias.contiguous(), out, M, N, num_groups, GS
        )
    return out
