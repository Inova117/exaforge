"""Gen 2 (Island 2 — CUDA C++/PTX via NVRTC): cuBLAS MM + 128-bit Streaming 5-Op Activation Epilogue."""

import torch

from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source

CUDA_SRC = r"""
#include <cuda_fp16.h>

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float act5(float x) {
    x = x / (1.0f + __expf(-x));
    x = tanhf(x);
    x = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    return fminf(fmaxf(x, -1.0f), 1.0f);
}

extern "C" __global__ void epilogue5_vec8(
    const half* __restrict__ H,
    const half* __restrict__ B,
    const half* __restrict__ ADD,
    half* __restrict__ OUT,
    int M,
    int N
) {
    const int N_u4 = N >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N_u4;
    if (idx >= total) return;

    const int col_u4 = idx % N_u4;
    const uint4 hv = ld_cs_u4(reinterpret_cast<const uint4*>(H) + idx);
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(B) + col_u4);
    const uint4 av = __ldg(reinterpret_cast<const uint4*>(ADD) + col_u4);

    uint4 out_v;
    const half2* hp = reinterpret_cast<const half2*>(&hv);
    const half2* bp = reinterpret_cast<const half2*>(&bv);
    const half2* ap = reinterpret_cast<const half2*>(&av);
    half2* op = reinterpret_cast<half2*>(&out_v);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fh = __half22float2(hp[i]);
        const float2 fb = __half22float2(bp[i]);
        const float2 fa = __half22float2(ap[i]);
        op[i] = __floats2half2_rn(act5(fh.x + fb.x + fa.x), act5(fh.y + fb.y + fa.y));
    }
    reinterpret_cast<uint4*>(OUT)[idx] = out_v;
}

extern "C" __global__ void epilogue5_generic(
    const half* __restrict__ H, const half* __restrict__ B, const half* __restrict__ ADD,
    half* __restrict__ OUT, int M, int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    const int col = idx % N;
    float x = __half2float(H[idx]) + __half2float(__ldg(B + col)) + __half2float(__ldg(ADD + col));
    OUT[idx] = __float2half(act5(x));
}
"""

_MOD = None
_FNS = {}


def _get_fn(name: str):
    global _MOD
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l2_95_g002.cu", fast_math=True)
    if name not in _FNS:
        _FNS[name] = _MOD.get_function(name)
    return _FNS[name]


def run_kernel(x, weight, bias, add_val):
    h = torch.matmul(x, weight.t()).contiguous()
    M, N = h.shape
    out = torch.empty_like(h)
    if (N & 7) == 0:
        total = M * (N >> 3)
        _get_fn("epilogue5_vec8")(((total + 255) // 256,), (256,), h, bias.contiguous(), add_val.contiguous(), out, M, N)
    else:
        total = M * N
        _get_fn("epilogue5_generic")(((total + 255) // 256,), (256,), h, bias.contiguous(), add_val.contiguous(), out, M, N)
    return out
