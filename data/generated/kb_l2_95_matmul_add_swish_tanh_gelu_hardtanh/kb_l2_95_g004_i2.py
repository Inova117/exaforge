"""Gen 4 (Island 2 — CUDA C++/PTX via NVRTC): cuBLASLt F.linear + In-Place 128-bit 5-Op Activation Epilogue (KB L2 #95).

Eliminates output tensor allocation & dirty DRAM write by running the 5-op activation chain
(`+ add_val -> Swish -> Tanh -> GELU -> Hardtanh`) strictly IN-PLACE on cuBLASLt's L2-hot output!
"""

import torch
import torch.nn.functional as F

from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source

CUDA_SRC = r"""
#include <cuda_fp16.h>

__device__ __forceinline__ float act5(float x) {
    x = x / (1.0f + __expf(-x));
    x = tanhf(x);
    x = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    return fminf(fmaxf(x, -1.0f), 1.0f);
}

extern "C" __global__ void inplace_add_act5_vec8(
    half* __restrict__ H,
    const half* __restrict__ ADD,
    int M,
    int N
) {
    const int N_u4 = N >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N_u4) return;
    const int col_u4 = idx % N_u4;
    uint4* h_u4 = reinterpret_cast<uint4*>(H);
    const uint4 hv = h_u4[idx];
    const uint4 av = __ldg(reinterpret_cast<const uint4*>(ADD) + col_u4);
    uint4 ov;
    const half2* hp = reinterpret_cast<const half2*>(&hv);
    const half2* ap = reinterpret_cast<const half2*>(&av);
    half2* op = reinterpret_cast<half2*>(&ov);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fh = __half22float2(hp[i]);
        const float2 fa = __half22float2(ap[i]);
        op[i] = __floats2half2_rn(act5(fh.x + fa.x), act5(fh.y + fa.y));
    }
    h_u4[idx] = ov;
}

extern "C" __global__ void inplace_add_act5_generic(
    half* __restrict__ H, const half* __restrict__ ADD, int M, int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    H[idx] = __float2half(act5(__half2float(H[idx]) + __half2float(__ldg(ADD + (idx % N)))));
}
"""

_MOD = None
_FNS = {}


def _get_fn(name: str):
    global _MOD
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l2_95_g004.cu", fast_math=True)
    if name not in _FNS:
        _FNS[name] = _MOD.get_function(name)
    return _FNS[name]


def run_kernel(x, weight, bias, add_val):
    h = F.linear(x, weight, bias).contiguous()
    M, N = h.shape
    if (N & 7) == 0:
        total = M * (N >> 3)
        _get_fn("inplace_add_act5_vec8")(((total + 255) // 256,), (256,), h, add_val.contiguous(), M, N)
    else:
        total = M * N
        _get_fn("inplace_add_act5_generic")(((total + 255) // 256,), (256,), h, add_val.contiguous(), M, N)
    return h
