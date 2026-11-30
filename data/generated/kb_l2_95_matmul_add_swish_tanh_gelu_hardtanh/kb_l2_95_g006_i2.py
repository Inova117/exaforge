"""Gen 6 (Island 2 — Hybrid cuBLAS + In-Place L2-Resident uint4 CUDA NVRTC Epilogue): KB L2 #95.

Silicon-physics innovation:
  - cuBLAS `torch.matmul(x, w^T)` achieves >25 TFLOPs on RTX 5060 Blackwell Tensor Cores and
    leaves the (M, N) FP16 matrix (4-8 MB) resident inside the 32 MB L2 cache.
  - A single 128-bit vectorized `uint4` CUDA NVRTC kernel fuses `bias + add_val + swish + tanh +
    gelu + hardtanh` IN-PLACE on the L2-hot output buffer, eliminating both cuBLAS bias epilogue
    overhead and a second `(M, N)` output allocation/DRAM pass.
"""

import torch

from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source

CUDA_SRC = r"""
#include <cuda_fp16.h>

__device__ __forceinline__ float act5(float v) {
    // swish -> tanh -> gelu -> hardtanh(-1, 1)
    float sw = v / (1.0f + __expf(-v));
    float t = tanhf(sw);
    float g = 0.5f * t * (1.0f + erff(t * 0.7071067811865475f));
    return fminf(fmaxf(g, -1.0f), 1.0f);
}

extern "C" __global__ void fused_bias_add_act5_u4_inplace(
    half* __restrict__ H,
    const half* __restrict__ BIAS,
    const half* __restrict__ ADDV,
    int M,
    int N_u4
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N_u4;
    if (idx >= total) return;

    const int col_u4 = idx % N_u4;
    uint4* h_ptr = reinterpret_cast<uint4*>(H);
    const uint4* b_ptr = reinterpret_cast<const uint4*>(BIAS);
    const uint4* a_ptr = reinterpret_cast<const uint4*>(ADDV);

    uint4 hv = h_ptr[idx];
    const uint4 bv = __ldg(b_ptr + col_u4);
    const uint4 av = __ldg(a_ptr + col_u4);

    half2* hp = reinterpret_cast<half2*>(&hv);
    const half2* bp = reinterpret_cast<const half2*>(&bv);
    const half2* ap = reinterpret_cast<const half2*>(&av);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fh = __half22float2(hp[i]);
        const float2 fb = __half22float2(bp[i]);
        const float2 fa = __half22float2(ap[i]);
        const float o0 = act5(fh.x + fb.x + fa.x);
        const float o1 = act5(fh.y + fb.y + fa.y);
        hp[i] = __floats2half2_rn(o0, o1);
    }
    h_ptr[idx] = hv;
}

extern "C" __global__ void fused_bias_add_act5_scalar_inplace(
    half* __restrict__ H,
    const half* __restrict__ BIAS,
    const half* __restrict__ ADDV,
    int M,
    int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;
    if (idx >= total) return;
    const int col = idx % N;
    float v = __half2float(H[idx]) + __half2float(__ldg(BIAS + col)) + __half2float(__ldg(ADDV + col));
    H[idx] = __float2half(act5(v));
}
"""

_MOD = None
_FN_U4 = None
_FN_SCALAR = None


def _init():
    global _MOD, _FN_U4, _FN_SCALAR
    if _MOD is None:
        _MOD = compile_cuda_source(CUDA_SRC, name="kb_l2_95_g006.cu", fast_math=True)
        _FN_U4 = _MOD.get_function("fused_bias_add_act5_u4_inplace")
        _FN_SCALAR = _MOD.get_function("fused_bias_add_act5_scalar_inplace")


def run_kernel(x, weight, bias, add_val):
    _init()
    h = torch.matmul(x, weight.t())
    M, N = h.shape
    b_c = bias.contiguous()
    a_c = add_val.contiguous()
    if (N & 7) == 0 and h.is_contiguous():
        n_u4 = N >> 3
        total = M * n_u4
        threads = 256
        blocks = (total + threads - 1) // threads
        _FN_U4((blocks,), (threads,), h, b_c, a_c, M, n_u4)
    else:
        h = h.contiguous()
        total = M * N
        threads = 256
        blocks = (total + threads - 1) // threads
        _FN_SCALAR((blocks,), (threads,), h, b_c, a_c, M, N)
    return h
