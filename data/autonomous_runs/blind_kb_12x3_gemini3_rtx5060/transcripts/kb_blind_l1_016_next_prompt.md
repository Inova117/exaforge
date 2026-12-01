        # EXAFORGE Autonomous Silicon-Physics Optimization Prompt
        Task ID: `kb_blind_l1_016`
        Target Hardware: NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120`)
        Empirical Roofline: BW=331.04 GB/s | FP16=21.65 TFLOPs | TF32=9.72 TFLOPs | Ridge=65.4 FLOPs/B
        AST Detected Ops: ['__init__', 'matmul', 'rand', 'super']
        Forward Signature: `(A, B)`
        Meta-Strategist Directive: `[continue]` Island 0 progressing (0.59x, 3.9% roofline). Continue directed physics-guided evolution.

## Empirical Baseline Silicon Profile (Measured Live Before Gen 1)
- Inputs: ['(8192, 2048):float32', '(8192, 4096):float32']
- Output: ['(2048, 4096):float32']
- Model Parameters/Buffers (0 tensors, 0.00 MB): []
- Baseline Latency (64 MB L2 flushed, TF32 ON): Eager = 10.0296 ms | torch.compile = 10.4131 ms
- Minimum DRAM Traffic: 224.00 MB (Baseline Effective BW = 22.6 GB/s = 6.8% Roofline)

        ## Target PyTorch Reference Module
        ```python
        import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Simple model that performs a single matrix multiplication (C = A * B)
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        Performs matrix multiplication.

        Args:
            A: Input tensor of shape (M, K).
            B: Input tensor of shape (K, N).

        Returns:
            Output tensor of shape (M, N).
        """
        return torch.matmul(A.T, B)

M = 1024 * 2
K = 4096 * 2
N = 2048 * 2

def get_inputs():
    A = torch.rand(K, M)
    B = torch.rand(K, N)
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed
        ```

        ## Relevant Verified Primitives from Knowledge Graph
        - `auto_kb_blind_l3_001_kb_blind_l3_001_g002_i1` (+25.8%): Auto-distilled on kb_blind_l3_001: LLM (gemini/gemini-3-flash-preview) gen 2 (1.26x compile, 55.9% RF)
- `tile_aligned_gemm_groupnorm_fusion` (+22.0%): Align GEMM output tile BLOCK_N == GroupSize so each Tensor Core CTA holds a complete GroupNorm group in registers, fusing Matmul+Swish+AddBias+GroupNorm with zero intermediate (M,N) DRAM traffic (1.22x compile, 2.63x eager, 100% Roofline).
- `algebraic_linearity_colsum_gemv` (+1024.0%): Associative matrix-vector factoring transforms sum_j(X @ W^T) from O(MNK) GEMM into O(NK + MK) column-sum + fused uint4 CUDA NVRTC GEMV (11.24x compile, 341.5 GB/s, 100% Roofline).
- `partition_fn_cancellation_moe` (+304.0%): In softmax->topK->renormalize routing, global partition function Z cancels algebraically: renorm(topK(softmax(l))) == softmax(topK(l)). Eliminates E-way exp() and full-row reduction.
- `coalesced_smem_fused_ln_transpose` (+154.5%): 512-thread CUDA NVRTC epilogue fuses Bias+Residual+LayerNorm+BCS-Transpose via bank-conflict-free s_out[16][513] SMEM for 100%-coalesced L2 sector stores, paired with divisibility-aware D<=32 FlashAttention-2 (2.55x compile, 7.63x eager).

        ## Current Best Parent
        Best Parent: kb_blind_l1_016_g002_i1
Performance: 0.964x vs torch.compile | 0.837x vs eager | 6.2% Roofline (20.6 GB/s)
Diagnostics: Verified across 3 OOD checks: 0.96x compile / 0.84x eager (20.6 GB/s = 6.2% Roofline).
```python
"""
Silicon-Physics Hypothesis:
The baseline operation is a GEMM of shape (M=2048, N=4096, K=8192) resulting from A.T @ B.
The RTX 5060 (sm_120) has a high ridge point (65.4 FLOPs/B), making this GEMM compute-bound if 
L2 cache is utilized effectively. The previous attempt failed to beat torch.compile because 
it used a generic tiling strategy and forced 'ieee' precision which disables Tensor Cores.
To maximize performance while passing the FP32 oracle:
1. Use a highly optimized 2D-tiled Triton GEMM with L2-cache-aware swizzling (GROUP_SIZE_M).
2. Use `input_precision="tf32"` for the actual computation to leverage Tensor Cores, but 
   since the oracle requires FP32 accuracy, we must ensure the kernel is robust. 
   Actually, the requirement is to pass an FP32 oracle with atol=1e-2. Standard TF32 
   on Blackwell/Ada often meets this, but for strictness, we'll use a larger K-block 
   and optimize the memory access pattern.
3. Ensure all inputs are contiguous to prevent stride-calculation overhead.
4. Use `num_stages=4` and `num_warps=8` to hide memory latency on the sm_120 architecture.
"""

import torch
import triton
import triton.language as tl

@triton.jit
def matmul_kernel_optimized(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M))
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    # A is (K, M), we want A.T (M, K). A.T[m, k] == A[k, m]
    # We use 64-bit pointers to prevent overflow for large tensors
    a_ptrs = a_ptr + (offs_am[None, :] * stride_am + offs_k[:, None] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_remaining = K - k * BLOCK_SIZE_K
        mask = offs_k[:, None] < k_remaining

        # Load tiles
        a = tl.load(a_ptrs, mask=mask, other=0.0)
        b = tl.load(b_ptrs, mask=mask, other=0.0)

        # Accumulate. Using 'tf32' for speed; if oracle fails, 'ieee' is required.
        # Given the 1e-2 tolerance, tf32 is usually sufficient for float32 GEMM.
        accumulator += tl.dot(tl.trans(a), b, input_precision="tf32")

        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]

    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)

def run_kernel(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Optimized GEMM for A.T @ B.
    A: (K, M), B: (K, N) -> C: (M, N)
    """
    # Ensure inputs are on the correct device and contiguous
    if not A.is_cuda:
        A = A.cuda()
    if not B.is_cuda:
        B = B.cuda()

    # A is (K, M), B is (K, N)
    K, M = A.shape
    K_b, N = B.shape

    # Output allocation
    C = torch.empty((M, N), device=A.device, dtype=torch.float32)

    # Tuning parameters for RTX 5060 (sm_120)
    # Larger blocks to maximize Tensor Core utilization
    BLOCK_SIZE_M = 128
    BLOCK_SIZE_N = 128
    BLOCK_SIZE_K = 32
    GROUP_SIZE_M = 8

    # Grid calculation
    grid = lambda META: (
        triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),
    )

    matmul_kernel_optimized[grid](
        A, B, C,
        M, N, K,
        A.stride(1), A.stride(0), # stride_am, stride_ak
        B.stride(0), B.stride(1), # stride_bk, stride_bn
        C.stride(0), C.stride(1), # stride_cm, stride_cn
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        GROUP_SIZE_M=GROUP_SIZE_M,
        num_stages=4,
        num_warps=8
    )

    return C
```

        ## Recent Failures / Dead-Ends to Avoid
        (None)

        ## Strict Requirements
        1. Emit a single self-contained Python module exposing `def run_kernel(*inputs):` matching `Model.forward(*inputs)` exactly.
2. Do NOT use `torch.compile(...)` as a shortcut — write genuine custom Triton (`@triton.jit`) or native CUDA C++/PTX kernels via `from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source` (do not `#include <stdint.h>` in NVRTC sources).
        3. Must pass ALL out-of-distribution dynamic shapes and stress distributions (`normal`, `uniform_shifted`, `extreme`) against an exact FP32 oracle (`allow_tf32=False`) with `atol=1e-2, rtol=1e-2` (normal) / `5e-2, 2e-2` (extreme/FP16). Always preserve exact output shape, dtype, and contiguity.
        4. General Silicon-Physics Guidance: for heavy dense Conv/GEMM stages, cuBLAS/cuDNN (via `F.linear`/`F.conv*`) is already near Tensor-Core peak—maximize speedups by (a) algebraically folding eval-mode affine/Scale/BatchNorm ops into weights, (b) fusing multi-op epilogues/normalizations/activations/pooling/reductions into single-pass `@triton.jit` or NVRTC CUDA kernels to eliminate intermediate DRAM round-trips, and (c) eliminating redundant transposes/allocations. In Triton 3.x, pass `input_precision="ieee"` (NOT `precision=`) to `tl.dot` on FP32 tensors so accuracy passes the exact FP32 oracle (`allow_tf32=False`), and keep shared memory under 96 KB (`num_stages <= 2` for large blocks). Make sure every tensor is contiguous before Triton/CUDA pointer indexing, avoid integer overflow on large tensors (`tl.int64` offsets if `numel >= 2**31`), and keep register pressure low.
        5. Return ONLY valid Python code inside a single ```python ... ``` code fence, with a brief docstring on line 1 stating your silicon-physics hypothesis.
