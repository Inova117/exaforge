        # EXAFORGE Autonomous Silicon-Physics Optimization Prompt
        Task ID: `kb_blind_l1_014`
        Target Hardware: NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120`)
        Empirical Roofline: BW=331.04 GB/s | FP16=21.65 TFLOPs | TF32=9.72 TFLOPs | Ridge=65.4 FLOPs/B
        AST Detected Ops: ['__init__', 'matmul', 'rand', 'super', 'triu']
        Forward Signature: `(A, B)`
        Meta-Strategist Directive: `[continue]` Island 0 progressing (0.00x, 0.0% roofline). Continue directed physics-guided evolution.

## Empirical Baseline Silicon Profile (Measured Live Before Gen 1)
- Inputs: ['(4096, 4096):float32', '(4096, 4096):float32']
- Output: ['(4096, 4096):float32']
- Model Parameters/Buffers (0 tensors, 0.00 MB): []
- Baseline Latency (64 MB L2 flushed, TF32 ON): Eager = 9.8760 ms | torch.compile = 9.4264 ms
- Minimum DRAM Traffic: 192.00 MB (Baseline Effective BW = 21.4 GB/s = 6.5% Roofline)

        ## Target PyTorch Reference Module
        ```python
        import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Simple model that performs matrix multiplication (C = A * B) for upper triangular matrices.
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, A, B):
        """
        Performs matrix multiplication for upper triangular matrices.

        Args:
            A (torch.Tensor): Upper triangular matrix of shape (N, N).
            B (torch.Tensor): Upper triangular matrix of shape (N, N).

        Returns:
            torch.Tensor: The product of A and B, also an upper triangular matrix of shape (N, N).
        """
        return torch.triu(torch.matmul(A, B))

N = 4096

def get_inputs():
    """
    Generates upper triangular matrices for testing.

    Returns:
        list: A list containing two upper triangular matrices of shape (N, N).
    """
    A = torch.triu(torch.rand(N, N))
    B = torch.triu(torch.rand(N, N))
    return [A, B]

def get_init_inputs():
    """
    No specific initialization inputs are needed for this model.

    Returns:
        list: An empty list.
    """
    return []
        ```

        ## Relevant Verified Primitives from Knowledge Graph
        - `tile_aligned_gemm_groupnorm_fusion` (+22.0%): Align GEMM output tile BLOCK_N == GroupSize so each Tensor Core CTA holds a complete GroupNorm group in registers, fusing Matmul+Swish+AddBias+GroupNorm with zero intermediate (M,N) DRAM traffic (1.22x compile, 2.63x eager, 100% Roofline).
- `algebraic_linearity_colsum_gemv` (+1024.0%): Associative matrix-vector factoring transforms sum_j(X @ W^T) from O(MNK) GEMM into O(NK + MK) column-sum + fused uint4 CUDA NVRTC GEMV (11.24x compile, 341.5 GB/s, 100% Roofline).
- `partition_fn_cancellation_moe` (+304.0%): In softmax->topK->renormalize routing, global partition function Z cancels algebraically: renorm(topK(softmax(l))) == softmax(topK(l)). Eliminates E-way exp() and full-row reduction.
- `coalesced_smem_fused_ln_transpose` (+154.5%): 512-thread CUDA NVRTC epilogue fuses Bias+Residual+LayerNorm+BCS-Transpose via bank-conflict-free s_out[16][513] SMEM for 100%-coalesced L2 sector stores, paired with divisibility-aware D<=32 FlashAttention-2 (2.55x compile, 7.63x eager).
- `k_permuted_mma_hoisted_int4_splitk` (+96.6%): Commutative K-permutation isomorphism maps 128-bit streaming uint4 INT4 weights directly into Tensor Core mma.sync.m16n8k16 (f32.f16.f16.f32) with zero shuffles/SMEM, hoisting exact-FP32 group scale & zero-point outside MMA + in-CTA Split-K=8 SMEM reduction. Makes M=1..8 decode run at identical ~300 GB/s speed.

        ## Current Best Parent
        Best Parent: kb_blind_l1_014_g003_i2
Performance: 0.607x vs torch.compile | 0.604x vs eager | 3.6% Roofline (12.1 GB/s)
Diagnostics: Verified across 3 OOD checks: 0.61x compile / 0.60x eager (12.1 GB/s = 3.6% Roofline).
```python
"""
Silicon-Physics Hypothesis: Fused Matmul + Triu kernel. 
By fusing the upper-triangular masking logic into the GEMM epilogue, we eliminate 
one full pass over the output tensor (64MB for 4096x4096xFP32), reducing DRAM 
traffic from 256MB (GEMM Read + GEMM Write + Triu Read + Triu Write) to 192MB 
(GEMM Read + Masked Write). Using Triton with input_precision='ieee' ensures 
FP32 accuracy matches the reference oracle.
"""

import torch
import triton
import triton.language as tl

@triton.jit
def triu_matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """
    Fused Matmul + Triu kernel.
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    # Grouped ordering to improve L2 cache hit rate
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Pointers to A and B
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    # Accumulator
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        # input_precision="ieee" is required for FP32 accuracy matching reference
        accumulator = tl.dot(a, b, accumulator, input_precision="ieee")
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    # Epilogue: Apply triu mask (row <= col)
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    # Mask for triu: row index <= col index
    triu_mask = offs_cm[:, None] <= offs_cn[None, :]

    # Mask for boundary checks
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)

    # Final value is 0 if outside triu, else the matmul result
    output = tl.where(triu_mask, accumulator, 0.0)

    c_ptrs = c_ptr + (offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn)
    tl.store(c_ptrs, output, mask=c_mask)

def run_kernel(A, B):
    """
    Executes the fused triu(matmul(A, B)) kernel.
    """
    # Ensure inputs are contiguous
    if not A.is_contiguous():
        A = A.contiguous()
    if not B.is_contiguous():
        B = B.contiguous()

    M, K = A.shape
    K_ref, N = B.shape
    assert K == K_ref, "Incompatible dimensions"

    C = torch.empty((M, N), device=A.device, dtype=A.dtype)

    # Tuning parameters for RTX 5060 class hardware
    # BLOCK_SIZE_K=32 is safer for register pressure and shared memory
    grid = lambda META: (
        triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),
    )

    triu_matmul_kernel[grid](
        A, B, C,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        C.stride(0), C.stride(1),
        BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=32,
        GROUP_SIZE_M=8,
        num_stages=3,
        num_warps=8,
    )

    return C
```

        ## Recent Failures / Dead-Ends to Avoid
        - kb_blind_l1_014_g001_i0 (LLM (gemini/gemini-3-flash-preview) gen 1): Accuracy failed on shape={}, dist=uniform_shifted: max_abs=2, max_rel=2e+05 (atol=0.01, rtol=0.01)
- kb_blind_l1_014_g002_i1 (LLM (gemini/gemini-3-flash-preview) gen 2): Subprocess failed (exit=1): s, options, attrs, warmup)
  File ".venv/lib/python3.10/site-packages/triton/runtime/jit.py", line 849, in _do_compile
    kernel = self.compile(src, target=target, options=options.__dict__)
  File ".venv/lib/python3.10/site-packages/triton/compiler/compiler.py", line 304, in compile
    module = src.make_ir(target, options, codegen_fns, module_map, context)
  File ".venv/lib/python3.10/site-packages/triton/compiler/compiler.py", line 80, in make_ir
    return ast_to_ttir(self.fn, self, context=context, options=options, codegen_fns=codegen_fns,
triton.compiler.errors.CompilationError: at 16:19:
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """
    Fused Matmul + Triu kernel.
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid_m, pid_n = tl.ravel_index(pid, (num_pid_m, num_pid_n))
                   ^
AttributeError("module 'triton.language' has no attribute 'ravel_index'")

        ## Strict Requirements
        1. Emit a single self-contained Python module exposing `def run_kernel(*inputs):` matching `Model.forward(*inputs)` exactly.
2. Do NOT use `torch.compile(...)` as a shortcut — write genuine custom Triton (`@triton.jit`) or native CUDA C++/PTX kernels via `from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source` (do not `#include <stdint.h>` in NVRTC sources).
        3. Must pass ALL out-of-distribution dynamic shapes and stress distributions (`normal`, `uniform_shifted`, `extreme`) against an exact FP32 oracle (`allow_tf32=False`) with `atol=1e-2, rtol=1e-2` (normal) / `5e-2, 2e-2` (extreme/FP16). Always preserve exact output shape, dtype, and contiguity.
        4. General Silicon-Physics Guidance: for heavy dense Conv/GEMM stages, cuBLAS/cuDNN (via `F.linear`/`F.conv*`) is already near Tensor-Core peak—maximize speedups by (a) algebraically folding eval-mode affine/Scale/BatchNorm ops into weights, (b) fusing multi-op epilogues/normalizations/activations/pooling/reductions into single-pass `@triton.jit` or NVRTC CUDA kernels to eliminate intermediate DRAM round-trips, and (c) eliminating redundant transposes/allocations. In Triton 3.x, pass `input_precision="ieee"` (NOT `precision=`) to `tl.dot` on FP32 tensors so accuracy passes the exact FP32 oracle (`allow_tf32=False`), and keep shared memory under 96 KB (`num_stages <= 2` for large blocks). Make sure every tensor is contiguous before Triton/CUDA pointer indexing, avoid integer overflow on large tensors (`tl.int64` offsets if `numel >= 2**31`), and keep register pressure low.
        5. Return ONLY valid Python code inside a single ```python ... ``` code fence, with a brief docstring on line 1 stating your silicon-physics hypothesis.
