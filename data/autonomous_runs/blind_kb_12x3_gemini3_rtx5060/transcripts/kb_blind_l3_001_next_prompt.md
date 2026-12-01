        # EXAFORGE Autonomous Silicon-Physics Optimization Prompt
        Task ID: `kb_blind_l3_001`
        Target Hardware: NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120`)
        Empirical Roofline: BW=331.04 GB/s | FP16=21.65 TFLOPs | TF32=9.72 TFLOPs | Ridge=65.4 FLOPs/B
        AST Detected Ops: ['__init__', 'append', 'matmul', 'network', 'rand', 'relu', 'sequential', 'super']
        Forward Signature: `(x)`
        Meta-Strategist Directive: `[continue]` Island 0 progressing (1.21x, 54.8% roofline). Continue directed physics-guided evolution.

## Empirical Baseline Silicon Profile (Measured Live Before Gen 1)
- Inputs: ['(128, 16384):float32']
- Output: ['(128, 8192):float32']
- Model Parameters/Buffers (6 tensors, 2560.16 MB): ['network.0.weight:(16384, 16384):float32', 'network.0.bias:(16384,):float32', 'network.2.weight:(16384, 16384):float32', 'network.2.bias:(16384,):float32', 'network.4.weight:(8192, 16384):float32', 'network.4.bias:(8192,):float32']
- Baseline Latency (64 MB L2 flushed, TF32 ON): Eager = 18.3770 ms | torch.compile = 15.4194 ms
- Minimum DRAM Traffic: 2572.16 MB (Baseline Effective BW = 174.9 GB/s = 52.8% Roofline)

        ## Target PyTorch Reference Module
        ```python
        import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, input_size, layer_sizes, output_size):
        """
        :param input_size: The number of input features
        :param layer_sizes: A list of ints containing the sizes of each hidden layer
        :param output_size: The number of output features
        """
        super(Model, self).__init__()

        layers = []
        current_input_size = input_size

        for layer_size in layer_sizes:
            layers.append(nn.Linear(current_input_size, layer_size))
            layers.append(nn.ReLU())
            current_input_size = layer_size

        layers.append(nn.Linear(current_input_size, output_size))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """
        :param x: The input tensor, shape (batch_size, input_size)
        :return: The output tensor, shape (batch_size, output_size)
        """
        return self.network(x)

# Test code
batch_size = 128
input_size = 16384
layer_sizes = [16384, 16384]
output_size = 8192

def get_inputs():
    return [torch.rand(batch_size, input_size)]

def get_init_inputs():
    return [input_size, layer_sizes, output_size]
        ```

        ## Relevant Verified Primitives from Knowledge Graph
        - `tile_aligned_gemm_groupnorm_fusion` (+22.0%): Align GEMM output tile BLOCK_N == GroupSize so each Tensor Core CTA holds a complete GroupNorm group in registers, fusing Matmul+Swish+AddBias+GroupNorm with zero intermediate (M,N) DRAM traffic (1.22x compile, 2.63x eager, 100% Roofline).
- `split_causal_flash_relu_attention` (+108.9%): Custom tiled Flash-ReLU-Attention (no softmax state) with reverse-wave causal scheduling, mask-free interior loop, and 128x64 Q-tile reuse halving K/V DRAM reads (2.09x compile, 6.49x eager, 97.0% Roofline).
- `redux_shiftsort_bitonic_moe_topk` (+86.4%): Order-preserving IEEE-754 float<->u32 bijection + hardware redux.sync.max.u32 + O(1) register shift-sort network (cuts SHFLs 10x) + 2-warp cooperative Split-E 4-step parallel bitonic merge (E=256 at 307 GB/s = 92.8% roofline) + 8-lane quarter-warp 100%-coalesced store (E=64).
- `algebraic_linearity_colsum_gemv` (+1024.0%): Associative matrix-vector factoring transforms sum_j(X @ W^T) from O(MNK) GEMM into O(NK + MK) column-sum + fused uint4 CUDA NVRTC GEMV (11.24x compile, 341.5 GB/s, 100% Roofline).
- `partition_fn_cancellation_moe` (+304.0%): In softmax->topK->renormalize routing, global partition function Z cancels algebraically: renorm(topK(softmax(l))) == softmax(topK(l)). Eliminates E-way exp() and full-row reduction.

        ## Current Best Parent
        Best Parent: kb_blind_l3_001_g002_i1
Performance: 1.258x vs torch.compile | 1.234x vs eager | 55.9% Roofline (185.0 GB/s)
Diagnostics: Verified across 3 OOD checks: 1.26x compile / 1.23x eager (185.0 GB/s = 55.9% Roofline).
```python
"""
Silicon-Physics Hypothesis: 
The model consists of three large GEMMs (16k x 16k) with ReLU activations. On Blackwell (sm_120), 
the bottleneck is DRAM traffic for weights (2.5GB) and intermediate activations. 
To optimize:
1. Use cuBLAS (via F.linear) for the heavy GEMM compute to hit Tensor Core peaks.
2. Fuse the Bias + ReLU activation of the hidden layers into a single Triton kernel to eliminate 
   intermediate DRAM round-trips.
3. Pre-transpose weights in `build_optimized` to ensure `torch.matmul(x, w_t)` or `F.linear` 
   avoids runtime transposes and utilizes the most efficient memory access patterns.
4. Use vectorized loads/stores in Triton to maximize DRAM throughput for the activation fusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def fused_bias_relu_kernel(
    x_ptr, b_ptr, out_ptr,
    M, N,
    stride_xm, stride_xn,
    stride_om, stride_on,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr
):
    # Grid is (M/BLOCK_M, N/BLOCK_N)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    rn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    # Masking for dynamic shapes
    mask = (rm[:, None] < M) & (rn[None, :] < N)

    # Load bias (vectorized load across N)
    # Bias is shape (N,), so we load it once per row block or broadcast
    bias = tl.load(b_ptr + rn, mask=rn < N, other=0.0)

    # Load input
    # Using 64-bit offsets to prevent overflow on very large tensors
    x_offsets = rm[:, None].to(tl.int64) * stride_xm + rn[None, :].to(tl.int64) * stride_xn
    x = tl.load(x_ptr + x_offsets, mask=mask, other=0.0)

    # Compute Bias + ReLU
    x = x + bias[None, :]
    x = tl.where(x > 0, x, 0.0)

    # Store output
    out_offsets = rm[:, None].to(tl.int64) * stride_om + rn[None, :].to(tl.int64) * stride_on
    tl.store(out_ptr + out_offsets, x, mask=mask)

def apply_fused_bias_relu(x, bias):
    # Ensure input is contiguous for Triton kernel
    if not x.is_contiguous():
        x = x.contiguous()

    M, N = x.shape
    out = torch.empty_like(x)

    # Heuristic for block sizes: 
    # Larger N blocks to maximize vectorized memory access on the width (16384)
    BLOCK_SIZE_M = 16
    BLOCK_SIZE_N = 1024

    grid = (triton.cdiv(M, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))

    fused_bias_relu_kernel[grid](
        x, bias, out,
        M, N,
        x.stride(0), x.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_SIZE_M=BLOCK_SIZE_M, BLOCK_SIZE_N=BLOCK_SIZE_N,
        num_warps=8
    )
    return out

class OptimizedModel(nn.Module):
    def __init__(self, ref_model: nn.Module):
        super().__init__()
        # Extract and pre-process weights
        # We store weights in the format expected by F.linear (N, K)
        # but ensure they are contiguous to avoid overhead.

        # Layer 0: Linear(16384, 16384)
        self.w0 = nn.Parameter(ref_model.network[0].weight.detach().clone().contiguous())
        self.b0 = nn.Parameter(ref_model.network[0].bias.detach().clone().contiguous())

        # Layer 1: Linear(16384, 16384)
        self.w1 = nn.Parameter(ref_model.network[2].weight.detach().clone().contiguous())
        self.b1 = nn.Parameter(ref_model.network[2].bias.detach().clone().contiguous())

        # Layer 2: Linear(16384, 8192)
        self.w2 = nn.Parameter(ref_model.network[4].weight.detach().clone().contiguous())
        self.b2 = nn.Parameter(ref_model.network[4].bias.detach().clone().contiguous())

    def forward(self, x):
        # Layer 0: GEMM (cuBLAS) -> Fused Bias/ReLU (Triton)
        # We use torch.matmul(x, w.t()) which is equivalent to F.linear(x, w) 
        # but sometimes cleaner for intermediate fusion steps.
        # Note: F.linear(x, w, None) is used to avoid the internal bias add 
        # so we can fuse it ourselves.
        x = F.linear(x, self.w0, None)
        x = apply_fused_bias_relu(x, self.b0)

        # Layer 1: GEMM -> Fused Bias/ReLU
        x = F.linear(x, self.w1, None)
        x = apply_fused_bias_relu(x, self.b1)

        # Layer 2: Final Linear (GEMM + Bias)
        # No ReLU here, so standard F.linear is optimal.
        x = F.linear(x, self.w2, self.b2)

        return x

def build_optimized(ref_model: nn.Module):
    """
    Constructs the optimized version of the model by extracting parameters
    and using fused Triton kernels for the activation stages.
    """
    return OptimizedModel(ref_model)
```

        ## Recent Failures / Dead-Ends to Avoid
        (None)

        ## Strict Requirements
        1. Because `Model` holds learned weights/buffers, expose `def build_optimized(ref_model: torch.nn.Module):` returning a callable `( *inputs ) -> output` (or `nn.Module`) initialized directly from `ref_model`'s exact parameters/buffers (e.g. `ref_model.gemm.weight`, `ref_model.bn.running_mean`). You MAY pre-fold mathematically equivalent eval-mode weights/scales/BatchNorms once inside `build_optimized(ref_model)` (zero runtime overhead!) and execute custom fused Triton (`@triton.jit`) or CUDA NVRTC (`compile_cuda_source`) kernels during forward!
2. Do NOT wrap `ref_model.forward` directly and do NOT use `torch.compile(...)` as a shortcut — write genuine fused Triton (`@triton.jit`) or native CUDA C++/PTX kernels (you may combine cuBLAS/cuDNN `F.linear`/`F.conv*` with custom fused Triton/CUDA epilogues, algebraic weight folding, or custom kernels where faster).
        3. Must pass ALL out-of-distribution dynamic shapes and stress distributions (`normal`, `uniform_shifted`, `extreme`) against an exact FP32 oracle (`allow_tf32=False`) with `atol=1e-2, rtol=1e-2` (normal) / `5e-2, 2e-2` (extreme/FP16). Always preserve exact output shape, dtype, and contiguity.
        4. General Silicon-Physics Guidance: for heavy dense Conv/GEMM stages, cuBLAS/cuDNN (via `F.linear`/`F.conv*`) is already near Tensor-Core peak—maximize speedups by (a) algebraically folding eval-mode affine/Scale/BatchNorm ops into weights, (b) fusing multi-op epilogues/normalizations/activations/pooling/reductions into single-pass `@triton.jit` or NVRTC CUDA kernels to eliminate intermediate DRAM round-trips, and (c) eliminating redundant transposes/allocations. In Triton 3.x, pass `input_precision="ieee"` (NOT `precision=`) to `tl.dot` on FP32 tensors so accuracy passes the exact FP32 oracle (`allow_tf32=False`), and keep shared memory under 96 KB (`num_stages <= 2` for large blocks). Make sure every tensor is contiguous before Triton/CUDA pointer indexing, avoid integer overflow on large tensors (`tl.int64` offsets if `numel >= 2**31`), and keep register pressure low.
        5. Return ONLY valid Python code inside a single ```python ... ``` code fence, with a brief docstring on line 1 stating your silicon-physics hypothesis.
