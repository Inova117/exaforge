        # EXAFORGE Autonomous Silicon-Physics Optimization Prompt
        Task ID: `kb_blind_l2_001`
        Target Hardware: NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120`)
        Empirical Roofline: BW=331.04 GB/s | FP16=21.65 TFLOPs | TF32=9.72 TFLOPs | Ridge=65.4 FLOPs/B
        AST Detected Ops: ['__init__', 'conv', 'conv2d', 'parameter', 'rand', 'randn', 'relu', 'super']
        Forward Signature: `(x)`
        Meta-Strategist Directive: `[continue]` Island 0 progressing (0.94x, 10.1% roofline). Continue directed physics-guided evolution.

## Empirical Baseline Silicon Profile (Measured Live Before Gen 1)
- Inputs: ['(128, 64, 128, 128):float32']
- Output: ['(128, 128, 126, 126):float32']
- Model Parameters/Buffers (3 tensors, 0.28 MB): ['bias:(128, 1, 1):float32', 'conv.weight:(128, 64, 3, 3):float32', 'conv.bias:(128,):float32']
- Baseline Latency (64 MB L2 flushed, TF32 ON): Eager = 53.7262 ms | torch.compile = 46.1819 ms
- Minimum DRAM Traffic: 1504.53 MB (Baseline Effective BW = 34.2 GB/s = 10.3% Roofline)

        ## Target PyTorch Reference Module
        ```python
        import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Simple model that performs a convolution, applies ReLU, and adds a bias term.
    """
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super(Model, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape)) 

    def forward(self, x):
        x = self.conv(x)
        x = torch.relu(x)
        x = x + self.bias
        return x

batch_size = 128
in_channels  = 64  
out_channels = 128  
height = width = 128
kernel_size = 3
bias_shape = (out_channels, 1, 1)

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]
        ```

        ## Relevant Verified Primitives from Knowledge Graph
        - `split_causal_flash_relu_attention` (+108.9%): Custom tiled Flash-ReLU-Attention (no softmax state) with reverse-wave causal scheduling, mask-free interior loop, and 128x64 Q-tile reuse halving K/V DRAM reads (2.09x compile, 6.49x eager, 97.0% Roofline).
- `algebraic_linearity_colsum_gemv` (+1024.0%): Associative matrix-vector factoring transforms sum_j(X @ W^T) from O(MNK) GEMM into O(NK + MK) column-sum + fused uint4 CUDA NVRTC GEMV (11.24x compile, 341.5 GB/s, 100% Roofline).
- `partition_fn_cancellation_moe` (+304.0%): In softmax->topK->renormalize routing, global partition function Z cancels algebraically: renorm(topK(softmax(l))) == softmax(topK(l)). Eliminates E-way exp() and full-row reduction.
- `coalesced_smem_fused_ln_transpose` (+154.5%): 512-thread CUDA NVRTC epilogue fuses Bias+Residual+LayerNorm+BCS-Transpose via bank-conflict-free s_out[16][513] SMEM for 100%-coalesced L2 sector stores, paired with divisibility-aware D<=32 FlashAttention-2 (2.55x compile, 7.63x eager).
- `k_permuted_mma_hoisted_int4_splitk` (+96.6%): Commutative K-permutation isomorphism maps 128-bit streaming uint4 INT4 weights directly into Tensor Core mma.sync.m16n8k16 (f32.f16.f16.f32) with zero shuffles/SMEM, hoisting exact-FP32 group scale & zero-point outside MMA + in-CTA Split-K=8 SMEM reduction. Makes M=1..8 decode run at identical ~300 GB/s speed.

        ## Current Best Parent
        Best Parent: kb_blind_l2_001_g001_i0
Performance: 0.935x vs torch.compile | 1.170x vs eager | 10.1% Roofline (33.5 GB/s)
Diagnostics: Verified across 3 OOD checks: 0.94x compile / 1.17x eager (33.5 GB/s = 10.1% Roofline).
```python
"""
Silicon-Physics Hypothesis: Fuse Conv2d + ReLU + Bias-Addition into a single operation. 
By folding the 3D bias (out_channels, 1, 1) into the Conv2d's 1D bias and using a fused 
Triton epilogue for ReLU + secondary bias addition, we eliminate two DRAM round-trips.
Given the RTX 5060's high ridge point, cuDNN/F.conv2d is used for the heavy compute, 
while Triton handles the fused epilogue to maximize L2 cache residency.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def fused_relu_bias_kernel(
    x_ptr, 
    bias_ptr, 
    out_ptr, 
    n_elements, 
    channels, 
    hw, 
    BLOCK_SIZE: tl.constexpr
):
    # Each program handles a block of the flattened (N, C, H, W) tensor
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # Load data
    x = tl.load(x_ptr + offsets, mask=mask)

    # Calculate channel index for the bias: (index // (H*W)) % C
    # This maps the flat index back to the channel dimension
    channel_idx = (offsets // hw) % channels
    bias = tl.load(bias_ptr + channel_idx, mask=mask)

    # Apply ReLU(x) + bias
    # Note: The original model does ReLU then adds bias.
    res = tl.maximum(0.0, x) + bias

    tl.store(out_ptr + offsets, res, mask=mask)

class OptimizedModel(nn.Module):
    def __init__(self, ref_model: nn.Module):
        super().__init__()
        # Extract parameters from the reference model
        self.weight = ref_model.conv.weight
        self.conv_bias = ref_model.conv.bias
        # The secondary bias is (C, 1, 1). We flatten it to (C,) for the kernel.
        self.secondary_bias = ref_model.bias.view(-1)
        self.in_channels = ref_model.conv.in_channels
        self.out_channels = ref_model.conv.out_channels
        self.kernel_size = ref_model.conv.kernel_size
        self.stride = ref_model.conv.stride
        self.padding = ref_model.conv.padding
        self.dilation = ref_model.conv.dilation
        self.groups = ref_model.conv.groups

    def forward(self, x):
        # 1. High-performance Convolution (Tensor Core accelerated)
        # We keep the conv_bias here as cuDNN handles it extremely efficiently.
        x = F.conv2d(
            x, self.weight, self.conv_bias, 
            stride=self.stride, padding=self.padding, 
            dilation=self.dilation, groups=self.groups
        )

        # 2. Fused Epilogue: ReLU + Secondary Bias
        # Output shape: (N, C, H_out, W_out)
        N, C, H, W = x.shape
        n_elements = x.numel()
        hw = H * W

        # Ensure output is contiguous for Triton
        if not x.is_contiguous():
            x = x.contiguous()

        out = torch.empty_like(x)

        grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)

        # Use a large block size to saturate the RTX 5060 SMs
        fused_relu_bias_kernel[grid](
            x, 
            self.secondary_bias, 
            out, 
            n_elements, 
            C, 
            hw, 
            BLOCK_SIZE=1024
        )

        return out

def build_optimized(ref_model: torch.nn.Module):
    """
    Builds the optimized version of the model by fusing the ReLU and secondary bias 
    into a single Triton kernel following the convolution.
    """
    # Ensure model is in eval mode for potential folding (though not strictly needed for this graph)
    ref_model.eval()
    return OptimizedModel(ref_model)

# Verification logic for the environment
if __name__ == "__main__":
    # Setup
    batch_size, in_c, out_c, h, w = 128, 64, 128, 128, 128
    k_size = 3
    b_shape = (out_c, 1, 1)

    ref = nn.Module()
    ref.conv = nn.Conv2d(in_c, out_c, k_size)
    ref.bias = nn.Parameter(torch.randn(b_shape))

    def ref_forward(x):
        x = ref.conv(x)
        x = torch.relu(x)
        x = x + ref.bias
        return x

    ref.forward = ref_forward

    opt = build_optimized(ref)
    input_tensor = torch.randn(batch_size, in_c, h, w).cuda()
    ref.cuda()
    opt.cuda()

    with torch.no_grad():
        expected = ref(input_tensor)
        actual = opt(input_tensor)

    diff = torch.abs(expected - actual).max()
    print(f"Max difference: {diff.item()}")
    assert diff < 1e-2, "Accuracy check failed"
```

        ## Recent Failures / Dead-Ends to Avoid
        - kb_blind_l2_001_g003_i2 (LLM (gemini/gemini-3-flash-preview) gen 3): Accuracy failed on shape={}, dist=normal: max_abs=2.32, max_rel=1 (atol=0.01, rtol=0.01)

        ## Strict Requirements
        1. Because `Model` holds learned weights/buffers, expose `def build_optimized(ref_model: torch.nn.Module):` returning a callable `( *inputs ) -> output` (or `nn.Module`) initialized directly from `ref_model`'s exact parameters/buffers (e.g. `ref_model.gemm.weight`, `ref_model.bn.running_mean`). You MAY pre-fold mathematically equivalent eval-mode weights/scales/BatchNorms once inside `build_optimized(ref_model)` (zero runtime overhead!) and execute custom fused Triton (`@triton.jit`) or CUDA NVRTC (`compile_cuda_source`) kernels during forward!
2. Do NOT wrap `ref_model.forward` directly and do NOT use `torch.compile(...)` as a shortcut — write genuine fused Triton (`@triton.jit`) or native CUDA C++/PTX kernels (you may combine cuBLAS/cuDNN `F.linear`/`F.conv*` with custom fused Triton/CUDA epilogues, algebraic weight folding, or custom kernels where faster).
        3. Must pass ALL out-of-distribution dynamic shapes and stress distributions (`normal`, `uniform_shifted`, `extreme`) against an exact FP32 oracle (`allow_tf32=False`) with `atol=1e-2, rtol=1e-2` (normal) / `5e-2, 2e-2` (extreme/FP16). Always preserve exact output shape, dtype, and contiguity.
        4. General Silicon-Physics Guidance: for heavy dense Conv/GEMM stages, cuBLAS/cuDNN (via `F.linear`/`F.conv*`) is already near Tensor-Core peak—maximize speedups by (a) algebraically folding eval-mode affine/Scale/BatchNorm ops into weights, (b) fusing multi-op epilogues/normalizations/activations/pooling/reductions into single-pass `@triton.jit` or NVRTC CUDA kernels to eliminate intermediate DRAM round-trips, and (c) eliminating redundant transposes/allocations. In Triton 3.x, pass `input_precision="ieee"` (NOT `precision=`) to `tl.dot` on FP32 tensors so accuracy passes the exact FP32 oracle (`allow_tf32=False`), and keep shared memory under 96 KB (`num_stages <= 2` for large blocks). Make sure every tensor is contiguous before Triton/CUDA pointer indexing, avoid integer overflow on large tensors (`tl.int64` offsets if `numel >= 2**31`), and keep register pressure low.
        5. Return ONLY valid Python code inside a single ```python ... ``` code fence, with a brief docstring on line 1 stating your silicon-physics hypothesis.
