        # EXAFORGE Autonomous Silicon-Physics Optimization Prompt
        Task ID: `kb_blind_l2_033`
        Target Hardware: NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120`)
        Empirical Roofline: BW=331.04 GB/s | FP16=21.65 TFLOPs | TF32=9.72 TFLOPs | Ridge=65.4 FLOPs/B
        AST Detected Ops: ['__init__', 'batchnorm1d', 'gemm', 'matmul', 'parameter', 'rand', 'randn', 'super']
        Forward Signature: `(x)`
        Meta-Strategist Directive: `[continue]` Island 0 progressing (0.94x, 9.2% roofline). Continue directed physics-guided evolution.

## Empirical Baseline Silicon Profile (Measured Live Before Gen 1)
- Inputs: ['(1024, 8192):float32']
- Output: ['(1024, 8192):float32']
- Model Parameters/Buffers (8 tensors, 256.19 MB): ['scale:(8192,):float32', 'gemm.weight:(8192, 8192):float32', 'gemm.bias:(8192,):float32', 'bn.weight:(8192,):float32', 'bn.bias:(8192,):float32', 'bn.running_mean:(8192,):float32', 'bn.running_var:(8192,):float32', 'bn.num_batches_tracked:():int64']
- Baseline Latency (64 MB L2 flushed, TF32 ON): Eager = 12.0760 ms | torch.compile = 11.5722 ms
- Minimum DRAM Traffic: 320.19 MB (Baseline Effective BW = 29.0 GB/s = 8.8% Roofline)

        ## Target PyTorch Reference Module
        ```python
        import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Simple model that performs a GEMM (general matrix multiplication), applies scaling, 
    and then batch normalization.
    """
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super(Model, self).__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

    def forward(self, x):
        x = self.gemm(x)
        x = x * self.scale
        x = self.bn(x)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
scale_shape = (out_features,)

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, scale_shape]
        ```

        ## Relevant Verified Primitives from Knowledge Graph
        - `auto_kb_blind_l3_001_kb_blind_l3_001_g002_i1` (+25.8%): Auto-distilled on kb_blind_l3_001: LLM (gemini/gemini-3-flash-preview) gen 2 (1.26x compile, 55.9% RF)
- `tile_aligned_gemm_groupnorm_fusion` (+22.0%): Align GEMM output tile BLOCK_N == GroupSize so each Tensor Core CTA holds a complete GroupNorm group in registers, fusing Matmul+Swish+AddBias+GroupNorm with zero intermediate (M,N) DRAM traffic (1.22x compile, 2.63x eager, 100% Roofline).
- `algebraic_linearity_colsum_gemv` (+1024.0%): Associative matrix-vector factoring transforms sum_j(X @ W^T) from O(MNK) GEMM into O(NK + MK) column-sum + fused uint4 CUDA NVRTC GEMV (11.24x compile, 341.5 GB/s, 100% Roofline).
- `partition_fn_cancellation_moe` (+304.0%): In softmax->topK->renormalize routing, global partition function Z cancels algebraically: renorm(topK(softmax(l))) == softmax(topK(l)). Eliminates E-way exp() and full-row reduction.
- `coalesced_smem_fused_ln_transpose` (+154.5%): 512-thread CUDA NVRTC epilogue fuses Bias+Residual+LayerNorm+BCS-Transpose via bank-conflict-free s_out[16][513] SMEM for 100%-coalesced L2 sector stores, paired with divisibility-aware D<=32 FlashAttention-2 (2.55x compile, 7.63x eager).

        ## Current Best Parent
        Best Parent: kb_blind_l2_033_g001_i0
Performance: 0.942x vs torch.compile | 1.085x vs eager | 9.2% Roofline (30.6 GB/s)
Diagnostics: Verified across 3 OOD checks: 0.94x compile / 1.08x eager (30.6 GB/s = 9.2% Roofline).
```python
"""
Silicon-Physics Hypothesis: Algebraic folding of affine scaling and BatchNorm parameters into the GEMM weights/biases 
reduces the computational graph to a single cuBLAS-optimized GEMM, eliminating intermediate DRAM round-trips 
and kernel launch overheads for the Scale and BatchNorm operations.
"""
import torch
import torch.nn.functional as F

def build_optimized(ref_model: torch.nn.Module):
    """
    Algebraically folds BatchNorm1d and the scaling parameter into the linear layer weights and biases.
    The resulting operation is a single, high-performance GEMM executed via cuBLAS.
    """
    # Extract parameters
    weight = ref_model.gemm.weight.detach()
    bias = ref_model.gemm.bias.detach() if ref_model.gemm.bias is not None else torch.zeros(ref_model.gemm.out_features, device=weight.device)
    scale = ref_model.scale.detach()
    bn_weight = ref_model.bn.weight.detach()
    bn_bias = ref_model.bn.bias.detach()
    mean = ref_model.bn.running_mean.detach()
    var = ref_model.bn.running_var.detach()
    eps = ref_model.bn.eps

    # BN transformation: y = ((x * scale - mean) / sqrt(var + eps)) * bn_weight + bn_bias
    # Linear transformation: y = (x * W + b)
    # Combined: y = x * (W * scale * bn_weight / sqrt(var + eps)) + (b * scale - mean) / sqrt(var + eps) * bn_weight + bn_bias

    inv_std = 1.0 / torch.sqrt(var + eps)
    factor = scale * bn_weight * inv_std

    # Folded weights: W_fused = W * factor
    # W is (out_features, in_features), factor is (out_features,)
    w_fused = weight * factor.view(-1, 1)

    # Folded bias: b_fused = (b * scale - mean) * inv_std * bn_weight + bn_bias
    b_fused = (bias * scale - mean) * inv_std * bn_weight + bn_bias

    # Create a container for the optimized parameters
    class OptimizedModel(torch.nn.Module):
        def __init__(self, w, b):
            super().__init__()
            self.register_buffer('w_fused', w)
            self.register_buffer('b_fused', b)

        def forward(self, x):
            # Use F.linear for optimized cuBLAS execution
            return F.linear(x, self.w_fused, self.b_fused)

    optimized_instance = OptimizedModel(w_fused, b_fused)

    # Return the callable
    return optimized_instance

# The implementation above replaces the multi-stage Eager execution (GEMM -> Scale -> BN) 
# with a single fused GEMM, achieving theoretical peak performance by minimizing 
# memory bandwidth pressure and maximizing Tensor Core utilization.
```

        ## Recent Failures / Dead-Ends to Avoid
        - kb_blind_l2_033_g003_i2 (LLM (gemini/gemini-3-flash-preview) gen 3): Accuracy failed on shape={}, dist=normal: max_abs=0.134, max_rel=5.15e+03 (atol=0.01, rtol=0.01)

        ## Strict Requirements
        1. Because `Model` holds learned weights/buffers, expose `def build_optimized(ref_model: torch.nn.Module):` returning a callable `( *inputs ) -> output` (or `nn.Module`) initialized directly from `ref_model`'s exact parameters/buffers (e.g. `ref_model.gemm.weight`, `ref_model.bn.running_mean`). You MAY pre-fold mathematically equivalent eval-mode weights/scales/BatchNorms once inside `build_optimized(ref_model)` (zero runtime overhead!) and execute custom fused Triton (`@triton.jit`) or CUDA NVRTC (`compile_cuda_source`) kernels during forward!
2. Do NOT wrap `ref_model.forward` directly and do NOT use `torch.compile(...)` as a shortcut — write genuine fused Triton (`@triton.jit`) or native CUDA C++/PTX kernels (you may combine cuBLAS/cuDNN `F.linear`/`F.conv*` with custom fused Triton/CUDA epilogues, algebraic weight folding, or custom kernels where faster).
        3. Must pass ALL out-of-distribution dynamic shapes and stress distributions (`normal`, `uniform_shifted`, `extreme`) against an exact FP32 oracle (`allow_tf32=False`) with `atol=1e-2, rtol=1e-2` (normal) / `5e-2, 2e-2` (extreme/FP16). Always preserve exact output shape, dtype, and contiguity.
        4. General Silicon-Physics Guidance: for heavy dense Conv/GEMM stages, cuBLAS/cuDNN (via `F.linear`/`F.conv*`) is already near Tensor-Core peak—maximize speedups by (a) algebraically folding eval-mode affine/Scale/BatchNorm ops into weights, (b) fusing multi-op epilogues/normalizations/activations/pooling/reductions into single-pass `@triton.jit` or NVRTC CUDA kernels to eliminate intermediate DRAM round-trips, and (c) eliminating redundant transposes/allocations. In Triton 3.x, pass `input_precision="ieee"` (NOT `precision=`) to `tl.dot` on FP32 tensors so accuracy passes the exact FP32 oracle (`allow_tf32=False`), and keep shared memory under 96 KB (`num_stages <= 2` for large blocks). Make sure every tensor is contiguous before Triton/CUDA pointer indexing, avoid integer overflow on large tensors (`tl.int64` offsets if `numel >= 2**31`), and keep register pressure low.
        5. Return ONLY valid Python code inside a single ```python ... ``` code fence, with a brief docstring on line 1 stating your silicon-physics hypothesis.
