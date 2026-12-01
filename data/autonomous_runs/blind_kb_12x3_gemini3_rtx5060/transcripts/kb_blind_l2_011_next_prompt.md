        # EXAFORGE Autonomous Silicon-Physics Optimization Prompt
        Task ID: `kb_blind_l2_011`
        Target Hardware: NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120`)
        Empirical Roofline: BW=331.04 GB/s | FP16=21.65 TFLOPs | TF32=9.72 TFLOPs | Ridge=65.4 FLOPs/B
        AST Detected Ops: ['__init__', 'batch_norm', 'batchnorm2d', 'conv_transpose', 'convtranspose2d', 'groupnorm', 'max_pool', 'maxpool2d', 'rand', 'super', 'tanh']
        Forward Signature: `(x)`
        Meta-Strategist Directive: `[continue]` Island 0 progressing (0.00x, 0.0% roofline). Continue directed physics-guided evolution.

## Empirical Baseline Silicon Profile (Measured Live Before Gen 1)
- Inputs: ['(512, 64, 32, 32):float32']
- Output: ['(512, 128, 17, 17):float32']
- Model Parameters/Buffers (9 tensors, 0.79 MB): ['conv_transpose.weight:(64, 128, 5, 5):float32', 'conv_transpose.bias:(128,):float32', 'batch_norm.weight:(128,):float32', 'batch_norm.bias:(128,):float32', 'group_norm.weight:(128,):float32', 'group_norm.bias:(128,):float32', 'batch_norm.running_mean:(128,):float32', 'batch_norm.running_var:(128,):float32', 'batch_norm.num_batches_tracked:():int64']
- Baseline Latency (64 MB L2 flushed, TF32 ON): Eager = 30.6495 ms | torch.compile = 26.5656 ms
- Minimum DRAM Traffic: 201.03 MB (Baseline Effective BW = 7.9 GB/s = 2.4% Roofline)

        ## Target PyTorch Reference Module
        ```python
        import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs a transposed convolution, batch normalization, tanh activation, max pooling, and group normalization.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, num_groups):
        super(Model, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.tanh = nn.Tanh()
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.batch_norm(x)
        x = self.tanh(x)
        x = self.max_pool(x)
        x = self.group_norm(x)
        return x

batch_size = 512
in_channels  = 64  
out_channels = 128  
height = width = 2048  
kernel_size  = 5
stride       = 1  
padding      = 1
groups       = 8
num_groups   = 8
height, width = 32, 32

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, groups, num_groups]
        ```

        ## Relevant Verified Primitives from Knowledge Graph
        - `auto_kb_blind_l3_001_kb_blind_l3_001_g002_i1` (+25.8%): Auto-distilled on kb_blind_l3_001: LLM (gemini/gemini-3-flash-preview) gen 2 (1.26x compile, 55.9% RF)
- `tile_aligned_gemm_groupnorm_fusion` (+22.0%): Align GEMM output tile BLOCK_N == GroupSize so each Tensor Core CTA holds a complete GroupNorm group in registers, fusing Matmul+Swish+AddBias+GroupNorm with zero intermediate (M,N) DRAM traffic (1.22x compile, 2.63x eager, 100% Roofline).
- `algebraic_linearity_colsum_gemv` (+1024.0%): Associative matrix-vector factoring transforms sum_j(X @ W^T) from O(MNK) GEMM into O(NK + MK) column-sum + fused uint4 CUDA NVRTC GEMV (11.24x compile, 341.5 GB/s, 100% Roofline).
- `partition_fn_cancellation_moe` (+304.0%): In softmax->topK->renormalize routing, global partition function Z cancels algebraically: renorm(topK(softmax(l))) == softmax(topK(l)). Eliminates E-way exp() and full-row reduction.
- `coalesced_smem_fused_ln_transpose` (+154.5%): 512-thread CUDA NVRTC epilogue fuses Bias+Residual+LayerNorm+BCS-Transpose via bank-conflict-free s_out[16][513] SMEM for 100%-coalesced L2 sector stores, paired with divisibility-aware D<=32 FlashAttention-2 (2.55x compile, 7.63x eager).

        ## Current Best Parent
        (No passing custom kernel yet — synthesize a clean, high-performance fused seed kernel.)

        ## Recent Failures / Dead-Ends to Avoid
        - kb_blind_l2_011_g001_i0 (LLM (gemini/gemini-3-flash-preview) gen 1): Accuracy failed on shape={}, dist=normal: max_abs=0.0399, max_rel=409 (atol=0.01, rtol=0.01)
- kb_blind_l2_011_g002_i1 (LLM (gemini/gemini-3-flash-preview) gen 2): Subprocess failed (exit=1): , codegen_fns, module_map, context)
  File ".venv/lib/python3.10/site-packages/triton/compiler/compiler.py", line 80, in make_ir
    return ast_to_ttir(self.fn, self, context=context, options=options, codegen_fns=codegen_fns,
triton.compiler.errors.CompilationError: at 65:10:
    v00 = tl.load(x_base_ptr + h_in_base * stride_xh + w_in_base * stride_xw, mask & (c_idx < C_per_G), other=-float('inf'))
    v01 = tl.load(x_base_ptr + h_in_base * stride_xh + (w_in_base + 1) * stride_xw, mask & (c_idx < C_per_G), other=-float('inf'))
    v10 = tl.load(x_base_ptr + (h_in_base + 1) * stride_xh + w_in_base * stride_xw, mask & (c_idx < C_per_G), other=-float('inf'))
    v11 = tl.load(x_base_ptr + (h_in_base + 1) * stride_xh + (w_in_base + 1) * stride_xw, mask & (c_idx < C_per_G), other=-float('inf'))

    # Max Pool
    max_v = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))

    # Tanh (Monotonic, so MaxPool(Tanh) == Tanh(MaxPool))
    # We use tl.extra.cuda.libdevice.tanh if available or a custom implementation
    # Triton's tl.tanh is standard
    val = tl.tanh(max_v)
          ^
AttributeError("module 'triton.language' has no attribute 'tanh'")
- kb_blind_l2_011_g003_i2 (LLM (gemini/gemini-3-flash-preview) gen 3): Subprocess failed (exit=1): kernel = self.compile(src, target=target, options=options.__dict__)
  File ".venv/lib/python3.10/site-packages/triton/compiler/compiler.py", line 304, in compile
    module = src.make_ir(target, options, codegen_fns, module_map, context)
  File ".venv/lib/python3.10/site-packages/triton/compiler/compiler.py", line 80, in make_ir
    return ast_to_ttir(self.fn, self, context=context, options=options, codegen_fns=codegen_fns,
triton.compiler.errors.CompilationError: at 59:22:
                # Tanh is monotonic: max(tanh(x)) == tanh(max(x))
                m = v00
                if v01 > m: m = v01
                if v10 > m: m = v10
                if v11 > m: m = v11

                # Tanh
                # Triton doesn't have tl.tanh in some versions, use fast_tanh approximation or exp
                # exp_2x = tl.exp(2.0 * m)
                # val = (exp_2x - 1.0) / (exp_2x + 1.0)
                # Actually, Triton 3.0+ has tl.extra.cuda.libdevice.tanh or we can use:
                val = tl.libdevice.tanh(m)
                      ^
AttributeError("module 'triton.language' has no attribute 'libdevice'")

        ## Strict Requirements
        1. Because `Model` holds learned weights/buffers, expose `def build_optimized(ref_model: torch.nn.Module):` returning a callable `( *inputs ) -> output` (or `nn.Module`) initialized directly from `ref_model`'s exact parameters/buffers (e.g. `ref_model.gemm.weight`, `ref_model.bn.running_mean`). You MAY pre-fold mathematically equivalent eval-mode weights/scales/BatchNorms once inside `build_optimized(ref_model)` (zero runtime overhead!) and execute custom fused Triton (`@triton.jit`) or CUDA NVRTC (`compile_cuda_source`) kernels during forward!
2. Do NOT wrap `ref_model.forward` directly and do NOT use `torch.compile(...)` as a shortcut — write genuine fused Triton (`@triton.jit`) or native CUDA C++/PTX kernels (you may combine cuBLAS/cuDNN `F.linear`/`F.conv*` with custom fused Triton/CUDA epilogues, algebraic weight folding, or custom kernels where faster).
        3. Must pass ALL out-of-distribution dynamic shapes and stress distributions (`normal`, `uniform_shifted`, `extreme`) against an exact FP32 oracle (`allow_tf32=False`) with `atol=1e-2, rtol=1e-2` (normal) / `5e-2, 2e-2` (extreme/FP16). Always preserve exact output shape, dtype, and contiguity.
        4. General Silicon-Physics Guidance: for heavy dense Conv/GEMM stages, cuBLAS/cuDNN (via `F.linear`/`F.conv*`) is already near Tensor-Core peak—maximize speedups by (a) algebraically folding eval-mode affine/Scale/BatchNorm ops into weights, (b) fusing multi-op epilogues/normalizations/activations/pooling/reductions into single-pass `@triton.jit` or NVRTC CUDA kernels to eliminate intermediate DRAM round-trips, and (c) eliminating redundant transposes/allocations. In Triton 3.x, pass `input_precision="ieee"` (NOT `precision=`) to `tl.dot` on FP32 tensors so accuracy passes the exact FP32 oracle (`allow_tf32=False`), and keep shared memory under 96 KB (`num_stages <= 2` for large blocks). Make sure every tensor is contiguous before Triton/CUDA pointer indexing, avoid integer overflow on large tensors (`tl.int64` offsets if `numel >= 2**31`), and keep register pressure low.
        5. Return ONLY valid Python code inside a single ```python ... ``` code fence, with a brief docstring on line 1 stating your silicon-physics hypothesis.
