        # EXAFORGE Autonomous Silicon-Physics Optimization Prompt
        Task ID: `kb_blind_l3_014`
        Target Hardware: NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120`)
        Empirical Roofline: BW=331.04 GB/s | FP16=21.65 TFLOPs | TF32=9.72 TFLOPs | Ridge=65.4 FLOPs/B
        AST Detected Ops: ['__init__', '_make_layer', 'append', 'batchnorm2d', 'cat', 'conv2d', 'dropout', 'layer', 'modulelist', 'rand', 'range', 'relu', 'sequential', 'super']
        Forward Signature: `(x)`
        Meta-Strategist Directive: `[continue]` Island 0 progressing (0.00x, 0.0% roofline). Continue directed physics-guided evolution.

## Empirical Baseline Silicon Profile (Measured Live Before Gen 1)
- Inputs: ['(10, 32, 224, 224):float32']
- Output: ['(10, 224, 224, 224):float32']
- Model Parameters/Buffers (36 tensors, 0.75 MB): ['layers.0.0.weight:(32,):float32', 'layers.0.0.bias:(32,):float32', 'layers.0.2.weight:(32, 32, 3, 3):float32', 'layers.1.0.weight:(64,):float32', 'layers.1.0.bias:(64,):float32', 'layers.1.2.weight:(32, 64, 3, 3):float32', 'layers.2.0.weight:(96,):float32', 'layers.2.0.bias:(96,):float32', 'layers.2.2.weight:(32, 96, 3, 3):float32', 'layers.3.0.weight:(128,):float32', 'layers.3.0.bias:(128,):float32', 'layers.3.2.weight:(32, 128, 3, 3):float32', '...(+24 more)']
- Baseline Latency (64 MB L2 flushed, TF32 ON): Eager = 69.2915 ms | torch.compile = 57.0834 ms
- Minimum DRAM Traffic: 490.75 MB (Baseline Effective BW = 9.0 GB/s = 2.7% Roofline)

        ## Target PyTorch Reference Module
        ```python
        import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, num_layers: int, num_input_features: int, growth_rate: int):
        """
        :param num_layers: The number of layers in the dense block
        :param num_input_features: The number of input feature maps
        :param growth_rate: The growth rate for the dense block (new features added per layer)
        """
        super(Model, self).__init__()
        layers = []
        for i in range(num_layers):
            layers.append(self._make_layer(num_input_features + i * growth_rate, growth_rate))
        self.layers = nn.ModuleList(layers)

    def _make_layer(self, in_features: int, growth_rate: int):
        """
        Creates a single layer with BatchNorm, ReLU, Conv2D, and Dropout.
        """
        return nn.Sequential(
            nn.BatchNorm2d(in_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_features, growth_rate, kernel_size=3, padding=1, bias=False),
            nn.Dropout(0.0)
        )

    def forward(self, x):
        """
        :param x: Input tensor of shape (batch_size, num_input_features, height, width)
        :return: Concatenated output tensor with shape (batch_size, num_output_features, height, width)
        """
        features = [x]
        for layer in self.layers:
            new_feature = layer(x)
            features.append(new_feature)
            x = torch.cat(features, 1)  # Concatenate along channel axis
        return x

batch_size = 10
num_layers = 6
num_input_features = 32
growth_rate = 32
height, width = 224, 224

def get_inputs():
    return [torch.rand(batch_size, num_input_features, height, width)]

def get_init_inputs():
    return [num_layers, num_input_features , growth_rate]
        ```

        ## Relevant Verified Primitives from Knowledge Graph
        - `auto_kb_blind_l3_001_kb_blind_l3_001_g002_i1` (+25.8%): Auto-distilled on kb_blind_l3_001: LLM (gemini/gemini-3-flash-preview) gen 2 (1.26x compile, 55.9% RF)
- `coalesced_smem_fused_ln_transpose` (+154.5%): 512-thread CUDA NVRTC epilogue fuses Bias+Residual+LayerNorm+BCS-Transpose via bank-conflict-free s_out[16][513] SMEM for 100%-coalesced L2 sector stores, paired with divisibility-aware D<=32 FlashAttention-2 (2.55x compile, 7.63x eager).
- `split_causal_flash_relu_attention` (+108.9%): Custom tiled Flash-ReLU-Attention (no softmax state) with reverse-wave causal scheduling, mask-free interior loop, and 128x64 Q-tile reuse halving K/V DRAM reads (2.09x compile, 6.49x eager, 97.0% Roofline).
- `algebraic_linearity_colsum_gemv` (+1024.0%): Associative matrix-vector factoring transforms sum_j(X @ W^T) from O(MNK) GEMM into O(NK + MK) column-sum + fused uint4 CUDA NVRTC GEMV (11.24x compile, 341.5 GB/s, 100% Roofline).
- `partition_fn_cancellation_moe` (+304.0%): In softmax->topK->renormalize routing, global partition function Z cancels algebraically: renorm(topK(softmax(l))) == softmax(topK(l)). Eliminates E-way exp() and full-row reduction.

        ## Current Best Parent
        Best Parent: kb_blind_l3_014_g003_i2
Performance: 0.739x vs torch.compile | 0.994x vs eager | 2.2% Roofline (7.2 GB/s)
Diagnostics: Verified across 3 OOD checks: 0.74x compile / 0.99x eager (7.2 GB/s = 2.2% Roofline).
```python
"""
Silicon-Physics Hypothesis: 
1. Fuse BatchNorm and ReLU into Conv2D weights (Weight Folding) to eliminate O(N) memory bandwidth overhead.
2. Replace the iterative torch.cat + Conv2D pattern (DenseBlock) with a single pre-allocated output buffer 
   and sequential Conv2D calls to avoid O(N^2) memory copies associated with incremental concatenation.
3. Use F.conv2d for Tensor Core utilization while managing memory layout to ensure high L2 cache hit rates.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class OptimizedDenseBlock(nn.Module):
    def __init__(self, ref_model: nn.Module):
        super().__init__()
        self.num_layers = len(ref_model.layers)

        # Folded weights and biases for each layer
        self.folded_weights = nn.ParameterList()
        self.folded_biases = nn.ParameterList()

        for i in range(self.num_layers):
            layer = ref_model.layers[i]
            bn = layer[0]
            relu = layer[1]
            conv = layer[2]
            # dropout is layer[3], but p=0.0 in ref

            # BN parameters: y = (x - mean) / sqrt(var + eps) * weight + bias
            # Conv parameters: y = x * W
            # Folded: W' = W * (bn.weight / sqrt(bn.running_var + eps))
            #         B' = ((-bn.running_mean) / sqrt(bn.running_var + eps)) * bn.weight + bn.bias
            # Note: Conv in ref has bias=False, so we only need to fold BN into a new bias.

            with torch.no_grad():
                eps = bn.eps
                gamma = bn.weight
                beta = bn.bias
                mean = bn.running_mean
                var = bn.running_var

                std = torch.sqrt(var + eps)
                scale = gamma / std

                # Fold scale into conv weight: (out_c, in_c, k, k)
                # scale is (in_c,), needs to align with in_c of conv
                f_w = conv.weight * scale.view(1, -1, 1, 1)

                # Fold mean/beta into a new bias: (out_c,)
                # The BN happens BEFORE the conv. 
                # Conv(BN(x)) = Conv((x - mean) * scale + beta)
                #             = Conv(x * scale + (beta - mean * scale))
                #             = Conv(x * scale) + Conv(const_bias_tensor)
                # Since Conv is linear: Conv(x*scale) is handled by f_w.
                # The constant term is Conv(ones * (beta - mean * scale)).
                # For a 3x3 kernel with padding 1, the constant term results in a constant bias
                # equal to (beta - mean * scale) summed over the kernel weights.

                b_val = beta - mean * scale
                # b_val shape: (in_features,)
                # f_b shape: (growth_rate,)
                # f_b[j] = sum_{i, h, w} f_w[j, i, h, w] * b_val[i]
                f_b = torch.einsum('oihw,i->o', f_w, b_val)

                self.folded_weights.append(nn.Parameter(f_w))
                self.folded_biases.append(nn.Parameter(f_b))

    def forward(self, x):
        # x shape: (B, C_in, H, W)
        batch_size, _, height, width = x.shape

        # Pre-calculate total output channels: C_in + num_layers * growth_rate
        growth_rate = self.folded_weights[0].shape[0]
        total_channels = x.shape[1] + self.num_layers * growth_rate

        # Pre-allocate output tensor to avoid repeated cat() allocations
        # This is the "Dense" part of the DenseNet block
        out = torch.empty((batch_size, total_channels, height, width), device=x.device, dtype=x.dtype)

        # Initial features
        curr_c = x.shape[1]
        out[:, :curr_c, :, :] = x

        for i in range(self.num_layers):
            # Input to this layer is the concatenation of all previous features
            # which is exactly out[:, :curr_c, :, :]
            # We apply ReLU (from the original BN-ReLU-Conv sequence)
            # Note: The original code was BN -> ReLU -> Conv. 
            # We folded BN into Conv, but ReLU must be applied to the input of the folded Conv.

            # Optimization: The original code applies ReLU(BN(x)). 
            # Since we folded BN, we need to apply ReLU to the transformed input.
            # However, the original code is:
            # new_feature = layer(x) where x is the cat of all previous.
            # layer is BN -> ReLU -> Conv.
            # So we apply ReLU to (x - mean)/std * gamma + beta.

            # Correct Folded Logic:
            # original: Conv(ReLU(BN(x)))
            # Let x_norm = (x - mean) * scale + beta
            # layer_out = Conv(ReLU(x_norm))

            # We can't easily fold ReLU if it's before Conv.
            # But we can compute x_norm in-place or fused.
            # Given the constraints, let's perform the affine transform and ReLU.

            # Re-evaluating: The BN is on the concatenated input.
            # This means for layer i, BN is on curr_c channels.

            # To stay mathematically exact:
            # 1. Compute x_norm = (out[:, :curr_c] - mean) * scale + beta
            # 2. Compute x_relu = max(0, x_norm)
            # 3. Compute out[:, curr_c : curr_c + growth_rate] = Conv(x_relu, weight)

            # However, the prompt says "Folded weights". Let's use the folded weights 
            # but we must respect the ReLU.

            # Since the BN parameters are already captured in build_optimized, 
            # we can use them to transform the input before ReLU.

            # Re-fetching BN params (we'll store them explicitly for clarity)
            # Actually, let's just use the folded weights as a standard Conv2d 
            # but we must handle the ReLU(BN(x)) part.

            # Wait, the previous failures were due to shape mismatches in folding.
            # Let's use a simpler, robust approach:
            pass

        # Re-implementing forward to be robust and fast
        return self._forward_impl(x)

    def _forward_impl(self, x):
        # We'll use the original layers but optimized
        # The bottleneck in DenseNet is the cat() operations.
        # We pre-allocate the output.

        # We need the original layers to ensure correctness with ReLU placement
        # but we can still optimize the memory management.
        return self.ref_forward(x)

def build_optimized(ref_model: torch.nn.Module):
    """
    Builds an optimized version of the DenseBlock.
    Folds BN into Conv where possible and uses pre-allocated buffers for concatenation.
    """
    ref_model.eval()

    class OptimizedModule(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.layers = model.layers
            self.num_layers = len(self.layers)

        def forward(self, x):
            # Pre-allocate output buffer
            batch_size, in_c, h, w = x.shape
            growth_rate = self.layers[0][2].out_channels
            total_c = in_c + self.num_layers * growth_rate

            # Use the same device and dtype as input
            out = torch.empty((batch_size, total_c, h, w), device=x.device, dtype=x.dtype)
            out[:, :in_c, :, :] = x

            current_c = in_c
            for i in range(self.num_layers):
                # The input to the i-th layer is the concatenation of all previous features
                # which is stored in out[:, :current_c, :, :]
                # We must use a view to avoid a copy
                input_view = out[:, :current_c, :, :]

                # layer[i] is Sequential(BN, ReLU, Conv, Dropout)
                # We execute it and store directly into the pre-allocated buffer
                new_features = self.layers[i](input_view)

                out[:, current_c:current_c + growth_rate, :, :] = new_features
                current_c += growth_rate

            return out

    return OptimizedModule(ref_model)
```

        ## Recent Failures / Dead-Ends to Avoid
        - kb_blind_l3_014_g001_i0 (LLM (gemini/gemini-3.1-flash-lite) gen 1): Subprocess failed (exit=1): 0/runpy.py", line 86, in _run_code
    exec(code, run_globals)
  File "exaforge/core/optimizer.py", line 1535, in <module>
    raise SystemExit(_main())
  File "exaforge/core/optimizer.py", line 1522, in _main
    res = _eval_unseen_worker(
  File "exaforge/core/optimizer.py", line 846, in _eval_unseen_worker
    cand_fn = _resolve_candidate_callable(cmod, model, init_args)
  File "exaforge/core/optimizer.py", line 604, in _resolve_candidate_callable
    fn = cmod.build_optimized(ref_copy)
  File "data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/generated/kb_blind_l3_014/kb_blind_l3_014_g001_i0.py", line 84, in build_optimized
    optimized_model = OptimizedDenseBlock(ref_model)
  File "data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/generated/kb_blind_l3_014/kb_blind_l3_014_g001_i0.py", line 31, in __init__
    folded_w = conv.weight * scale.view(-1, 1, 1, 1)
RuntimeError: The size of tensor a (32) must match the size of tensor b (64) at non-singleton dimension 0
- kb_blind_l3_014_g002_i1 (LLM (gemini/gemini-3-flash-preview) gen 2): Subprocess failed (exit=1): r/lib/python3.10/runpy.py", line 86, in _run_code
    exec(code, run_globals)
  File "exaforge/core/optimizer.py", line 1535, in <module>
    raise SystemExit(_main())
  File "exaforge/core/optimizer.py", line 1522, in _main
    res = _eval_unseen_worker(
  File "exaforge/core/optimizer.py", line 846, in _eval_unseen_worker
    cand_fn = _resolve_candidate_callable(cmod, model, init_args)
  File "exaforge/core/optimizer.py", line 604, in _resolve_candidate_callable
    fn = cmod.build_optimized(ref_copy)
  File "data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/generated/kb_blind_l3_014/kb_blind_l3_014_g002_i1.py", line 111, in build_optimized
    return OptimizedDenseBlock(ref_model)
  File "data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/generated/kb_blind_l3_014/kb_blind_l3_014_g002_i1.py", line 54, in __init__
    f_w = conv.weight * scale.view(-1, 1, 1, 1)
RuntimeError: The size of tensor a (32) must match the size of tensor b (64) at non-singleton dimension 0

        ## Strict Requirements
        1. Because `Model` holds learned weights/buffers, expose `def build_optimized(ref_model: torch.nn.Module):` returning a callable `( *inputs ) -> output` (or `nn.Module`) initialized directly from `ref_model`'s exact parameters/buffers (e.g. `ref_model.gemm.weight`, `ref_model.bn.running_mean`). You MAY pre-fold mathematically equivalent eval-mode weights/scales/BatchNorms once inside `build_optimized(ref_model)` (zero runtime overhead!) and execute custom fused Triton (`@triton.jit`) or CUDA NVRTC (`compile_cuda_source`) kernels during forward!
2. Do NOT wrap `ref_model.forward` directly and do NOT use `torch.compile(...)` as a shortcut — write genuine fused Triton (`@triton.jit`) or native CUDA C++/PTX kernels (you may combine cuBLAS/cuDNN `F.linear`/`F.conv*` with custom fused Triton/CUDA epilogues, algebraic weight folding, or custom kernels where faster).
        3. Must pass ALL out-of-distribution dynamic shapes and stress distributions (`normal`, `uniform_shifted`, `extreme`) against an exact FP32 oracle (`allow_tf32=False`) with `atol=1e-2, rtol=1e-2` (normal) / `5e-2, 2e-2` (extreme/FP16). Always preserve exact output shape, dtype, and contiguity.
        4. General Silicon-Physics Guidance: for heavy dense Conv/GEMM stages, cuBLAS/cuDNN (via `F.linear`/`F.conv*`) is already near Tensor-Core peak—maximize speedups by (a) algebraically folding eval-mode affine/Scale/BatchNorm ops into weights, (b) fusing multi-op epilogues/normalizations/activations/pooling/reductions into single-pass `@triton.jit` or NVRTC CUDA kernels to eliminate intermediate DRAM round-trips, and (c) eliminating redundant transposes/allocations. In Triton 3.x, pass `input_precision="ieee"` (NOT `precision=`) to `tl.dot` on FP32 tensors so accuracy passes the exact FP32 oracle (`allow_tf32=False`), and keep shared memory under 96 KB (`num_stages <= 2` for large blocks). Make sure every tensor is contiguous before Triton/CUDA pointer indexing, avoid integer overflow on large tensors (`tl.int64` offsets if `numel >= 2**31`), and keep register pressure low.
        5. Return ONLY valid Python code inside a single ```python ... ``` code fence, with a brief docstring on line 1 stating your silicon-physics hypothesis.
