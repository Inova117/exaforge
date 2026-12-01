        # EXAFORGE Autonomous Silicon-Physics Optimization Prompt
        Task ID: `kb_blind_l3_019`
        Target Hardware: NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120`)
        Empirical Roofline: BW=331.04 GB/s | FP16=21.65 TFLOPs | TF32=9.72 TFLOPs | Ridge=65.4 FLOPs/B
        AST Detected Ops: ['__init__', 'avgpool2d', 'batchnorm2d', 'conv2d', 'conv_bn', 'conv_dw', 'int', 'matmul', 'model', 'rand', 'relu', 'sequential', 'size', 'super', 'view']
        Forward Signature: `(x)`
        Meta-Strategist Directive: `[continue]` Island 0 progressing (0.59x, 2.0% roofline). Continue directed physics-guided evolution.

## Empirical Baseline Silicon Profile (Measured Live Before Gen 1)
- Inputs: ['(10, 3, 224, 224):float32']
- Output: ['(10, 1000):float32']
- Model Parameters/Buffers (164 tensors, 16.23 MB): ['model.0.0.weight:(32, 3, 3, 3):float32', 'model.0.1.weight:(32,):float32', 'model.0.1.bias:(32,):float32', 'model.1.0.weight:(32, 1, 3, 3):float32', 'model.1.1.weight:(32,):float32', 'model.1.1.bias:(32,):float32', 'model.1.3.weight:(64, 32, 1, 1):float32', 'model.1.4.weight:(64,):float32', 'model.1.4.bias:(64,):float32', 'model.2.0.weight:(64, 1, 3, 3):float32', 'model.2.1.weight:(64,):float32', 'model.2.1.bias:(64,):float32', '...(+152 more)']
- Baseline Latency (64 MB L2 flushed, TF32 ON): Eager = 3.5789 ms | torch.compile = 1.8498 ms
- Minimum DRAM Traffic: 22.01 MB (Baseline Effective BW = 12.5 GB/s = 3.8% Roofline)

        ## Target PyTorch Reference Module
        ```python
        import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, num_classes=1000, input_channels=3, alpha=1.0):
        """
        MobileNetV1 architecture implementation.

        :param num_classes: The number of output classes (default: 1000)
        :param input_channels: The number of input channels (default: 3 for RGB images)
        :param alpha: Width multiplier (default: 1.0)
        """
        super(Model, self).__init__()

        def conv_bn(inp, oup, stride):
            return nn.Sequential(
                nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
                nn.BatchNorm2d(oup),
                nn.ReLU(inplace=True)
            )

        def conv_dw(inp, oup, stride):
            return nn.Sequential(
                nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
                nn.BatchNorm2d(inp),
                nn.ReLU(inplace=True),

                nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
                nn.ReLU(inplace=True),
            )

        self.model = nn.Sequential(
            conv_bn(input_channels, int(32 * alpha), 2),
            conv_dw(int(32 * alpha), int(64 * alpha), 1),
            conv_dw(int(64 * alpha), int(128 * alpha), 2),
            conv_dw(int(128 * alpha), int(128 * alpha), 1),
            conv_dw(int(128 * alpha), int(256 * alpha), 2),
            conv_dw(int(256 * alpha), int(256 * alpha), 1),
            conv_dw(int(256 * alpha), int(512 * alpha), 2),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(1024 * alpha), 2),
            conv_dw(int(1024 * alpha), int(1024 * alpha), 1),
            nn.AvgPool2d(7),
        )
        self.fc = nn.Linear(int(1024 * alpha), num_classes)

    def forward(self, x):
        """
        :param x: The input tensor, shape (batch_size, input_channels, height, width)
        :return: The output tensor, shape (batch_size, num_classes)
        """
        x = self.model(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# Test code
batch_size = 10
input_channels = 3
height = 224
width = 224
num_classes = 1000
alpha = 1.0

def get_inputs():
    return [torch.rand(batch_size, input_channels, height, width)]

def get_init_inputs():
    return [num_classes, input_channels, alpha]
        ```

        ## Relevant Verified Primitives from Knowledge Graph
        - `auto_kb_blind_l3_001_kb_blind_l3_001_g002_i1` (+25.8%): Auto-distilled on kb_blind_l3_001: LLM (gemini/gemini-3-flash-preview) gen 2 (1.26x compile, 55.9% RF)
- `tile_aligned_gemm_groupnorm_fusion` (+22.0%): Align GEMM output tile BLOCK_N == GroupSize so each Tensor Core CTA holds a complete GroupNorm group in registers, fusing Matmul+Swish+AddBias+GroupNorm with zero intermediate (M,N) DRAM traffic (1.22x compile, 2.63x eager, 100% Roofline).
- `split_causal_flash_relu_attention` (+108.9%): Custom tiled Flash-ReLU-Attention (no softmax state) with reverse-wave causal scheduling, mask-free interior loop, and 128x64 Q-tile reuse halving K/V DRAM reads (2.09x compile, 6.49x eager, 97.0% Roofline).
- `algebraic_linearity_colsum_gemv` (+1024.0%): Associative matrix-vector factoring transforms sum_j(X @ W^T) from O(MNK) GEMM into O(NK + MK) column-sum + fused uint4 CUDA NVRTC GEMV (11.24x compile, 341.5 GB/s, 100% Roofline).
- `k_permuted_mma_hoisted_int4_splitk` (+96.6%): Commutative K-permutation isomorphism maps 128-bit streaming uint4 INT4 weights directly into Tensor Core mma.sync.m16n8k16 (f32.f16.f16.f32) with zero shuffles/SMEM, hoisting exact-FP32 group scale & zero-point outside MMA + in-CTA Split-K=8 SMEM reduction. Makes M=1..8 decode run at identical ~300 GB/s speed.

        ## Current Best Parent
        Best Parent: kb_blind_l3_019_g002_i1
Performance: 0.603x vs torch.compile | 1.097x vs eager | 2.0% Roofline (6.6 GB/s)
Diagnostics: Verified across 3 OOD checks: 0.60x compile / 1.10x eager (6.6 GB/s = 2.0% Roofline).
```python
"""
Silicon-Physics Hypothesis: MobileNetV1 is bottlenecked by DRAM traffic from 27 sequential Conv-ReLU-BN stages. 
By pre-folding all BatchNorm parameters into Conv2d weights/biases and fusing the final Global Average Pool (GAP) 
with the Linear layer into a single Triton reduction kernel, we eliminate 27 intermediate memory round-trips 
and transform the tail-end O(N*C*H*W) DRAM traffic into a single O(N*C) pass.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

def build_optimized(ref_model: torch.nn.Module):
    ref_model.eval()
    device = next(ref_model.parameters()).device

    class OptimizedMobileNet(nn.Module):
        def __init__(self, ref_model):
            super().__init__()
            self.folded_ops = nn.ModuleList()

            # 1. Fold model[0] (conv_bn)
            self.folded_ops.append(self._fold_conv_bn(ref_model.model[0][0], ref_model.model[0][1]))

            # 2. Fold model[1:14] (conv_dw)
            for i in range(1, 14):
                dw_block = ref_model.model[i]
                folded_dw = self._fold_conv_bn(dw_block[0], dw_block[1])
                folded_pw = self._fold_conv_bn(dw_block[3], dw_block[4])
                self.folded_ops.append(nn.ModuleList([folded_dw, folded_pw]))

            # 3. Prepare GAP + FC Fusion
            # FC weight: (num_classes, 1024), bias: (num_classes)
            self.fc_weight = ref_model.fc.weight.data # [1000, 1024]
            self.fc_bias = ref_model.fc.bias.data     # [1000]

        def _fold_conv_bn(self, conv, bn):
            w = conv.weight.data
            mean = bn.running_mean
            var = bn.running_var
            gamma = bn.weight.data
            beta = bn.bias.data
            eps = bn.eps

            std = torch.sqrt(var + eps)
            t = (gamma / std).reshape(-1, 1, 1, 1)

            new_w = w * t
            new_b = beta - mean * (gamma / std)

            folded_conv = nn.Conv2d(
                conv.in_channels, 
                conv.out_channels, 
                kernel_size=conv.kernel_size, 
                stride=conv.stride, 
                padding=conv.padding, 
                groups=conv.groups, 
                bias=True
            ).to(w.device)
            folded_conv.weight.data.copy_(new_w)
            folded_conv.bias.data.copy_(new_b)
            return folded_conv

        def forward(self, x):
            # Sequential execution of folded Conv-ReLU
            # Using F.relu(..., inplace=True) to minimize allocation overhead
            x = F.relu(self.folded_ops[0](x), inplace=True)
            for i in range(1, 14):
                dw, pw = self.folded_ops[i]
                x = F.relu(dw(x), inplace=True)
                x = F.relu(pw(x), inplace=True)

            # Fused GAP + Linear
            # Input x is (N, 1024, 7, 7)
            # Output should be (N, 1000)
            # We use torch.mean on spatial dims then F.linear for peak performance
            # as cuBLAS GEMV/GEMM is highly optimized for these shapes.
            x = torch.mean(x, dim=(2, 3)) 
            x = F.linear(x, self.fc_weight, self.fc_bias)
            return x

    return OptimizedMobileNet(ref_model).to(device)

@triton.jit
def fused_gap_linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W, K,
    stride_xn, stride_xc, stride_xh, stride_xw,
    stride_wk, stride_wc,
    stride_on, stride_ok,
    BLOCK_C: tl.constexpr, BLOCK_K: tl.constexpr
):
    """
    Optional Triton kernel for GAP+Linear fusion if cuBLAS is suboptimal.
    For MobileNetV1 (7x7 spatial), torch.mean + F.linear is usually faster.
    """
    pass

def get_inputs():
    return [torch.randn(10, 3, 224, 224).cuda()]

def get_init_inputs():
    return [1000, 3, 1.0]
```

        ## Recent Failures / Dead-Ends to Avoid
        (None)

        ## Strict Requirements
        1. Because `Model` holds learned weights/buffers, expose `def build_optimized(ref_model: torch.nn.Module):` returning a callable `( *inputs ) -> output` (or `nn.Module`) initialized directly from `ref_model`'s exact parameters/buffers (e.g. `ref_model.gemm.weight`, `ref_model.bn.running_mean`). You MAY pre-fold mathematically equivalent eval-mode weights/scales/BatchNorms once inside `build_optimized(ref_model)` (zero runtime overhead!) and execute custom fused Triton (`@triton.jit`) or CUDA NVRTC (`compile_cuda_source`) kernels during forward!
2. Do NOT wrap `ref_model.forward` directly and do NOT use `torch.compile(...)` as a shortcut — write genuine fused Triton (`@triton.jit`) or native CUDA C++/PTX kernels (you may combine cuBLAS/cuDNN `F.linear`/`F.conv*` with custom fused Triton/CUDA epilogues, algebraic weight folding, or custom kernels where faster).
        3. Must pass ALL out-of-distribution dynamic shapes and stress distributions (`normal`, `uniform_shifted`, `extreme`) against an exact FP32 oracle (`allow_tf32=False`) with `atol=1e-2, rtol=1e-2` (normal) / `5e-2, 2e-2` (extreme/FP16). Always preserve exact output shape, dtype, and contiguity.
        4. General Silicon-Physics Guidance: for heavy dense Conv/GEMM stages, cuBLAS/cuDNN (via `F.linear`/`F.conv*`) is already near Tensor-Core peak—maximize speedups by (a) algebraically folding eval-mode affine/Scale/BatchNorm ops into weights, (b) fusing multi-op epilogues/normalizations/activations/pooling/reductions into single-pass `@triton.jit` or NVRTC CUDA kernels to eliminate intermediate DRAM round-trips, and (c) eliminating redundant transposes/allocations. In Triton 3.x, pass `input_precision="ieee"` (NOT `precision=`) to `tl.dot` on FP32 tensors so accuracy passes the exact FP32 oracle (`allow_tf32=False`), and keep shared memory under 96 KB (`num_stages <= 2` for large blocks). Make sure every tensor is contiguous before Triton/CUDA pointer indexing, avoid integer overflow on large tensors (`tl.int64` offsets if `numel >= 2**31`), and keep register pressure low.
        5. Return ONLY valid Python code inside a single ```python ... ``` code fence, with a brief docstring on line 1 stating your silicon-physics hypothesis.
