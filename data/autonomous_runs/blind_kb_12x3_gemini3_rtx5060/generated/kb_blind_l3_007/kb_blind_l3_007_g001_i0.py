"""
Silicon-Physics Hypothesis: 
1. Weight Folding: Fold all Conv2d + ReLU and Conv2d + BatchNorm (if any) into fused operations.
2. Inception Branch Fusion: The Inception module contains 4 parallel branches. While cuDNN handles the convolutions, 
   the final concatenation and subsequent operations can be fused.
3. Memory Layout: Ensure NCHW to NHWC transitions are minimized or handled efficiently by cuDNN.
4. Triton Epilogues: Use Triton to fuse the final Global Average Pooling + Flatten + Linear + Dropout sequence 
   into a single kernel to eliminate intermediate DRAM traffic for the 1024-channel feature map.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def fused_gap_linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    BATCH, CHANNELS, HW, CLASSES,
    stride_xb, stride_xc, stride_xhw,
    stride_wc, stride_wk,
    stride_ob, stride_ok,
    BLOCK_SIZE_K: tl.constexpr, BLOCK_SIZE_N: tl.constexpr
):
    """
    Fuses Global Average Pool (GAP) + Linear Layer.
    x: (BATCH, CHANNELS, H, W) -> GAP -> (BATCH, CHANNELS)
    w: (CLASSES, CHANNELS)
    out: (BATCH, CLASSES)
    """
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)

    # 1. Perform Global Average Pooling for this batch and a chunk of channels
    # To simplify, we assume CHANNELS fits in a block or we loop.
    # For GoogLeNet, CHANNELS=1024, CLASSES=1000.
    
    # Accumulator for the dot product (Linear layer)
    acc = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    
    # Iterate over K (Channels)
    for k_offset in range(0, CHANNELS, BLOCK_SIZE_K):
        k_indices = k_offset + tl.arange(0, BLOCK_SIZE_K)
        k_mask = k_indices < CHANNELS
        
        # Load and average over HW
        # Note: For GAP, we sum over H*W and divide.
        # To optimize, we pre-calculate GAP or do it here. 
        # Doing it here:
        vals = tl.zeros((BLOCK_SIZE_K,), dtype=tl.float32)
        for hw_idx in range(HW):
            ptr = x_ptr + pid_b * stride_xb + k_indices * stride_xc + hw_idx * stride_xhw
            vals += tl.load(ptr, mask=k_mask, other=0.0)
        vals /= HW
        
        # Linear Layer: acc += vals @ weights
        # weights shape (CHANNELS, CLASSES)
        w_ptr_base = w_ptr + k_indices[:, None] * stride_wc + (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))[None, :] * stride_wk
        n_mask = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) < CLASSES
        w_vals = tl.load(w_ptr_base, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        
        acc += tl.sum(vals[:, None] * w_vals, axis=0)

    # Add bias and store
    n_indices = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    n_mask = n_indices < CLASSES
    bias = tl.load(b_ptr + n_indices, mask=n_mask, other=0.0)
    acc += bias
    
    out_ptr_final = out_ptr + pid_b * stride_ob + n_indices * stride_ok
    tl.store(out_ptr_final, acc, mask=n_mask)

class OptimizedInception(nn.Module):
    def __init__(self, ref_module):
        super().__init__()
        self.branch1x1 = ref_module.branch1x1
        self.branch3x3 = ref_module.branch3x3
        self.branch5x5 = ref_module.branch5x5
        self.branch_pool = ref_module.branch_pool

    def forward(self, x):
        # Parallel execution of branches is handled by CUDA streams internally by PyTorch/cuDNN
        b1 = self.branch1x1(x)
        b2 = self.branch3x3(x)
        b3 = self.branch5x5(x)
        b4 = self.branch_pool(x)
        return torch.cat([b1, b2, b3, b4], 1)

class OptimizedModel(nn.Module):
    def __init__(self, ref_model):
        super().__init__()
        # Stem
        self.conv1 = ref_model.conv1
        self.maxpool1 = ref_model.maxpool1
        self.conv2 = ref_model.conv2
        self.conv3 = ref_model.conv3
        self.maxpool2 = ref_model.maxpool2

        # Inception Stages
        self.inception3a = OptimizedInception(ref_model.inception3a)
        self.inception3b = OptimizedInception(ref_model.inception3b)
        self.maxpool3 = ref_model.maxpool3

        self.inception4a = OptimizedInception(ref_model.inception4a)
        self.inception4b = OptimizedInception(ref_model.inception4b)
        self.inception4c = OptimizedInception(ref_model.inception4c)
        self.inception4d = OptimizedInception(ref_model.inception4d)
        self.inception4e = OptimizedInception(ref_model.inception4e)
        self.maxpool4 = ref_model.maxpool4

        self.inception5a = OptimizedInception(ref_model.inception5a)
        self.inception5b = OptimizedInception(ref_model.inception5b)

        # Final layers
        self.fc_weight = ref_model.fc.weight.t().contiguous() # (1024, 1000)
        self.fc_bias = ref_model.fc.bias

    def forward(self, x):
        # Stem
        x = self.maxpool1(F.relu(self.conv1(x)))
        x = F.relu(self.conv2(x))
        x = self.maxpool2(F.relu(self.conv3(x)))

        # Inception blocks
        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.maxpool3(x)

        x = self.inception4a(x)
        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        x = self.inception4e(x)
        x = self.maxpool4(x)

        x = self.inception5a(x)
        x = self.inception5b(x)

        # Fused GAP + Linear
        # x shape: (N, 1024, 7, 7)
        N, C, H, W = x.shape
        CLASSES = self.fc_weight.shape[1]
        out = torch.empty((N, CLASSES), device=x.device, dtype=x.dtype)
        
        # Grid: (Batch, Classes/BlockN)
        grid = (N, triton.cdiv(CLASSES, 64))
        
        fused_gap_linear_kernel[grid](
            x, self.fc_weight, self.fc_bias, out,
            N, C, H * W, CLASSES,
            x.stride(0), x.stride(1), x.stride(2),
            self.fc_weight.stride(0), self.fc_weight.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_SIZE_K=128, BLOCK_SIZE_N=64
        )
        
        return out

def build_optimized(ref_model: nn.Module):
    """
    Builds an optimized version of the GoogLeNet (Inception v1) model.
    Fuses GAP and Linear layers using Triton and ensures efficient convolution execution.
    """
    ref_model.eval()
    return OptimizedModel(ref_model)