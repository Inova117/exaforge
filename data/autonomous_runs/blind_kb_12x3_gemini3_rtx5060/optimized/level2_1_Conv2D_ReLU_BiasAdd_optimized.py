"""EXAFORGE Emitted Drop-In Optimized Module for level2_1_Conv2D_ReLU_BiasAdd.py.

Backend: llm | Winner: kb_blind_l2_001_g001_i0 | 0.935x vs torch.compile | 1.170x vs Eager | 10.1% Roofline
"""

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
