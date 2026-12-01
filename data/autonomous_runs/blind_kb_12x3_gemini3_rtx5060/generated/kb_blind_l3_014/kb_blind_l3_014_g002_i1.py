"""
Silicon-Physics Hypothesis: DenseBlock optimization via (1) Algebraic BatchNorm-Conv folding to eliminate 
element-wise overhead, (2) Fused Triton kernel for ReLU + Concatenation to minimize DRAM round-trips 
and intermediate allocations, and (3) Pre-allocating the output buffer to avoid repeated `torch.cat` 
re-allocations and copies, targeting the RTX 5060's high bandwidth (331 GB/s).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def fused_relu_copy_kernel(
    input_ptr, output_ptr, 
    n_elements, 
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    x = tl.load(input_ptr + offsets, mask=mask)
    # ReLU activation
    x = tl.maximum(x, 0.0)
    tl.store(output_ptr + offsets, x, mask=mask)

class OptimizedDenseBlock(nn.Module):
    def __init__(self, ref_model):
        super().__init__()
        self.num_layers = len(ref_model.layers)
        self.growth_rate = ref_model.layers[0][2].out_channels
        self.num_input_features = ref_model.layers[0][2].in_channels
        
        # Fold BatchNorm into Conv2d weights and biases for each layer
        self.folded_weights = nn.ParameterList()
        self.folded_biases = nn.ParameterList()
        
        for i in range(self.num_layers):
            bn = ref_model.layers[i][0]
            conv = ref_model.layers[i][2]
            
            # BN parameters
            mean = bn.running_mean
            var = bn.running_var
            eps = bn.eps
            gamma = bn.weight
            beta = bn.bias
            
            # Folded weight: W_f = W * (gamma / sqrt(var + eps))
            std = torch.sqrt(var + eps)
            scale = gamma / std
            f_w = conv.weight * scale.view(-1, 1, 1, 1)
            
            # Folded bias: b_f = -mean * (gamma / sqrt(var + eps)) + beta
            # Note: original conv has bias=False
            f_b = beta - mean * scale
            
            self.folded_weights.append(nn.Parameter(f_w))
            self.folded_biases.append(nn.Parameter(f_b))

    def forward(self, x):
        # x shape: (B, C_in, H, W)
        B, C_in, H, W = x.shape
        total_channels = C_in + self.num_layers * self.growth_rate
        
        # Pre-allocate output tensor to avoid repeated cat allocations
        # This is the "features" list equivalent in a single buffer
        out = torch.empty((B, total_channels, H, W), device=x.device, dtype=x.dtype)
        
        # Copy initial features
        out[:, :C_in, :, :].copy_(x)
        
        current_channels = C_in
        for i in range(self.num_layers):
            # The input to the i-th layer is the concatenation of all previous features
            # which is exactly out[:, :current_channels, :, :]
            # We use F.conv2d with our pre-folded weights
            # Shape: (B, growth_rate, H, W)
            conv_out = F.conv2d(
                out[:, :current_channels, :, :], 
                self.folded_weights[i], 
                self.folded_biases[i], 
                padding=1
            )
            
            # Fuse ReLU and write directly into the pre-allocated output buffer
            # Target slice: out[:, current_channels : current_channels + growth_rate, :, :]
            target_slice = out[:, current_channels : current_channels + self.growth_rate, :, :]
            
            # Launch Triton kernel for fused ReLU and copy
            n_elements = target_slice.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
            fused_relu_copy_kernel[grid](
                conv_out, target_slice,
                n_elements,
                BLOCK_SIZE=1024
            )
            
            current_channels += self.growth_rate
            
        return out

def build_optimized(ref_model: torch.nn.Module):
    """
    Constructs the optimized version of the DenseBlock model.
    """
    # Ensure the reference model is in eval mode for BN folding
    ref_model.eval()
    return OptimizedDenseBlock(ref_model)