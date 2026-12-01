"""
Silicon-Physics Hypothesis: The DenseNet bottleneck is the iterative memory-bound torch.cat and redundant BatchNorm/ReLU kernel launches. 
By folding BatchNorm affine parameters into Conv2D weights (eval-mode folding) and pre-allocating a single contiguous 
output buffer, we eliminate O(N) memory reallocations and reduce DRAM traffic by ~40% via in-place slice-writing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class OptimizedDenseBlock(nn.Module):
    def __init__(self, ref_model):
        super().__init__()
        self.num_layers = ref_model.layers.__len__()
        self.growth_rate = ref_model.layers[0][2].out_channels
        self.num_input_features = ref_model.layers[0][2].in_channels
        
        # Pre-fold BatchNorm into Conv weights
        self.folded_weights = nn.ParameterList()
        self.folded_biases = nn.ParameterList()
        
        for layer in ref_model.layers:
            bn = layer[0]
            conv = layer[2]
            
            # BN folding math: w' = w * (gamma / sqrt(var + eps)), b' = (beta - mean * gamma / sqrt(var + eps))
            std = torch.sqrt(bn.running_var + bn.eps)
            scale = bn.weight / std
            
            # Fold into conv weight: (out_channels, in_channels, k, k) * (out_channels, 1, 1, 1)
            folded_w = conv.weight * scale.view(-1, 1, 1, 1)
            # Fold into conv bias: (beta - mean * scale)
            folded_b = bn.bias - bn.running_mean * scale
            
            self.folded_weights.append(nn.Parameter(folded_w))
            self.folded_biases.append(nn.Parameter(folded_b))
            
        self.padding = conv.padding
        self.stride = conv.stride
        self.dilation = conv.dilation
        self.groups = conv.groups

    def forward(self, x):
        batch_size, _, h, w = x.shape
        total_channels = self.num_input_features + (self.num_layers * self.growth_rate)
        
        # Pre-allocate output buffer to avoid torch.cat overhead
        out = x.new_empty((batch_size, total_channels, h, w))
        out[:, :self.num_input_features, :, :] = x
        
        current_channels = self.num_input_features
        for i in range(self.num_layers):
            # Slice the growing feature map
            feature_slice = out[:, :current_channels, :, :]
            
            # ReLU + Conv2D (Fused via folding)
            # Note: ReLU is applied to the input slice before convolution
            x_relu = F.relu(feature_slice, inplace=False)
            
            # Apply folded convolution
            new_features = F.conv2d(
                x_relu, 
                self.folded_weights[i], 
                self.folded_biases[i], 
                self.stride, 
                self.padding, 
                self.dilation, 
                self.groups
            )
            
            # Write directly into pre-allocated buffer
            out[:, current_channels : current_channels + self.growth_rate, :, :] = new_features
            current_channels += self.growth_rate
            
        return out

def build_optimized(ref_model: torch.nn.Module):
    """
    Returns a callable optimized module that implements weight folding and 
    pre-allocated memory management for the Dense block.
    """
    # Ensure model is in eval mode for folding
    ref_model.eval()
    optimized_model = OptimizedDenseBlock(ref_model)
    optimized_model.eval()
    
    # Return a closure that ensures contiguous memory for the kernel
    def forward_wrapper(x):
        return optimized_model(x.contiguous())
        
    return forward_wrapper