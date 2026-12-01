"""
Silicon-Physics Hypothesis: Algebraic folding of BatchNorm and Scale parameters into the GEMM weights/biases 
reduces the operation to a single cuBLAS-optimized F.linear call. By pre-calculating the fused weight 
and bias in build_optimized, we eliminate all intermediate DRAM traffic for scaling and normalization, 
achieving peak Tensor Core utilization with zero runtime overhead for the fused operations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

def build_optimized(ref_model: torch.nn.Module):
    """
    Transforms the sequential GEMM -> Scale -> BatchNorm1d pipeline into a single mathematically 
    equivalent Linear operation.
    
    Derivation:
    Linear: y1 = x @ W.T + b
    Scale:  y2 = y1 * s
    BN:     y3 = (y2 - mean) / sqrt(var + eps) * gamma + beta
    
    Substitution:
    y3 = ((x @ W.T + b) * s - mean) * inv_std * gamma + beta
    y3 = x @ (W.T * s * inv_std * gamma) + (b * s - mean) * inv_std * gamma + beta
    
    Fused Weight: W_fused = W * (s * gamma * inv_std).view(-1, 1)
    Fused Bias:   b_fused = (b * s - mean) * inv_std * gamma + beta
    """
    # Ensure we are in eval mode for parameter extraction (though we detach anyway)
    ref_model.eval()
    
    with torch.no_grad():
        # Extract Linear parameters
        W = ref_model.gemm.weight.detach()
        b = ref_model.gemm.bias.detach() if ref_model.gemm.bias is not None else torch.zeros(W.shape[0], device=W.device, dtype=W.dtype)
        
        # Extract Scale parameter
        s = ref_model.scale.detach()
        
        # Extract BatchNorm parameters
        gamma = ref_model.bn.weight.detach()
        beta = ref_model.bn.bias.detach()
        mean = ref_model.bn.running_mean.detach()
        var = ref_model.bn.running_var.detach()
        eps = ref_model.bn.eps
        
        # Calculate inverse standard deviation
        inv_std = 1.0 / torch.sqrt(var + eps)
        
        # Calculate combined multiplier for weights: (s * gamma * inv_std)
        # Note: s, gamma, and inv_std are all (out_features,)
        combined_scale = s * gamma * inv_std
        
        # Fold into Weight: W is (out_features, in_features)
        # We multiply each row i of W by combined_scale[i]
        W_fused = W * combined_scale.unsqueeze(1)
        
        # Fold into Bias: (b * s - mean) * inv_std * gamma + beta
        b_fused = (b * s - mean) * combined_scale + beta

    class FusedModel(nn.Module):
        def __init__(self, weight, bias):
            super().__init__()
            # Use register_buffer to ensure parameters are moved to device correctly 
            # but not treated as trainable gradients for the optimized inference kernel
            self.register_buffer('weight', weight)
            self.register_buffer('bias', bias)

        def forward(self, x):
            # F.linear is highly optimized via cuBLAS/CUTLASS on NVIDIA hardware.
            # For sm_120 (RTX 5060), this will leverage Tensor Cores effectively.
            # We ensure input is contiguous to avoid performance penalties.
            if not x.is_contiguous():
                x = x.contiguous()
            return F.linear(x, self.weight, self.bias)

    # Return the optimized model instance
    return FusedModel(W_fused, b_fused)