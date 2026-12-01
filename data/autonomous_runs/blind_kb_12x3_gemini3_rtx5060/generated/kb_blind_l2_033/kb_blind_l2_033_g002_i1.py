"""
Silicon-Physics Hypothesis: Algebraic folding of BatchNorm and scaling parameters into the GEMM weights/biases 
reduces the computational graph to a single cuBLAS-optimized GEMM. By pre-calculating the fused weights 
during the build phase, we eliminate all intermediate DRAM traffic and kernel launch overhead for 
element-wise scaling and normalization, achieving near-peak Tensor Core utilization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

def build_optimized(ref_model: torch.nn.Module):
    """
    Fuses GEMM, element-wise scaling, and BatchNorm1d into a single linear transformation.
    
    Mathematical derivation:
    Ref: y = BN( (x @ W.T + b_gemm) * scale )
    BN(z) = (z - mean) / sqrt(var + eps) * bn_weight + bn_bias
    
    Substituting z = (x @ W.T + b_gemm) * scale:
    y = (((x @ W.T + b_gemm) * scale - mean) / sqrt(var + eps)) * bn_weight + bn_bias
    y = (x @ W.T * scale * bn_weight / sqrt(var + eps)) + 
        ((b_gemm * scale - mean) * bn_weight / sqrt(var + eps) + bn_bias)
        
    Let gamma_fused = (scale * bn_weight) / sqrt(var + eps)
    Let beta_fused = ((b_gemm * scale - mean) * bn_weight / sqrt(var + eps)) + bn_bias
    
    Fused Weight: W_fused = W * gamma_fused.view(-1, 1)
    Fused Bias:   b_fused = beta_fused
    """
    # Ensure we are in eval mode for folding
    ref_model.eval()
    
    with torch.no_grad():
        # Extract parameters
        W = ref_model.gemm.weight.detach()
        b_gemm = ref_model.gemm.bias.detach() if ref_model.gemm.bias is not None else torch.zeros(W.shape[0], device=W.device)
        scale = ref_model.scale.detach()
        bn_weight = ref_model.bn.weight.detach()
        bn_bias = ref_model.bn.bias.detach()
        mean = ref_model.bn.running_mean.detach()
        var = ref_model.bn.running_var.detach()
        eps = ref_model.bn.eps

        # Pre-calculate constants
        inv_std = 1.0 / torch.sqrt(var + eps)
        
        # gamma_fused: (out_features,)
        gamma_fused = scale * bn_weight * inv_std
        
        # beta_fused: (out_features,)
        beta_fused = (b_gemm * scale - mean) * inv_std * bn_weight + bn_bias

        # W_fused: (out_features, in_features)
        # We use broadcasting to multiply each row of W by the corresponding gamma_fused element
        W_fused = W * gamma_fused.unsqueeze(1)
        
        # Ensure the fused parameters are contiguous for cuBLAS
        W_fused = W_fused.contiguous()
        beta_fused = beta_fused.contiguous()

    class FusedLinear(nn.Module):
        def __init__(self, weight, bias):
            super().__init__()
            # Store as buffers to avoid them being treated as trainable parameters 
            # if the optimized model is used in a training loop (though this is for inference optimization)
            self.register_buffer('weight', weight)
            self.register_buffer('bias', bias)

        def forward(self, x):
            # F.linear is a highly optimized wrapper for cuBLAS/cublasLt GEMM
            # On sm_120 (RTX 5060), this will leverage Tensor Cores efficiently.
            # We use F.linear(x, weight, bias) which computes x @ weight.T + bias
            return F.linear(x, self.weight, self.bias)

    return FusedLinear(W_fused, beta_fused)