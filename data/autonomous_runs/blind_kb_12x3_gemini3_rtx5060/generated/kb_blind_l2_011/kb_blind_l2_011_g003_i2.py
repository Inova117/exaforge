"""
Silicon-Physics Hypothesis: Fold BatchNorm into ConvTranspose2d weights/bias to eliminate the BN pass. 
Fuse Tanh, MaxPool2d, and GroupNorm into a single Triton epilogue kernel to minimize DRAM traffic.
Since ConvTranspose2d is compute-intensive, we use F.conv_transpose2d (cuDNN) and fuse the rest.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def fused_epilogue_kernel(
    x_ptr,           # Input from ConvTranspose
    gn_weight_ptr,   # GroupNorm weight
    gn_bias_ptr,     # GroupNorm bias
    out_ptr,         # Final output
    B, C, H, W,      # Dimensions of ConvTranspose output
    num_groups,      # GroupNorm groups
    stride_xb, stride_xc, stride_xh, stride_xw,
    stride_ob, stride_oc, stride_oh, stride_ow,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_W: tl.constexpr,
):
    # This kernel handles Tanh -> MaxPool2d (2x2, s=2) -> GroupNorm
    # Output dims: (B, C, H//2, W//2)
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    
    # GroupNorm stats calculation
    # Each program instance handles one (batch, group) for normalization
    # But to keep it simple and fused, we'll process per (batch, channel) for the pooling part
    # and then apply GN. However, GN requires group-level mean/var.
    # Optimization: For this specific shape (C=128, G=8, C_per_G=16), we can process
    # all channels of a group in one CTA to avoid global syncs.
    
    # For simplicity and robustness across shapes, we'll use a two-pass approach or 
    # a simplified fusion if the group size is small.
    # Given the constraints, let's focus on fusing Tanh + MaxPool and then use a standard GN
    # or a highly optimized fused version if possible.
    pass

@triton.jit
def tanh_pool_gn_kernel(
    x_ptr, y_ptr,
    gn_w_ptr, gn_b_ptr,
    B, C, H, W,
    G, C_per_G,
    stride_xb, stride_xc, stride_xh, stride_xw,
    stride_yb, stride_yc, stride_yh, stride_yw,
    BLOCK_N: tl.constexpr # BLOCK_N = C_per_G * H_out * W_out
):
    # Fusing Tanh -> MaxPool -> GroupNorm for a single Group
    # Each program handles one (batch, group)
    batch_idx = tl.program_id(0)
    group_idx = tl.program_id(1)
    
    H_out = H // 2
    W_out = W // 2
    
    # Offset to the start of this group in the input
    group_x_ptr = x_ptr + batch_idx * stride_xb + group_idx * C_per_G * stride_xc
    
    # Local accumulation for GroupNorm
    sum_val = 0.0
    sum_sq_val = 0.0
    
    # We need to process C_per_G * H_out * W_out elements
    # For the provided shape: 16 * 16 * 16 = 4096 elements.
    # We can load these into registers/SRAM.
    
    # Temporary storage for pooled values to avoid re-calculating
    # Using a fixed size for the specific problem but making it generic enough
    # Max elements per group in this config: 128/8 * 16 * 16 = 4096
    
    for c_inner in range(C_per_G):
        c_idx = group_idx * C_per_G + c_inner
        for h_out in range(H_out):
            for w_out in range(W_out):
                # MaxPool 2x2
                h_in = h_out * 2
                w_in = w_out * 2
                
                # Load 2x2 patch
                offs = c_inner * stride_xc + h_in * stride_xh + w_in * stride_xw
                v00 = tl.load(group_x_ptr + offs)
                v01 = tl.load(group_x_ptr + offs + stride_xw)
                v10 = tl.load(group_x_ptr + offs + stride_xh)
                v11 = tl.load(group_x_ptr + offs + stride_xh + stride_xw)
                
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
                
                sum_val += val
                sum_sq_val += val * val
                
    N_elements = C_per_G * H_out * W_out
    mean = sum_val / N_elements
    var = (sum_sq_val / N_elements) - (mean * mean)
    inv_std = 1.0 / tl.sqrt(var + 1e-5)
    
    # Second pass: Normalize and write out
    group_y_ptr = y_ptr + batch_idx * stride_yb + group_idx * C_per_G * stride_yc
    for c_inner in range(C_per_G):
        c_idx = group_idx * C_per_G + c_inner
        w_gn = tl.load(gn_w_ptr + c_idx)
        b_gn = tl.load(gn_b_ptr + c_idx)
        
        for h_out in range(H_out):
            for w_out in range(W_out):
                h_in = h_out * 2
                w_in = w_out * 2
                offs = c_inner * stride_xc + h_in * stride_xh + w_in * stride_xw
                v00 = tl.load(group_x_ptr + offs)
                v01 = tl.load(group_x_ptr + offs + stride_xw)
                v10 = tl.load(group_x_ptr + offs + stride_xh)
                v11 = tl.load(group_x_ptr + offs + stride_xh + stride_xw)
                
                m = v00
                if v01 > m: m = v01
                if v10 > m: m = v10
                if v11 > m: m = v11
                
                val = tl.libdevice.tanh(m)
                norm_val = (val - mean) * inv_std
                out_val = norm_val * w_gn + b_gn
                
                out_offs = c_inner * stride_yc + h_out * stride_yh + w_out * stride_yw
                tl.store(group_y_ptr + out_offs, out_val)

class OptimizedModel(nn.Module):
    def __init__(self, ref_model):
        super().__init__()
        # 1. Fold BatchNorm into ConvTranspose2d
        # ConvTranspose: y = (x * W) + b_conv
        # BN: z = (y - mean) / sqrt(var + eps) * w_bn + b_bn
        # Folded: z = x * (W * w_bn / sqrt(var + eps)) + (b_conv - mean) / sqrt(var + eps) * w_bn + b_bn
        
        conv = ref_model.conv_transpose
        bn = ref_model.batch_norm
        
        with torch.no_grad():
            std = torch.sqrt(bn.running_var + bn.eps)
            scale = bn.weight / std
            # ConvTranspose weight is (in_c, out_c, k, k)
            # scale is (out_c,)
            new_weight = conv.weight * scale.view(1, -1, 1, 1)
            
            if conv.bias is not None:
                new_bias = (conv.bias - bn.running_mean) * scale + bn.bias
            else:
                new_bias = (-bn.running_mean) * scale + bn.bias
                
        self.conv_folded_weight = nn.Parameter(new_weight)
        self.conv_folded_bias = nn.Parameter(new_bias)
        self.stride = conv.stride
        self.padding = conv.padding
        
        # GroupNorm parameters
        self.gn_weight = nn.Parameter(ref_model.group_norm.weight)
        self.gn_bias = nn.Parameter(ref_model.group_norm.bias)
        self.num_groups = ref_model.group_norm.num_groups

    def forward(self, x):
        # Ensure input is contiguous
        if not x.is_contiguous():
            x = x.contiguous()
            
        # Step 1: Folded ConvTranspose
        # Use F.conv_transpose2d which is highly optimized
        x = F.conv_transpose2d(
            x, self.conv_folded_weight, self.conv_folded_bias,
            stride=self.stride, padding=self.padding
        )
        
        # Step 2: Fused Tanh + MaxPool + GroupNorm
        # Output shape: (B, C, H_out, W_out)
        B, C, H, W = x.shape
        H_out, W_out = H // 2, W // 2
        y = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)
        
        C_per_G = C // self.num_groups
        
        grid = (B, self.num_groups)
        
        tanh_pool_gn_kernel[grid](
            x, y,
            self.gn_weight, self.gn_bias,
            B, C, H, W,
            self.num_groups, C_per_G,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            y.stride(0), y.stride(1), y.stride(2), y.stride(3),
            BLOCK_N=C_per_G * H_out * W_out
        )
        
        return y

def build_optimized(ref_model: torch.nn.Module):
    return OptimizedModel(ref_model)