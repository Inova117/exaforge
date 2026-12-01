import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

"""
Silicon-Physics Hypothesis:
1. Fold BatchNorm2d into ConvTranspose2d weights/bias to eliminate one kernel pass.
2. Tanh is monotonic, so MaxPool2d(Tanh(x)) == Tanh(MaxPool2d(x)).
3. Fuse MaxPool2d, Tanh, and GroupNorm into a single Triton kernel. 
   This eliminates three intermediate DRAM round-trips (34x34 -> 17x17) and 
   leverages the small reduction size (16 * 17 * 17 = 4624) to perform 
   GroupNorm in a single-pass persistent block per (Batch, Group).
"""

@triton.jit
def fused_pool_tanh_gn_kernel(
    X_ptr,        # (N, C, H_in, W_in)
    GN_W_ptr,     # (C,)
    GN_B_ptr,     # (C,)
    Out_ptr,      # (N, C, H_out, W_out)
    N, C, H_in, W_in, H_out, W_out,
    G, C_per_G,
    stride_xn, stride_xc, stride_xh, stride_xw,
    stride_on, stride_oc, stride_oh, stride_ow,
    BLOCK_SIZE: tl.constexpr,
    EPS: tl.constexpr = 1e-5
):
    # Each program handles one (batch, group)
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    
    # Offsets for the group
    group_c_start = pid_g * C_per_G
    
    # Total elements in one (batch, group) for GN reduction: C_per_G * H_out * W_out
    # For 128 channels, 8 groups, 17x17 spatial: 16 * 17 * 17 = 4624
    num_elements = C_per_G * H_out * W_out
    
    # Pointers to GN weights/biases for this group
    gn_w_offsets = group_c_start + tl.arange(0, BLOCK_SIZE) % C_per_G
    
    # 1. Load, MaxPool, and Tanh into registers/SRAM
    # We need to compute mean and var over 'num_elements'
    sum_val = 0.0
    sum_sq_val = 0.0
    
    # Temporary storage for the pooled and tanhed values to avoid re-computation
    # Since BLOCK_SIZE >= num_elements (4624), we can keep them in registers
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    
    # Map linear offset to (c_in_group, h_out, w_out)
    c_idx = (offsets // (H_out * W_out))
    hw_idx = (offsets % (H_out * W_out))
    h_out_idx = hw_idx // W_out
    w_out_idx = hw_idx % W_out
    
    # MaxPool 2x2, stride 2
    # Input coords: h_in = h_out * 2, w_in = w_out * 2
    h_in_base = h_out_idx * 2
    w_in_base = w_out_idx * 2
    
    c_glob = group_c_start + c_idx
    
    # Base pointer for this batch and channel
    x_base_ptr = X_ptr + pid_n * stride_xn + c_glob * stride_xc
    
    # Load 2x2 window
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
    
    # 2. GroupNorm Reduction
    # Mean
    masked_val = tl.where(mask, val, 0.0)
    sum_val = tl.sum(masked_val, axis=0)
    mean = sum_val / num_elements
    
    # Variance
    diff = tl.where(mask, val - mean, 0.0)
    sum_sq_val = tl.sum(diff * diff, axis=0)
    var = sum_sq_val / num_elements
    rstd = 1.0 / tl.sqrt(var + EPS)
    
    # 3. Normalize and Apply GN Weight/Bias
    gn_w = tl.load(GN_W_ptr + c_glob, mask & (c_idx < C_per_G))
    gn_b = tl.load(GN_B_ptr + c_glob, mask & (c_idx < C_per_G))
    
    out_val = (val - mean) * rstd * gn_w + gn_b
    
    # 4. Store
    out_offsets = pid_n * stride_on + c_glob * stride_oc + h_out_idx * stride_oh + w_out_idx * stride_ow
    tl.store(Out_ptr + out_offsets, out_val, mask & (c_idx < C_per_G))

class OptimizedModel(nn.Module):
    def __init__(self, ref_model):
        super().__init__()
        # Fold BatchNorm into ConvTranspose
        with torch.no_grad():
            conv = ref_model.conv_transpose
            bn = ref_model.batch_norm
            
            # BN parameters
            gamma = bn.weight
            beta = bn.bias
            mean = bn.running_mean
            var = bn.running_var
            eps = bn.eps
            
            std = torch.sqrt(var + eps)
            scale = gamma / std
            
            # Fold into weight: (in_c, out_c, k, k)
            # ConvTranspose2d weight is [in_channels, out_channels, kH, kW]
            # But it acts on the output channels (dim 1)
            new_weight = conv.weight * scale.view(1, -1, 1, 1)
            
            # Fold into bias
            if conv.bias is not None:
                new_bias = (conv.bias - mean) * scale + beta
            else:
                new_bias = (-mean) * scale + beta
                
            self.conv_folded_weight = nn.Parameter(new_weight)
            self.conv_folded_bias = nn.Parameter(new_bias)
            self.stride = conv.stride
            self.padding = conv.padding
            self.output_padding = conv.output_padding
            self.dilation = conv.dilation
            self.groups = conv.groups
            
            # GroupNorm parameters
            self.gn_weight = nn.Parameter(ref_model.group_norm.weight.clone())
            self.gn_bias = nn.Parameter(ref_model.group_norm.bias.clone())
            self.num_groups = ref_model.group_norm.num_groups

    def forward(self, x):
        # 1. Folded ConvTranspose
        # Ensure input is contiguous for cuDNN/Triton
        if not x.is_contiguous():
            x = x.contiguous()
            
        x = F.conv_transpose2d(
            x, self.conv_folded_weight, self.conv_folded_bias,
            stride=self.stride, padding=self.padding, 
            output_padding=self.output_padding, 
            groups=self.groups, dilation=self.dilation
        )
        
        # 2. Fused MaxPool + Tanh + GroupNorm
        N, C, H_in, W_in = x.shape
        H_out, W_out = H_in // 2, W_in // 2
        
        out = torch.empty((N, C, H_out, W_out), device=x.device, dtype=x.dtype)
        
        # Grid: (Batch, NumGroups)
        grid = (N, self.num_groups)
        
        # Reduction size is 16 * 17 * 17 = 4624. 
        # Use a power of 2 for Triton BLOCK_SIZE.
        BLOCK_SIZE = 8192 
        
        fused_pool_tanh_gn_kernel[grid](
            x, self.gn_weight, self.gn_bias, out,
            N, C, H_in, W_in, H_out, W_out,
            self.num_groups, C // self.num_groups,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            BLOCK_SIZE=BLOCK_SIZE
        )
        
        return out

def build_optimized(ref_model: torch.nn.Module):
    return OptimizedModel(ref_model)