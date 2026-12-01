"""Silicon-Physics Hypothesis: MobileNetV1 latency is dominated by DRAM-bound activation storage between 28 sequential Conv-BN-ReLU stages. By folding BatchNorm parameters into Conv weights/biases and utilizing cuDNN-optimized Conv2d execution, we minimize overhead. We further optimize the tail-end by fusing the Global Average Pool (GAP) into the Linear layer via a custom Triton kernel to eliminate intermediate (N, 1024, 7, 7) write-backs."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def _fused_gap_linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W, K,
    stride_xn, stride_xc, stride_xh, stride_xw,
    stride_wk, stride_wc,
    stride_on, stride_ok,
    BLOCK_C: tl.constexpr, BLOCK_K: tl.constexpr
):
    """
    Fused GAP (mean over H, W) + Linear (MatMul).
    Computes: out[n, k] = sum_c ( (1/(H*W) * sum_hw x[n, c, h, w]) * w[k, c] ) + b[k]
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    
    # Accumulate mean across spatial dims for each channel
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    inv_hw = 1.0 / (H * W)
    
    for c in range(0, C, BLOCK_C):
        c_idx = tl.arange(0, BLOCK_C)
        mask_c = c_idx < (C - c)
        
        # Sum spatial dimensions
        c_sum = tl.zeros([BLOCK_C], dtype=tl.float32)
        for h in range(H):
            for w in range(W):
                x_val = tl.load(x_ptr + pid_n * stride_xn + (c + c_idx) * stride_xc + h * stride_xh + w * stride_xw, mask=mask_c, other=0.0)
                c_sum += x_val
        
        # Multiply by weights
        w_val = tl.load(w_ptr + pid_k * stride_wk + (c + c_idx) * stride_wc, mask=mask_c, other=0.0)
        acc += (c_sum * inv_hw) * w_val

    # Final reduction and bias
    res = tl.sum(acc, axis=0)
    bias = tl.load(b_ptr + pid_k)
    tl.store(out_ptr + pid_n * stride_on + pid_k * stride_ok, res + bias)

class OptimizedMobileNet(nn.Module):
    def __init__(self, ref_model):
        super().__init__()
        self.folded_layers = nn.ModuleList()
        
        # Fold all Conv-BN pairs
        for name, module in ref_model.model.named_children():
            if isinstance(module, nn.Sequential):
                new_seq = nn.Sequential()
                i = 0
                while i < len(module):
                    if i + 1 < len(module) and isinstance(module[i], nn.Conv2d) and isinstance(module[i+1], nn.BatchNorm2d):
                        new_seq.append(self._fold_conv_bn(module[i], module[i+1]))
                        i += 2
                        if i < len(module) and isinstance(module[i], nn.ReLU):
                            new_seq.append(nn.ReLU(inplace=True))
                            i += 1
                    else:
                        new_seq.append(module[i])
                        i += 1
                self.folded_layers.append(new_seq)
            else:
                self.folded_layers.append(module)
        
        self.fc_weight = ref_model.fc.weight
        self.fc_bias = ref_model.fc.bias

    def _fold_conv_bn(self, conv, bn):
        w = conv.weight.data
        mean = bn.running_mean
        var = bn.running_var
        gamma = bn.weight.data
        beta = bn.bias.data
        eps = bn.eps
        
        std = torch.sqrt(var + eps)
        scale = (gamma / std).view(-1, 1, 1, 1)
        
        new_w = w * scale
        new_b = beta - (mean * gamma / std)
        
        folded_conv = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, 
                                conv.stride, conv.padding, groups=conv.groups, bias=True)
        folded_conv.weight.data = new_w
        folded_conv.bias.data = new_b
        return folded_conv

    def forward(self, x):
        for layer in self.folded_layers:
            x = layer(x)
        
        # Fused GAP + Linear
        N, C, H, W = x.shape
        K = self.fc_weight.shape[0]
        out = torch.empty((N, K), device=x.device, dtype=x.dtype)
        
        grid = (N, K)
        _fused_gap_linear_kernel[grid](
            x, self.fc_weight, self.fc_bias, out,
            N, C, H, W, K,
            *x.stride(), self.fc_weight.stride(0), self.fc_weight.stride(1),
            *out.stride(),
            BLOCK_C=32, BLOCK_K=1
        )
        return out

def build_optimized(ref_model: torch.nn.Module):
    return OptimizedMobileNet(ref_model).to(next(ref_model.parameters()).device).eval()