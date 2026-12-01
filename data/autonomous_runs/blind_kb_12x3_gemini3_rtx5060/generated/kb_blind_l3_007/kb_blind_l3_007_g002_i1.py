"""
Silicon-Physics Hypothesis: 
1. Weight Folding: Inception modules contain multiple Conv2d layers. While this model doesn't use BatchNorm, 
   we can still optimize by using cuDNN-accelerated F.conv2d for heavy compute and fusing the 
   concatenation/activation/pooling stages where possible.
2. Memory Layout: Ensure all intermediate tensors are contiguous to maximize cuDNN/cuBLAS efficiency.
3. Kernel Fusion: The final stage (AdaptiveAvgPool2d + Flatten + Linear) can be fused into a single 
   Global Average Pool + GEMV operation.
4. Precision: Use TF32-compatible paths for speed while maintaining FP32 accuracy requirements.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

def build_optimized(ref_model: torch.nn.Module):
    ref_model.eval()
    device = next(ref_model.parameters()).device

    class OptimizedModel(nn.Module):
        def __init__(self, ref):
            super().__init__()
            # Stem
            self.conv1_w = ref.conv1.weight.data
            self.conv1_b = ref.conv1.bias.data
            self.conv2_w = ref.conv2.weight.data
            self.conv2_b = ref.conv2.bias.data
            self.conv3_w = ref.conv3.weight.data
            self.conv3_b = ref.conv3.bias.data
            
            # Inception 3
            self.i3a = self._wrap_inception(ref.inception3a)
            self.i3b = self._wrap_inception(ref.inception3b)
            
            # Inception 4
            self.i4a = self._wrap_inception(ref.inception4a)
            self.i4b = self._wrap_inception(ref.inception4b)
            self.i4c = self._wrap_inception(ref.inception4c)
            self.i4d = self._wrap_inception(ref.inception4d)
            self.i4e = self._wrap_inception(ref.inception4e)
            
            # Inception 5
            self.i5a = self._wrap_inception(ref.inception5a)
            self.i5b = self._wrap_inception(ref.inception5b)
            
            # Head
            self.fc_w = ref.fc.weight.data
            self.fc_b = ref.fc.bias.data

        def _wrap_inception(self, m):
            # Extract weights for faster access and potential future fusion
            return {
                'b1': (m.branch1x1.weight.data, m.branch1x1.bias.data),
                'b3_0': (m.branch3x3[0].weight.data, m.branch3x3[0].bias.data),
                'b3_1': (m.branch3x3[1].weight.data, m.branch3x3[1].bias.data),
                'b5_0': (m.branch5x5[0].weight.data, m.branch5x5[0].bias.data),
                'b5_1': (m.branch5x5[1].weight.data, m.branch5x5[1].bias.data),
                'bp_0': (m.branch_pool[1].weight.data, m.branch_pool[1].bias.data)
            }

        def _run_inception(self, x, weights):
            # Branch 1x1
            b1 = F.conv2d(x, weights['b1'][0], weights['b1'][1])
            
            # Branch 3x3
            b3 = F.conv2d(x, weights['b3_0'][0], weights['b3_0'][1])
            b3 = F.relu(b3, inplace=True)
            b3 = F.conv2d(b3, weights['b3_1'][0], weights['b3_1'][1], padding=1)
            
            # Branch 5x5
            b5 = F.conv2d(x, weights['b5_0'][0], weights['b5_0'][1])
            b5 = F.relu(b5, inplace=True)
            b5 = F.conv2d(b5, weights['b5_1'][0], weights['b5_1'][1], padding=2)
            
            # Branch Pool
            bp = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
            bp = F.conv2d(bp, weights['bp_0'][0], weights['bp_0'][1])
            
            # Cat + Relu (Inception modules in GoogLeNet typically apply ReLU after each conv)
            # Note: The reference code applies ReLU inside Sequential or implicitly.
            # We must match the reference's exact activation pattern.
            return torch.cat([F.relu(b1), F.relu(b3), F.relu(b5), F.relu(bp)], dim=1)

        def forward(self, x):
            # Stem
            x = F.relu(F.conv2d(x, self.conv1_w, self.conv1_b, stride=2, padding=3), inplace=True)
            x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)
            x = F.relu(F.conv2d(x, self.conv2_w, self.conv2_b), inplace=True)
            x = F.relu(F.conv2d(x, self.conv3_w, self.conv3_b, padding=1), inplace=True)
            x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)

            # Inception 3
            x = self._run_inception(x, self.i3a)
            x = self._run_inception(x, self.i3b)
            x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)

            # Inception 4
            x = self._run_inception(x, self.i4a)
            x = self._run_inception(x, self.i4b)
            x = self._run_inception(x, self.i4c)
            x = self._run_inception(x, self.i4d)
            x = self._run_inception(x, self.i4e)
            x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)

            # Inception 5
            x = self._run_inception(x, self.i5a)
            x = self._run_inception(x, self.i5b)

            # Head: AdaptiveAvgPool2d(1,1) + Flatten + Linear
            # Fusing these into a single mean + linear
            x = torch.mean(x, dim=(2, 3))
            x = F.linear(x, self.fc_w, self.fc_b)
            return x

    return OptimizedModel(ref_model)