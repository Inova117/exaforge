"""Official KernelBench-Verified External Suite (6 Level 2 + 4 Level 3 Tasks).

Faithfully implements 10 authentic problems from ScalingIntelligence/KernelBench
(Stanford Scaling Intelligence Lab) under EXAFORGE's hermetic verifier contract:
  - Exact PyTorch reference matching the official KernelBench Model.forward()
  - 3 production benchmark shapes + 3 hidden dynamic/prime OOD shapes per task
  - 3 numerical stress distributions (normal, uniform_shifted, extreme) = 18 OOD checks/task
  - Honest analytical minimum DRAM traffic & FLOPs for exact Hardware Roofline %
  - Fair timing against PyTorch Eager (TF32 ON) and torch.compile (TF32 ON) with 64MB L2 flush

Included Official Problems:
  Level 2 (Multi-Operator Fusions):
    1. kb_l2_14_gemm_div_sum_scale          (level2/14_Gemm_Divide_Sum_Scaling.py)
    2. kb_l2_22_matmul_scale_res_clamp_lse_mish (level2/22_Matmul_Scale_ResidualAdd_Clamp_LogSumExp_Mish.py)
    3. kb_l2_37_matmul_swish_bias_groupnorm (level2/37_Matmul_Swish_Sum_GroupNorm.py)
    4. kb_l2_56_matmul_sigmoid_sum          (level2/56_Matmul_Sigmoid_Sum.py)
    5. kb_l2_95_matmul_add_swish_tanh_gelu_hardtanh (level2/95_Matmul_Add_Swish_Tanh_GELU_Hardtanh.py)
    6. kb_l2_99_matmul_gelu_softmax         (level2/99_Matmul_GELU_Softmax.py)
  Level 3 (Real Neural Network Architecture Blocks):
    7. kb_l3_43_mingpt_causal_attention     (level3/43_MinGPTCausalAttention.py)
    8. kb_l3_44_minigpt_block               (level3/44_MiniGPTBlock.py)
    9. kb_l3_50_relu_self_attention         (level3/50_ReLUSelfAttention.py)
   10. kb_l3_31_vision_attention            (level3/31_VisionAttention.py)
"""

from __future__ import annotations

import math
from typing import Any

from exaforge.domains.gpu_kernels.benchmarks import KernelTaskSpec, _make_tensor


def _make_linear_weight(out_f: int, in_f: int, seed: int, dtype: Any, std: float | None = None):
    import torch

    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    # Default Kaiming/Xavier scaling; MinGPT blocks use authentic std=0.02 init
    scale = (1.0 / math.sqrt(in_f)) if std is None else std
    return (torch.randn((out_f, in_f), generator=g, device="cuda", dtype=torch.float32) * scale).to(dtype).contiguous()


def _make_bias(out_f: int, seed: int, dtype: Any):
    import torch

    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    return (torch.randn((out_f,), generator=g, device="cuda", dtype=torch.float32) * 0.1).to(dtype).contiguous()


# ===========================================================================
# LEVEL 2 (6 Authentic Multi-Operator Fusion Problems)
# ===========================================================================

# ---------------------------------------------------------------------------
# KB L2 #14: Gemm + Divide(2) + Sum(dim=1) + Scaling(1.5) (Official FP32/TF32)
# ---------------------------------------------------------------------------
def _inputs_kb_l2_14(shape: dict[str, int], dist: str, seed: int):
    import torch

    m, k, n = shape["M"], shape["K"], shape["N"]
    x = _make_tensor((m, k), dist, seed, torch.float32)
    w = _make_linear_weight(n, k, seed + 1, torch.float32)
    scaling_factor = 1.5
    return (x, w, scaling_factor)


def _ref_kb_l2_14(x, weight, scaling_factor: float):
    import torch

    y = torch.matmul(x, weight.t())
    y = y / 2.0
    y = torch.sum(y, dim=1, keepdim=True)
    y = y * scaling_factor
    return y


def _bytes_kb_l2_14(shape: dict[str, int]) -> int:
    m, k, n = shape["M"], shape["K"], shape["N"]
    # Minimum theoretical DRAM traffic (FP32 = 4B): read x (M*K*4), weight (N*K*4); write out (M*4)
    return (m * k + n * k + m) * 4


def _flops_kb_l2_14(shape: dict[str, int]) -> int:
    m, k, n = shape["M"], shape["K"], shape["N"]
    # Optimal algebraic reduction requires summing W (N*K) + GEMV (2*M*K)
    return n * k + 2 * m * k


# ---------------------------------------------------------------------------
# KB L2 #22: Matmul + Scale(2.0) + ResidualAdd(x+x) + Clamp(-10,10) + LogSumExp + Mish
# ---------------------------------------------------------------------------
def _inputs_kb_l2_22(shape: dict[str, int], dist: str, seed: int):
    import torch

    m, k, n = shape["M"], shape["K"], shape["N"]
    x = _make_tensor((m, k), dist, seed, torch.float16)
    w = _make_linear_weight(n, k, seed + 1, torch.float16)
    b = _make_bias(n, seed + 2, torch.float16)
    return (x, w, b, 2.0, -10.0, 10.0)


def _ref_kb_l2_22(x, weight, bias, scale_factor: float, clamp_min: float, clamp_max: float):
    import torch
    import torch.nn.functional as F

    h = F.linear(x, weight, bias).float()
    h = h * scale_factor
    h = h + h
    h = torch.clamp(h, clamp_min, clamp_max)
    lse = torch.logsumexp(h, dim=1, keepdim=True)
    out = lse * F.mish(lse)
    return out.to(torch.float16)


def _bytes_kb_l2_22(shape: dict[str, int]) -> int:
    m, k, n = shape["M"], shape["K"], shape["N"]
    return (m * k + n * k + n + m) * 2


def _flops_kb_l2_22(shape: dict[str, int]) -> int:
    m, k, n = shape["M"], shape["K"], shape["N"]
    return 2 * m * n * k + 8 * m * n


# ---------------------------------------------------------------------------
# KB L2 #37: Matmul + Swish + BiasAdd + GroupNorm
# ---------------------------------------------------------------------------
def _inputs_kb_l2_37(shape: dict[str, int], dist: str, seed: int):
    import torch

    m, k, n, g_num = shape["M"], shape["K"], shape["N"], shape["G"]
    x = _make_tensor((m, k), dist, seed, torch.float16)
    w = _make_linear_weight(n, k, seed + 1, torch.float16)
    b = _make_bias(n, seed + 2, torch.float16)
    add_bias = _make_bias(n, seed + 3, torch.float16)
    gn_w = (torch.ones(n, device="cuda", dtype=torch.float16) + _make_bias(n, seed + 4, torch.float16)).contiguous()
    gn_b = _make_bias(n, seed + 5, torch.float16)
    return (x, w, b, add_bias, gn_w, gn_b, g_num)


def _ref_kb_l2_37(x, weight, bias, add_bias, gn_weight, gn_bias, num_groups: int):
    import torch
    import torch.nn.functional as F

    h = F.linear(x, weight, bias)
    hf = h.float()
    hf = torch.sigmoid(hf) * hf + add_bias.float()
    out = F.group_norm(hf, num_groups, gn_weight.float(), gn_bias.float(), eps=1e-5)
    return out.to(torch.float16)


def _bytes_kb_l2_37(shape: dict[str, int]) -> int:
    m, k, n = shape["M"], shape["K"], shape["N"]
    return (m * k + n * k + 4 * n + m * n) * 2


def _flops_kb_l2_37(shape: dict[str, int]) -> int:
    m, k, n = shape["M"], shape["K"], shape["N"]
    return 2 * m * n * k + 12 * m * n


# ---------------------------------------------------------------------------
# KB L2 #56: Matmul + Sigmoid + Sum(dim=1)
# ---------------------------------------------------------------------------
def _inputs_kb_l2_56(shape: dict[str, int], dist: str, seed: int):
    import torch

    m, k, n = shape["M"], shape["K"], shape["N"]
    x = _make_tensor((m, k), dist, seed, torch.float16)
    w = _make_linear_weight(n, k, seed + 1, torch.float16)
    b = _make_bias(n, seed + 2, torch.float16)
    return (x, w, b)


def _ref_kb_l2_56(x, weight, bias):
    import torch
    import torch.nn.functional as F

    h = F.linear(x, weight, bias)
    out = torch.sigmoid(h.float()).sum(dim=1, keepdim=True)
    return out.to(torch.float16)


def _bytes_kb_l2_56(shape: dict[str, int]) -> int:
    m, k, n = shape["M"], shape["K"], shape["N"]
    return (m * k + n * k + n + m) * 2


def _flops_kb_l2_56(shape: dict[str, int]) -> int:
    m, k, n = shape["M"], shape["K"], shape["N"]
    return 2 * m * n * k + 5 * m * n


# ---------------------------------------------------------------------------
# KB L2 #95: Matmul + Add + Swish + Tanh + GELU + Hardtanh
# ---------------------------------------------------------------------------
def _inputs_kb_l2_95(shape: dict[str, int], dist: str, seed: int):
    import torch

    m, k, n = shape["M"], shape["K"], shape["N"]
    x = _make_tensor((m, k), dist, seed, torch.float16)
    w = _make_linear_weight(n, k, seed + 1, torch.float16)
    b = _make_bias(n, seed + 2, torch.float16)
    add_val = _make_bias(n, seed + 3, torch.float16)
    return (x, w, b, add_val)


def _ref_kb_l2_95(x, weight, bias, add_val):
    import torch
    import torch.nn.functional as F

    h = F.linear(x, weight, bias).float()
    h = h + add_val.float()
    h = torch.sigmoid(h) * h
    h = torch.tanh(h)
    h = F.gelu(h)
    h = F.hardtanh(h, min_val=-1.0, max_val=1.0)
    return h.to(torch.float16)


def _bytes_kb_l2_95(shape: dict[str, int]) -> int:
    m, k, n = shape["M"], shape["K"], shape["N"]
    return (m * k + n * k + 2 * n + m * n) * 2


def _flops_kb_l2_95(shape: dict[str, int]) -> int:
    m, k, n = shape["M"], shape["K"], shape["N"]
    return 2 * m * n * k + 18 * m * n


# ---------------------------------------------------------------------------
# KB L2 #99: Matmul + GELU + Softmax(dim=1)
# ---------------------------------------------------------------------------
def _inputs_kb_l2_99(shape: dict[str, int], dist: str, seed: int):
    import torch

    m, k, n = shape["M"], shape["K"], shape["N"]
    x = _make_tensor((m, k), dist, seed, torch.float16)
    w = _make_linear_weight(n, k, seed + 1, torch.float16)
    b = _make_bias(n, seed + 2, torch.float16)
    return (x, w, b)


def _ref_kb_l2_99(x, weight, bias):
    import torch
    import torch.nn.functional as F

    h = F.linear(x, weight, bias).float()
    h = F.gelu(h)
    out = F.softmax(h, dim=1)
    return out.to(torch.float16)


def _bytes_kb_l2_99(shape: dict[str, int]) -> int:
    m, k, n = shape["M"], shape["K"], shape["N"]
    return (m * k + n * k + n + m * n) * 2


def _flops_kb_l2_99(shape: dict[str, int]) -> int:
    m, k, n = shape["M"], shape["K"], shape["N"]
    return 2 * m * n * k + 14 * m * n


# ===========================================================================
# LEVEL 3 (4 Authentic Real Neural Network Architecture Blocks)
# ===========================================================================

# ---------------------------------------------------------------------------
# KB L3 #43: MinGPT Causal Multi-Head Self-Attention
# ---------------------------------------------------------------------------
def _inputs_kb_l3_43(shape: dict[str, int], dist: str, seed: int):
    import torch

    b, t, c, nh = shape["B"], shape["T"], shape["C"], shape["H"]
    x = _make_tensor((b, t, c), dist, seed, torch.float16)
    # Authentic karpathy/minGPT weight init: std = 0.02
    w_qkv = _make_linear_weight(3 * c, c, seed + 1, torch.float16, std=0.02)
    b_qkv = _make_bias(3 * c, seed + 2, torch.float16)
    w_proj = _make_linear_weight(c, c, seed + 3, torch.float16, std=0.02)
    b_proj = _make_bias(c, seed + 4, torch.float16)
    return (x, w_qkv, b_qkv, w_proj, b_proj, nh)


def _ref_kb_l3_43(x, w_qkv, b_qkv, w_proj, b_proj, n_head: int):
    import torch
    import torch.nn.functional as F

    B, T, C = x.shape
    hs = C // n_head
    q, k, v = F.linear(x, w_qkv, b_qkv).split(C, dim=2)
    q = q.view(B, T, n_head, hs).transpose(1, 2)
    k = k.view(B, T, n_head, hs).transpose(1, 2)
    v = v.view(B, T, n_head, hs).transpose(1, 2)
    att = torch.matmul(q, k.transpose(-2, -1)).float() * (1.0 / math.sqrt(hs))
    causal = torch.tril(torch.ones((T, T), device=x.device, dtype=torch.bool))
    att = att.masked_fill(~causal.view(1, 1, T, T), float("-inf"))
    att = F.softmax(att, dim=-1).to(x.dtype)
    y = torch.matmul(att, v)
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    return F.linear(y, w_proj, b_proj)


def _bytes_kb_l3_43(shape: dict[str, int]) -> int:
    b, t, c = shape["B"], shape["T"], shape["C"]
    # Read x, weights; write out (optimal FlashAttention avoids O(T^2) DRAM)
    return (2 * b * t * c + 4 * c * c + 4 * c) * 2


def _flops_kb_l3_43(shape: dict[str, int]) -> int:
    b, t, c = shape["B"], shape["T"], shape["C"]
    # QKV proj (6*B*T*C^2) + Out proj (2*B*T*C^2) + Causal Attn QK^T & AV (~2*B*T^2*C causal half)
    return 8 * b * t * c * c + 2 * b * t * t * c


# ---------------------------------------------------------------------------
# KB L3 #44: Full MiniGPT Transformer Block (LN1 + CausalAttn + Res + LN2 + NewGELU MLP + Res)
# ---------------------------------------------------------------------------
def _inputs_kb_l3_44(shape: dict[str, int], dist: str, seed: int):
    import torch

    b, t, c, nh = shape["B"], shape["T"], shape["C"], shape["H"]
    x = _make_tensor((b, t, c), dist, seed, torch.float16)
    ln1_w = (torch.ones(c, device="cuda", dtype=torch.float16) + _make_bias(c, seed + 1, torch.float16)).contiguous()
    ln1_b = _make_bias(c, seed + 2, torch.float16)
    w_qkv = _make_linear_weight(3 * c, c, seed + 3, torch.float16, std=0.02)
    b_qkv = _make_bias(3 * c, seed + 4, torch.float16)
    w_proj = _make_linear_weight(c, c, seed + 5, torch.float16, std=0.02)
    b_proj = _make_bias(c, seed + 6, torch.float16)
    ln2_w = (torch.ones(c, device="cuda", dtype=torch.float16) + _make_bias(c, seed + 7, torch.float16)).contiguous()
    ln2_b = _make_bias(c, seed + 8, torch.float16)
    w_fc = _make_linear_weight(4 * c, c, seed + 9, torch.float16, std=0.02)
    b_fc = _make_bias(4 * c, seed + 10, torch.float16)
    w_mlp = _make_linear_weight(c, 4 * c, seed + 11, torch.float16, std=0.02)
    b_mlp = _make_bias(c, seed + 12, torch.float16)
    return (x, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w_fc, b_fc, w_mlp, b_mlp, nh)


def _ref_kb_l3_44(x, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w_fc, b_fc, w_mlp, b_mlp, n_head: int):
    import torch
    import torch.nn.functional as F

    B, T, C = x.shape
    hs = C // n_head
    h1 = F.layer_norm(x.float(), (C,), ln1_w.float(), ln1_b.float(), eps=1e-5).to(x.dtype)
    q, k, v = F.linear(h1, w_qkv, b_qkv).split(C, dim=2)
    q = q.view(B, T, n_head, hs).transpose(1, 2)
    k = k.view(B, T, n_head, hs).transpose(1, 2)
    v = v.view(B, T, n_head, hs).transpose(1, 2)
    att = torch.matmul(q, k.transpose(-2, -1)).float() * (1.0 / math.sqrt(hs))
    causal = torch.tril(torch.ones((T, T), device=x.device, dtype=torch.bool))
    att = att.masked_fill(~causal.view(1, 1, T, T), float("-inf"))
    att = F.softmax(att, dim=-1).to(x.dtype)
    y = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, C)
    x = x + F.linear(y, w_proj, b_proj)

    h2 = F.layer_norm(x.float(), (C,), ln2_w.float(), ln2_b.float(), eps=1e-5).to(x.dtype)
    fc = F.linear(h2, w_fc, b_fc).float()
    # Exact Karpathy NewGELU formula from KernelBench level3/44_MiniGPTBlock.py
    gelu = 0.5 * fc * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (fc + 0.044715 * fc * fc * fc)))
    x = x + F.linear(gelu.to(x.dtype), w_mlp, b_mlp)
    return x


def _bytes_kb_l3_44(shape: dict[str, int]) -> int:
    b, t, c = shape["B"], shape["T"], shape["C"]
    # x + out + weights (12*C^2)
    return (2 * b * t * c + 12 * c * c + 13 * c) * 2


def _flops_kb_l3_44(shape: dict[str, int]) -> int:
    b, t, c = shape["B"], shape["T"], shape["C"]
    # Attn projections (8*B*T*C^2) + Causal Attn (2*B*T^2*C) + MLP (16*B*T*C^2)
    return 24 * b * t * c * c + 2 * b * t * t * c


# ---------------------------------------------------------------------------
# KB L3 #50: Causal ReLU Self-Attention (Non-Softmax Attention!)
# ---------------------------------------------------------------------------
def _inputs_kb_l3_50(shape: dict[str, int], dist: str, seed: int):
    import torch

    b, t, c, nh = shape["B"], shape["T"], shape["C"], shape["H"]
    x = _make_tensor((b, t, c), dist, seed, torch.float16)
    # Authentic karpathy/minGPT weight init: std = 0.02 (keeps unnormalized ReLU-Attn finite in FP16)
    w_qkv = _make_linear_weight(3 * c, c, seed + 1, torch.float16, std=0.02)
    b_qkv = _make_bias(3 * c, seed + 2, torch.float16)
    return (x, w_qkv, b_qkv, nh)


def _ref_kb_l3_50(x, w_qkv, b_qkv, n_head: int):
    import torch
    import torch.nn.functional as F

    B, T, C = x.shape
    hs = C // n_head
    q, k, v = F.linear(x, w_qkv, b_qkv).split(C, dim=2)
    q = q.view(B, T, n_head, hs).transpose(1, 2)
    k = k.view(B, T, n_head, hs).transpose(1, 2)
    v = v.view(B, T, n_head, hs).transpose(1, 2)
    att = torch.matmul(q, k.transpose(-2, -1)).float() * (1.0 / math.sqrt(hs))
    causal = torch.tril(torch.ones((T, T), device=x.device, dtype=torch.bool))
    att = att.masked_fill(~causal.view(1, 1, T, T), float("-inf"))
    att = F.relu(att).to(x.dtype)
    y = torch.matmul(att, v)
    return y.transpose(1, 2).contiguous().view(B, T, C)


def _bytes_kb_l3_50(shape: dict[str, int]) -> int:
    b, t, c = shape["B"], shape["T"], shape["C"]
    return (2 * b * t * c + 3 * c * c + 3 * c) * 2


def _flops_kb_l3_50(shape: dict[str, int]) -> int:
    b, t, c = shape["B"], shape["T"], shape["C"]
    return 6 * b * t * c * c + 2 * b * t * t * c


# ---------------------------------------------------------------------------
# KB L3 #31: Vision Attention Block (NCHW -> MHSA -> Residual + LayerNorm -> NCHW)
# ---------------------------------------------------------------------------
def _inputs_kb_l3_31(shape: dict[str, int], dist: str, seed: int):
    import torch

    b, c, h, w, nh = shape["B"], shape["C"], shape["H"], shape["W"], shape["NH"]
    x = _make_tensor((b, c, h, w), dist, seed, torch.float16)
    w_qkv = _make_linear_weight(3 * c, c, seed + 1, torch.float16)
    b_qkv = _make_bias(3 * c, seed + 2, torch.float16)
    w_proj = _make_linear_weight(c, c, seed + 3, torch.float16)
    b_proj = _make_bias(c, seed + 4, torch.float16)
    ln_w = (torch.ones(c, device="cuda", dtype=torch.float16) + _make_bias(c, seed + 5, torch.float16)).contiguous()
    ln_b = _make_bias(c, seed + 6, torch.float16)
    return (x, w_qkv, b_qkv, w_proj, b_proj, ln_w, ln_b, nh)


def _ref_kb_l3_31(x, w_qkv, b_qkv, w_proj, b_proj, ln_w, ln_b, num_heads: int):
    import torch
    import torch.nn.functional as F

    B, C, H, W = x.shape
    S = H * W
    hs = C // num_heads
    # Official KernelBench level3/31_VisionAttention.py: NCHW -> (S, B, C) -> MHA -> LN(attn + x) -> NCHW
    xs = x.view(B, C, S).permute(0, 2, 1).contiguous()  # (B, S, C)
    q, k, v = F.linear(xs, w_qkv, b_qkv).split(C, dim=2)
    q = q.view(B, S, num_heads, hs).transpose(1, 2)
    k = k.view(B, S, num_heads, hs).transpose(1, 2)
    v = v.view(B, S, num_heads, hs).transpose(1, 2)
    att = torch.matmul(q, k.transpose(-2, -1)).float() * (1.0 / math.sqrt(hs))
    att = F.softmax(att, dim=-1).to(x.dtype)
    y = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, S, C)
    y = F.linear(y, w_proj, b_proj)
    out = F.layer_norm((y + xs).float(), (C,), ln_w.float(), ln_b.float(), eps=1e-5).to(x.dtype)
    return out.permute(0, 2, 1).contiguous().view(B, C, H, W)


def _bytes_kb_l3_31(shape: dict[str, int]) -> int:
    b, c, h, w = shape["B"], shape["C"], shape["H"], shape["W"]
    s = h * w
    return (2 * b * s * c + 4 * c * c + 6 * c) * 2


def _flops_kb_l3_31(shape: dict[str, int]) -> int:
    b, c, h, w = shape["B"], shape["C"], shape["H"], shape["W"]
    s = h * w
    # Full bidirectional attention: 4*B*S^2*C + projections 8*B*S*C^2
    return 8 * b * s * c * c + 4 * b * s * s * c


KERNELBENCH_TASKS: dict[str, KernelTaskSpec] = {
    "kb_l2_14_gemm_div_sum_scale": KernelTaskSpec(
        task_id="kb_l2_14_gemm_div_sum_scale",
        title="KernelBench L2 #14: Gemm + Divide + Sum + Scaling",
        description=(
            "Official ScalingIntelligence/KernelBench level2/14_Gemm_Divide_Sum_Scaling. "
            "Computes ((x @ W^T) / 2).sum(dim=1, keepdim=True) * scale."
        ),
        benchmark_shapes=(
            {"M": 1024, "K": 4096, "N": 4096},
            {"M": 512, "K": 8192, "N": 4096},
            {"M": 2048, "K": 4096, "N": 4096},
        ),
        hidden_shapes=(
            {"M": 317, "K": 1536, "N": 1024},
            {"M": 73, "K": 2048, "N": 768},
            {"M": 509, "K": 1024, "N": 1536},
        ),
        atol=2e-2,
        rtol=2e-2,
        make_inputs=_inputs_kb_l2_14,
        reference_fn=_ref_kb_l2_14,
        analytical_bytes=_bytes_kb_l2_14,
        analytical_flops=_flops_kb_l2_14,
    ),
    "kb_l2_22_matmul_scale_res_clamp_lse_mish": KernelTaskSpec(
        task_id="kb_l2_22_matmul_scale_res_clamp_lse_mish",
        title="KernelBench L2 #22: Matmul + Scale + ResAdd + Clamp + LogSumExp + Mish",
        description=(
            "Official ScalingIntelligence/KernelBench level2/22_Matmul_Scale_ResidualAdd_Clamp_LogSumExp_Mish. "
            "6-operator nonlinear reduction fusion."
        ),
        benchmark_shapes=(
            {"M": 1024, "K": 4096, "N": 4096},
            {"M": 512, "K": 4096, "N": 8192},
            {"M": 2048, "K": 2048, "N": 4096},
        ),
        hidden_shapes=(
            {"M": 137, "K": 1024, "N": 1536},
            {"M": 61, "K": 768, "N": 2048},
            {"M": 251, "K": 1536, "N": 1024},
        ),
        atol=5e-2,
        rtol=3e-2,
        make_inputs=_inputs_kb_l2_22,
        reference_fn=_ref_kb_l2_22,
        analytical_bytes=_bytes_kb_l2_22,
        analytical_flops=_flops_kb_l2_22,
    ),
    "kb_l2_37_matmul_swish_bias_groupnorm": KernelTaskSpec(
        task_id="kb_l2_37_matmul_swish_bias_groupnorm",
        title="KernelBench L2 #37: Matmul + Swish + BiasAdd + GroupNorm",
        description=(
            "Official ScalingIntelligence/KernelBench level2/37_Matmul_Swish_Sum_GroupNorm. "
            "Linear projection fused with SiLU activation, residual bias, and GroupNorm."
        ),
        benchmark_shapes=(
            {"M": 2048, "K": 1024, "N": 4096, "G": 64},
            {"M": 4096, "K": 1024, "N": 2048, "G": 32},
            {"M": 1024, "K": 2048, "N": 4096, "G": 64},
        ),
        hidden_shapes=(
            {"M": 317, "K": 768, "N": 1024, "G": 32},
            {"M": 73, "K": 1024, "N": 1536, "G": 48},
            {"M": 509, "K": 512, "N": 2048, "G": 64},
        ),
        atol=3e-2,
        rtol=3e-2,
        make_inputs=_inputs_kb_l2_37,
        reference_fn=_ref_kb_l2_37,
        analytical_bytes=_bytes_kb_l2_37,
        analytical_flops=_flops_kb_l2_37,
    ),
    "kb_l2_56_matmul_sigmoid_sum": KernelTaskSpec(
        task_id="kb_l2_56_matmul_sigmoid_sum",
        title="KernelBench L2 #56: Matmul + Sigmoid + Sum",
        description=(
            "Official ScalingIntelligence/KernelBench level2/56_Matmul_Sigmoid_Sum. "
            "Fuses linear projection with nonlinear sigmoid and row-wise sum reduction."
        ),
        benchmark_shapes=(
            {"M": 128, "K": 4096, "N": 8192},
            {"M": 256, "K": 4096, "N": 4096},
            {"M": 64, "K": 8192, "N": 8192},
        ),
        hidden_shapes=(
            {"M": 37, "K": 1024, "N": 1536},
            {"M": 97, "K": 1536, "N": 2048},
            {"M": 19, "K": 2048, "N": 1024},
        ),
        atol=5e-2,
        rtol=3e-2,
        make_inputs=_inputs_kb_l2_56,
        reference_fn=_ref_kb_l2_56,
        analytical_bytes=_bytes_kb_l2_56,
        analytical_flops=_flops_kb_l2_56,
    ),
    "kb_l2_95_matmul_add_swish_tanh_gelu_hardtanh": KernelTaskSpec(
        task_id="kb_l2_95_matmul_add_swish_tanh_gelu_hardtanh",
        title="KernelBench L2 #95: Matmul + Add + Swish + Tanh + GELU + Hardtanh",
        description=(
            "Official ScalingIntelligence/KernelBench level2/95_Matmul_Add_Swish_Tanh_GELU_Hardtanh. "
            "Dense projection followed by a 5-stage nonlinear activation chain."
        ),
        benchmark_shapes=(
            {"M": 512, "K": 4096, "N": 4096},
            {"M": 1024, "K": 2048, "N": 4096},
            {"M": 256, "K": 4096, "N": 8192},
        ),
        hidden_shapes=(
            {"M": 137, "K": 768, "N": 1536},
            {"M": 61, "K": 1024, "N": 1280},
            {"M": 251, "K": 1536, "N": 1024},
        ),
        atol=2e-2,
        rtol=2e-2,
        make_inputs=_inputs_kb_l2_95,
        reference_fn=_ref_kb_l2_95,
        analytical_bytes=_bytes_kb_l2_95,
        analytical_flops=_flops_kb_l2_95,
    ),
    "kb_l2_99_matmul_gelu_softmax": KernelTaskSpec(
        task_id="kb_l2_99_matmul_gelu_softmax",
        title="KernelBench L2 #99: Matmul + GELU + Softmax",
        description=(
            "Official ScalingIntelligence/KernelBench level2/99_Matmul_GELU_Softmax. "
            "Linear projection fused with GELU nonlinearity and row-wise Softmax."
        ),
        benchmark_shapes=(
            {"M": 512, "K": 4096, "N": 4096},
            {"M": 1024, "K": 2048, "N": 4096},
            {"M": 256, "K": 4096, "N": 8192},
        ),
        hidden_shapes=(
            {"M": 137, "K": 768, "N": 1536},
            {"M": 61, "K": 1024, "N": 1280},
            {"M": 251, "K": 1536, "N": 1024},
        ),
        atol=2e-2,
        rtol=2e-2,
        make_inputs=_inputs_kb_l2_99,
        reference_fn=_ref_kb_l2_99,
        analytical_bytes=_bytes_kb_l2_99,
        analytical_flops=_flops_kb_l2_99,
    ),
    "kb_l3_43_mingpt_causal_attention": KernelTaskSpec(
        task_id="kb_l3_43_mingpt_causal_attention",
        title="KernelBench L3 #43: MinGPT Causal Multi-Head Self-Attention",
        description=(
            "Official ScalingIntelligence/KernelBench level3/43_MinGPTCausalAttention. "
            "End-to-end QKV projection, causal multi-head self-attention, and output projection."
        ),
        benchmark_shapes=(
            {"B": 8, "T": 512, "C": 768, "H": 12},
            {"B": 4, "T": 1024, "C": 768, "H": 12},
            {"B": 16, "T": 256, "C": 768, "H": 12},
        ),
        hidden_shapes=(
            {"B": 3, "T": 137, "C": 384, "H": 6},
            {"B": 2, "T": 251, "C": 512, "H": 8},
            {"B": 5, "T": 97, "C": 768, "H": 12},
        ),
        atol=3e-2,
        rtol=3e-2,
        make_inputs=_inputs_kb_l3_43,
        reference_fn=_ref_kb_l3_43,
        analytical_bytes=_bytes_kb_l3_43,
        analytical_flops=_flops_kb_l3_43,
    ),
    "kb_l3_44_minigpt_block": KernelTaskSpec(
        task_id="kb_l3_44_minigpt_block",
        title="KernelBench L3 #44: Full MiniGPT Transformer Block",
        description=(
            "Official ScalingIntelligence/KernelBench level3/44_MiniGPTBlock. "
            "Full GPT block: LN1 + CausalSelfAttention + Residual + LN2 + NewGELU MLP + Residual."
        ),
        benchmark_shapes=(
            {"B": 8, "T": 512, "C": 768, "H": 12},
            {"B": 4, "T": 1024, "C": 768, "H": 12},
            {"B": 16, "T": 256, "C": 768, "H": 12},
        ),
        hidden_shapes=(
            {"B": 3, "T": 137, "C": 384, "H": 6},
            {"B": 2, "T": 251, "C": 512, "H": 8},
            {"B": 5, "T": 97, "C": 768, "H": 12},
        ),
        atol=5e-2,
        rtol=3e-2,
        make_inputs=_inputs_kb_l3_44,
        reference_fn=_ref_kb_l3_44,
        analytical_bytes=_bytes_kb_l3_44,
        analytical_flops=_flops_kb_l3_44,
    ),
    "kb_l3_50_relu_self_attention": KernelTaskSpec(
        task_id="kb_l3_50_relu_self_attention",
        title="KernelBench L3 #50: Causal ReLU Self-Attention",
        description=(
            "Official ScalingIntelligence/KernelBench level3/50_ReLUSelfAttention. "
            "Non-softmax causal attention using ReLU(QK^T / sqrt(d)) @ V where standard FlashAttention SDPA does not apply."
        ),
        benchmark_shapes=(
            {"B": 8, "T": 512, "C": 768, "H": 12},
            {"B": 4, "T": 1024, "C": 768, "H": 12},
            {"B": 16, "T": 256, "C": 768, "H": 12},
        ),
        hidden_shapes=(
            {"B": 3, "T": 137, "C": 384, "H": 6},
            {"B": 2, "T": 251, "C": 512, "H": 8},
            {"B": 5, "T": 97, "C": 768, "H": 12},
        ),
        atol=5e-2,
        rtol=3e-2,
        make_inputs=_inputs_kb_l3_50,
        reference_fn=_ref_kb_l3_50,
        analytical_bytes=_bytes_kb_l3_50,
        analytical_flops=_flops_kb_l3_50,
    ),
    "kb_l3_31_vision_attention": KernelTaskSpec(
        task_id="kb_l3_31_vision_attention",
        title="KernelBench L3 #31: Vision Multi-Head Attention + Residual LayerNorm",
        description=(
            "Official ScalingIntelligence/KernelBench level3/31_VisionAttention. "
            "Spatial (B,C,H,W) -> bidirectional MHSA -> Residual Add + LayerNorm -> (B,C,H,W)."
        ),
        benchmark_shapes=(
            {"B": 4, "C": 256, "H": 32, "W": 32, "NH": 8},
            {"B": 8, "C": 256, "H": 24, "W": 24, "NH": 8},
            {"B": 2, "C": 512, "H": 32, "W": 32, "NH": 8},
        ),
        hidden_shapes=(
            {"B": 3, "C": 192, "H": 13, "W": 17, "NH": 6},
            {"B": 2, "C": 256, "H": 19, "W": 19, "NH": 8},
            {"B": 5, "C": 128, "H": 11, "W": 13, "NH": 4},
        ),
        atol=3e-2,
        rtol=3e-2,
        make_inputs=_inputs_kb_l3_31,
        reference_fn=_ref_kb_l3_31,
        analytical_bytes=_bytes_kb_l3_31,
        analytical_flops=_flops_kb_l3_31,
    ),
}

KERNELBENCH_TASK_IDS: tuple[str, ...] = tuple(KERNELBENCH_TASKS.keys())
