"""High-value production LLM / MoE benchmark tasks with analytical roofline models.

Every task specifies:
  - Exact ground-truth PyTorch reference (computed in FP32 for accuracy audit)
  - Public benchmark shapes (used for timing & Roofline %)
  - Hidden dynamic / non-power-of-2 shapes (anti-hardcoding correctness gate)
  - Multi-distribution stress inputs (normal, shifted uniform, extreme scale)
  - Minimum theoretical DRAM bytes moved & FLOPs (to compute honest Roofline %)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class KernelTaskSpec:
    task_id: str
    title: str
    description: str
    benchmark_shapes: tuple[dict[str, int], ...]
    hidden_shapes: tuple[dict[str, int], ...]
    atol: float
    rtol: float
    make_inputs: Callable[[dict[str, int], str, int], tuple[Any, ...]]
    reference_fn: Callable[..., Any]
    analytical_bytes: Callable[[dict[str, int]], int]
    analytical_flops: Callable[[dict[str, int]], int]


def _make_tensor(shape: tuple[int, ...], dist: str, seed: int, dtype: Any, device: str = "cuda"):
    import torch

    g = torch.Generator(device=device)
    g.manual_seed(seed)
    if dist == "normal":
        return torch.randn(shape, generator=g, device=device, dtype=dtype)
    if dist == "uniform_shifted":
        return (torch.rand(shape, generator=g, device=device, dtype=dtype) * 4.0 - 1.5).to(dtype)
    if dist == "extreme":
        t = torch.randn(shape, generator=g, device=device, dtype=torch.float32) * 8.0
        # Include zeros to test division-by-zero / eps stability
        mask = torch.rand(shape, generator=g, device=device) < 0.05
        t = t.masked_fill(mask, 0.0)
        return t.to(dtype)
    raise ValueError(f"Unknown distribution: {dist}")


# ---------------------------------------------------------------------------
# Task 1: Fused Residual + RMSNorm + SwiGLU Gate
# ---------------------------------------------------------------------------
def _inputs_rmsnorm_swiglu(shape: dict[str, int], dist: str, seed: int):
    import torch

    n, d = shape["N"], shape["D"]
    x = _make_tensor((n, d), dist, seed, torch.float16)
    residual = _make_tensor((n, d), dist, seed + 1, torch.float16)
    gate = _make_tensor((n, d), dist, seed + 2, torch.float16)
    weight = _make_tensor((d,), "uniform_shifted", seed + 3, torch.float16)
    return (x, residual, gate, weight)


def _ref_rmsnorm_swiglu(x, residual, gate, weight, eps: float = 1e-6):
    import torch
    import torch.nn.functional as F

    h = x.float() + residual.float()
    var = (h * h).mean(dim=-1, keepdim=True)
    norm = h * torch.rsqrt(var + eps) * weight.float()
    out = norm * F.silu(gate.float())
    return out.to(x.dtype)


def _bytes_rmsnorm_swiglu(shape: dict[str, int]) -> int:
    n, d = shape["N"], shape["D"]
    # Minimum theoretical DRAM traffic: read x, residual, gate, weight; write out (all fp16 = 2B)
    return (4 * n * d + d) * 2


def _flops_rmsnorm_swiglu(shape: dict[str, int]) -> int:
    n, d = shape["N"], shape["D"]
    # add(1) + sq(1) + sum(1) + rsqrt_mul(2) + silu(~4) + mul(1) ~ 10 FLOPs/elem
    return 10 * n * d


# ---------------------------------------------------------------------------
# Task 2: Fused MoE Router (Softmax + Top-K + Renormalize)
# ---------------------------------------------------------------------------
def _inputs_moe_router(shape: dict[str, int], dist: str, seed: int):
    import torch

    t, e, k = shape["T"], shape["E"], shape["K"]
    logits = _make_tensor((t, e), dist, seed, torch.float32)
    # Break exact ties deterministically with tiny ramp so top-k indices are unique
    ramp = torch.arange(e, device="cuda", dtype=torch.float32) * 1e-5
    logits = (logits + ramp.unsqueeze(0)).contiguous()
    return (logits, k)


def _ref_moe_router(logits, k: int):
    import torch

    probs = torch.softmax(logits.float(), dim=-1)
    topk_vals, topk_idx = torch.topk(probs, k=k, dim=-1, largest=True, sorted=True)
    denom = topk_vals.sum(dim=-1, keepdim=True) + 1e-9
    weights = (topk_vals / denom).to(torch.float16)
    return (weights, topk_idx.to(torch.int32))


def _bytes_moe_router(shape: dict[str, int]) -> int:
    t, e, k = shape["T"], shape["E"], shape["K"]
    # Read logits (fp32: 4B), write weights (fp16: 2B) + indices (int32: 4B)
    return t * e * 4 + t * k * 6


def _flops_moe_router(shape: dict[str, int]) -> int:
    t, e, k = shape["T"], shape["E"], shape["K"]
    # Softmax (~5*E) + Top-K (~E*log2(K)) + Renorm (~2*K)
    return t * (6 * e + 3 * k)


# ---------------------------------------------------------------------------
# Task 3: Fused INT4 Group-Scaled Dequantization + GEMV (LLM Decode)
# ---------------------------------------------------------------------------
def _inputs_int4_gemv(shape: dict[str, int], dist: str, seed: int):
    import torch

    m, n, k, gs = shape["M"], shape["N"], shape["K"], shape["G"]
    assert k % 2 == 0 and k % gs == 0
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    x = _make_tensor((m, k), dist, seed, torch.float16)
    # Packed uint8: low nibble = even col, high nibble = odd col, range [0, 15]
    qweight = torch.randint(0, 256, (n, k // 2), generator=g, device="cuda", dtype=torch.uint8)
    scales = (torch.rand((n, k // gs), generator=g, device="cuda", dtype=torch.float16) * 0.08 + 0.01)
    zeros = (torch.rand((n, k // gs), generator=g, device="cuda", dtype=torch.float16) * 2.0 + 7.0)
    return (x, qweight, scales, zeros, gs)


def _ref_int4_gemv(x, qweight, scales, zeros, group_size: int):
    import torch

    n, half_k = qweight.shape
    k = half_k * 2
    low = (qweight & 0x0F).to(torch.float32)
    high = ((qweight >> 4) & 0x0F).to(torch.float32)
    unpacked = torch.stack((low, high), dim=-1).reshape(n, k)
    sc = scales.float().repeat_interleave(group_size, dim=-1)
    zp = zeros.float().repeat_interleave(group_size, dim=-1)
    w = (unpacked - zp) * sc  # (N, K)
    out = torch.matmul(x.float(), w.t())
    return out.to(torch.float16)


def _bytes_int4_gemv(shape: dict[str, int]) -> int:
    m, n, k, gs = shape["M"], shape["N"], shape["K"], shape["G"]
    # Minimum theoretical DRAM traffic:
    # read x (M*K*2), qweight (N*K/2), scales (N*(K/G)*2), zeros (N*(K/G)*2); write out (M*N*2)
    return (m * k * 2) + (n * (k // 2)) + (2 * n * (k // gs) * 2) + (m * n * 2)


def _flops_int4_gemv(shape: dict[str, int]) -> int:
    m, n, k = shape["M"], shape["N"], shape["K"]
    # 2*M*N*K for GEMV + 2*N*K for dequant (sub + mul)
    return 2 * m * n * k + 2 * n * k


# ---------------------------------------------------------------------------
# Task 4: Fused QK-RMSNorm + Rotary Position Embedding (RoPE)
# ---------------------------------------------------------------------------
def _inputs_rope_qknorm(shape: dict[str, int], dist: str, seed: int):
    import torch

    b, h, d = shape["B"], shape["H"], shape["D"]
    assert d % 2 == 0
    x = _make_tensor((b, h, d), dist, seed, torch.float16)
    weight = _make_tensor((d,), "uniform_shifted", seed + 1, torch.float16)
    # Precomputed cos/sin tables: (B, D // 2)
    angles = _make_tensor((b, d // 2), "uniform_shifted", seed + 2, torch.float32)
    cos = torch.cos(angles).to(torch.float16).contiguous()
    sin = torch.sin(angles).to(torch.float16).contiguous()
    return (x, weight, cos, sin)


def _ref_rope_qknorm(x, weight, cos, sin, eps: float = 1e-6):
    import torch

    xf = x.float()
    var = (xf * xf).mean(dim=-1, keepdim=True)
    xn = xf * torch.rsqrt(var + eps) * weight.float()
    half = xn.shape[-1] // 2
    x1 = xn[..., :half]
    x2 = xn[..., half:]
    c = cos.float().unsqueeze(1)  # (B, 1, D//2)
    s = sin.float().unsqueeze(1)
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


def _bytes_rope_qknorm(shape: dict[str, int]) -> int:
    b, h, d = shape["B"], shape["H"], shape["D"]
    # Read x (B*H*D*2), weight (D*2), cos/sin (2*B*(D/2)*2); write out (B*H*D*2)
    return (2 * b * h * d + d + 2 * b * (d // 2)) * 2


def _flops_rope_qknorm(shape: dict[str, int]) -> int:
    b, h, d = shape["B"], shape["H"], shape["D"]
    # RMSNorm (~5*D) + RoPE rotation (3 FLOPs/elem)
    return b * h * d * 8


# ---------------------------------------------------------------------------
# Task 5: Fused Online Cross-Entropy Loss (Large-Vocab LLM Training Bottleneck)
# ---------------------------------------------------------------------------
def _inputs_cross_entropy(shape: dict[str, int], dist: str, seed: int):
    import torch

    n, v = shape["N"], shape["V"]
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    logits = _make_tensor((n, v), dist, seed, torch.float16)
    targets = torch.randint(0, v, (n,), generator=g, device="cuda", dtype=torch.int64)
    return (logits, targets)


def _ref_cross_entropy(logits, targets):
    import torch
    import torch.nn.functional as F

    # Per-token cross entropy loss (FP32) so accuracy is audited per row
    return F.cross_entropy(logits.float(), targets, reduction="none")


def _bytes_cross_entropy(shape: dict[str, int]) -> int:
    n, v = shape["N"], shape["V"]
    # Read logits (N*V*2) + targets (N*8); write per-token loss (N*4)
    return n * v * 2 + n * 12


def _flops_cross_entropy(shape: dict[str, int]) -> int:
    n, v = shape["N"], shape["V"]
    # Online max + exp + sum + log (~5*V FLOPs/token)
    return 5 * n * v


TASKS: dict[str, KernelTaskSpec] = {
    "fused_rmsnorm_swiglu": KernelTaskSpec(
        task_id="fused_rmsnorm_swiglu",
        title="Fused Residual + RMSNorm + SwiGLU Gate",
        description=(
            "Single-pass fusion of residual addition, RMSNorm, and SiLU gating used in "
            "every Llama/Qwen/DeepSeek transformer layer. Eliminates intermediate DRAM round-trips."
        ),
        benchmark_shapes=(
            {"N": 4096, "D": 4096},
            {"N": 2048, "D": 5120},
            {"N": 8192, "D": 2048},
        ),
        hidden_shapes=(
            {"N": 317, "D": 1536},
            {"N": 19, "D": 3072},
            {"N": 1021, "D": 2560},
        ),
        atol=2e-2,
        rtol=2e-2,
        make_inputs=_inputs_rmsnorm_swiglu,
        reference_fn=_ref_rmsnorm_swiglu,
        analytical_bytes=_bytes_rmsnorm_swiglu,
        analytical_flops=_flops_rmsnorm_swiglu,
    ),
    "fused_moe_router_topk": KernelTaskSpec(
        task_id="fused_moe_router_topk",
        title="Fused MoE Softmax + Top-K + Renormalize Router",
        description=(
            "Single-kernel Mixture-of-Experts routing (DeepSeek-V3 / Mixtral / Qwen-MoE). "
            "Computes numerically stable softmax, top-K selection, and renormalized routing weights."
        ),
        benchmark_shapes=(
            {"T": 4096, "E": 64, "K": 8},
            {"T": 8192, "E": 128, "K": 8},
            {"T": 4096, "E": 256, "K": 8},
        ),
        hidden_shapes=(
            {"T": 313, "E": 64, "K": 4},
            {"T": 1019, "E": 96, "K": 6},
            {"T": 77, "E": 128, "K": 8},
        ),
        atol=1e-2,
        rtol=1e-2,
        make_inputs=_inputs_moe_router,
        reference_fn=_ref_moe_router,
        analytical_bytes=_bytes_moe_router,
        analytical_flops=_flops_moe_router,
    ),
    "fused_int4_dequant_gemv": KernelTaskSpec(
        task_id="fused_int4_dequant_gemv",
        title="Fused INT4 Group-Scaled Dequantization + GEMV (LLM Decode)",
        description=(
            "Core LLM decode kernel (M=1..4): reads packed 4-bit weights from DRAM, "
            "dequantizes with per-group FP16 scale/zero-point in registers, and accumulates GEMV."
        ),
        benchmark_shapes=(
            {"M": 1, "N": 4096, "K": 4096, "G": 128},
            {"M": 1, "N": 11008, "K": 4096, "G": 128},
            {"M": 4, "N": 4096, "K": 4096, "G": 128},
        ),
        hidden_shapes=(
            {"M": 1, "N": 768, "K": 1024, "G": 128},
            {"M": 3, "N": 1536, "K": 2048, "G": 128},
            {"M": 2, "N": 3072, "K": 2560, "G": 128},
        ),
        atol=5e-2,
        rtol=3e-2,
        make_inputs=_inputs_int4_gemv,
        reference_fn=_ref_int4_gemv,
        analytical_bytes=_bytes_int4_gemv,
        analytical_flops=_flops_int4_gemv,
    ),
    "fused_rope_qknorm": KernelTaskSpec(
        task_id="fused_rope_qknorm",
        title="Fused QK-RMSNorm + Rotary Position Embedding (RoPE)",
        description=(
            "Single-pass fusion of per-head QK-RMSNorm and Rotary Position Embedding "
            "used in Qwen-3, Gemma-3, and Llama-4 attention blocks."
        ),
        benchmark_shapes=(
            {"B": 4096, "H": 32, "D": 128},
            {"B": 2048, "H": 64, "D": 128},
            {"B": 8192, "H": 16, "D": 256},
        ),
        hidden_shapes=(
            {"B": 313, "H": 12, "D": 64},
            {"B": 77, "H": 24, "D": 128},
            {"B": 509, "H": 8, "D": 192},
        ),
        atol=2e-2,
        rtol=2e-2,
        make_inputs=_inputs_rope_qknorm,
        reference_fn=_ref_rope_qknorm,
        analytical_bytes=_bytes_rope_qknorm,
        analytical_flops=_flops_rope_qknorm,
    ),
    "fused_cross_entropy_chunked": KernelTaskSpec(
        task_id="fused_cross_entropy_chunked",
        title="Fused Online Chunked Cross-Entropy (Large-Vocab LLM Training)",
        description=(
            "Memory-efficient online LogSumExp cross-entropy over massive vocabularies "
            "(V=32k..128k). Eliminates materializing gigabyte FP32 softmax tensors."
        ),
        benchmark_shapes=(
            {"N": 2048, "V": 32768},
            {"N": 1024, "V": 65536},
            {"N": 512, "V": 128256},
        ),
        hidden_shapes=(
            {"N": 137, "V": 32000},
            {"N": 61, "V": 50257},
            {"N": 251, "V": 65536},
        ),
        atol=1e-2,
        rtol=1e-2,
        make_inputs=_inputs_cross_entropy,
        reference_fn=_ref_cross_entropy,
        analytical_bytes=_bytes_cross_entropy,
        analytical_flops=_flops_cross_entropy,
    ),
}

CORE_TASK_IDS: tuple[str, ...] = tuple(TASKS.keys())

# Register the 10 external KernelBench-Verified Level 2 & Level 3 tasks into unified TASKS
from exaforge.domains.gpu_kernels.kernelbench_suite import (  # noqa: E402
    KERNELBENCH_TASK_IDS,
    KERNELBENCH_TASKS,
)

TASKS.update(KERNELBENCH_TASKS)
