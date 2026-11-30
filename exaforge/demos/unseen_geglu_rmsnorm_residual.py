"""100% Unseen Benchmark Target for `exaforge optimize`: Fused Residual + RMSNorm + GeGLU (Gemma-3 / PaLM-2 FFN Block).

Standard KernelBench-compatible module interface:
  - `Model(nn.Module)` with `.forward(x, residual, gate, up, weight)`
  - `get_inputs()` returning representative GPU tensors
  - `get_init_inputs()` returning constructor args
  - `get_dynamic_shapes()` (optional) providing additional dynamic/prime shapes for OOD verification

Mathematical specification (exact FP32 oracle):
  h = x + residual
  norm = h * rsqrt(mean(h^2, dim=-1, keepdim=True) + eps) * weight
  geglu = (norm * up) * gelu_tanh(gate)
where `gelu_tanh(g) = 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3)))`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """Fused Residual-Add + RMSNorm + Tanh-GeGLU (Gemma-3 / PaLM-2 style)."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        gate: torch.Tensor,
        up: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        h = x.float() + residual.float()
        var = (h * h).mean(dim=-1, keepdim=True)
        norm = h * torch.rsqrt(var + self.eps) * weight.float()
        gelu_gate = F.gelu(gate.float(), approximate="tanh")
        out = norm * up.float() * gelu_gate
        return out.to(x.dtype)


def get_init_inputs() -> list:
    return [1e-6]


def get_inputs(N: int = 4096, D: int = 4096, seed: int = 100, dist: str = "normal") -> list[torch.Tensor]:
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)

    def _mk(shape: tuple[int, ...], s_off: int) -> torch.Tensor:
        gg = torch.Generator(device="cuda")
        gg.manual_seed(seed + s_off)
        if dist == "uniform_shifted":
            return (torch.rand(shape, generator=gg, device="cuda", dtype=torch.float16) * 4.0 - 1.5)
        if dist == "extreme":
            t = torch.randn(shape, generator=gg, device="cuda", dtype=torch.float32) * 8.0
            mask = torch.rand(shape, generator=gg, device="cuda") < 0.05
            return t.masked_fill(mask, 0.0).to(torch.float16)
        return torch.randn(shape, generator=gg, device="cuda", dtype=torch.float16)

    x = _mk((N, D), 1)
    residual = _mk((N, D), 2)
    gate = _mk((N, D), 3)
    up = _mk((N, D), 4)
    weight = _mk((D,), 5)
    return [x, residual, gate, up, weight]


def get_benchmark_shapes() -> list[dict[str, int]]:
    return [
        {"N": 4096, "D": 4096},
        {"N": 2048, "D": 8192},
        {"N": 8192, "D": 2048},
    ]


def get_hidden_shapes() -> list[dict[str, int]]:
    return [
        {"N": 313, "D": 1536},
        {"N": 77, "D": 3072},
        {"N": 1021, "D": 5120},
    ]
