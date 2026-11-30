"""Unseen Arbitrary Test Module #2 for `exaforge optimize`: Gemma-3 Logit Soft-Capping Causal Attention.

Standard KernelBench-compatible module interface (`Model(nn.Module)` + `get_inputs()`).
Computes:
  scores = (Q @ K^T) / sqrt(D)
  scores = softcap * tanh(scores / softcap)   # softcap = 30.0 (Gemma-2 / Gemma-3)
  scores = masked_fill(scores, ~causal_mask, -inf)
  out    = softmax(scores, dim=-1) @ V
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """Gemma-3 style Logit Soft-Capping Causal Multi-Head Attention."""

    def __init__(self, softcap: float = 30.0) -> None:
        super().__init__()
        self.softcap = softcap

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # q, k, v: (B, H, T, D) FP16
        B, H, T, D = q.shape
        scale = 1.0 / math.sqrt(D)
        scores = torch.matmul(q, k.transpose(-2, -1)).float() * scale
        scores = self.softcap * torch.tanh(scores / self.softcap)
        causal = torch.tril(torch.ones((T, T), device=q.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal.view(1, 1, T, T), float("-inf"))
        attn = F.softmax(scores, dim=-1).to(q.dtype)
        return torch.matmul(attn, v)


def get_init_inputs() -> list:
    return [30.0]


def get_inputs(
    B: int = 4, H: int = 8, T: int = 512, D: int = 64, seed: int = 100, dist: str = "normal"
) -> list[torch.Tensor]:
    def _mk(s_off: int) -> torch.Tensor:
        g = torch.Generator(device="cuda")
        g.manual_seed(seed + s_off)
        if dist == "uniform_shifted":
            return (torch.rand((B, H, T, D), generator=g, device="cuda", dtype=torch.float16) * 2.0 - 1.0)
        if dist == "extreme":
            x = torch.randn((B, H, T, D), generator=g, device="cuda", dtype=torch.float32) * 3.0
            mask = torch.rand((B, H, T, D), generator=g, device="cuda") < 0.05
            return x.masked_fill(mask, 0.0).to(torch.float16)
        return (torch.randn((B, H, T, D), generator=g, device="cuda", dtype=torch.float32) * 0.5).to(torch.float16)

    return [_mk(1), _mk(2), _mk(3)]


def get_benchmark_shapes() -> list[dict[str, int]]:
    return [
        {"B": 4, "H": 8, "T": 512, "D": 64},
        {"B": 2, "H": 8, "T": 1024, "D": 64},
        {"B": 8, "H": 8, "T": 256, "D": 64},
    ]


def get_hidden_shapes() -> list[dict[str, int]]:
    return [
        {"B": 2, "H": 4, "T": 191, "D": 64},
        {"B": 3, "H": 6, "T": 313, "D": 64},
        {"B": 1, "H": 8, "T": 509, "D": 64},
    ]
