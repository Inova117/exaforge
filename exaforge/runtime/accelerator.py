"""EXAFORGE Runtime Accelerator (`exaforge.accelerate(model)`).

Replaces supported PyTorch `nn.Module` layers with EXAFORGE's verified elite
CUDA C++/PTX (NVRTC) and Triton kernels while preserving exact weight sharing
and automatic safe fallbacks for unsupported shapes, dtypes, or CPU tensors.
"""

from __future__ import annotations

import copy
import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Verified elite kernel registry (matches scripts/reproduce_all.py)
ELITE_KERNEL_PATHS: dict[str, tuple[str, str, str]] = {
    "fused_int4_dequant_gemv": (
        "fused_int4_dequant_gemv_g029_i3",
        "data/generated/fused_int4_dequant_gemv/fused_int4_marlin_killer_g029_i3.py",
        "CUDA C++/PTX (NVRTC)",
    ),
    "fused_moe_router_topk": (
        "fused_moe_router_topk_g008_i3",
        "data/generated/fused_moe_router_topk/fused_moe_qwarp_g008_i3.py",
        "CUDA C++/PTX (NVRTC)",
    ),
    "fused_rmsnorm_swiglu": (
        "fused_rmsnorm_swiglu_g001_i0",
        "exaforge/domains/gpu_kernels/seeds/fused_rmsnorm_swiglu_v0.py",
        "Triton",
    ),
    "fused_rope_qknorm": (
        "fused_rope_qknorm_g001_i0",
        "exaforge/domains/gpu_kernels/seeds/fused_rope_qknorm_v0.py",
        "Triton",
    ),
}

_KERNEL_FN_CACHE: dict[str, Callable[..., Any]] = {}


def _load_elite_kernel(task_id: str) -> Callable[..., Any]:
    if task_id in _KERNEL_FN_CACHE:
        return _KERNEL_FN_CACHE[task_id]
    cid, rel_path, _ = ELITE_KERNEL_PATHS[task_id]
    full_path = (REPO_ROOT / rel_path).resolve()
    if not full_path.exists():
        raise FileNotFoundError(f"EXAFORGE elite kernel missing for {task_id}: {full_path}")
    spec = importlib.util.spec_from_file_location(f"exaforge_elite_{cid}", str(full_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load kernel spec: {full_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "run_kernel")
    _KERNEL_FN_CACHE[task_id] = fn
    return fn


# ---------------------------------------------------------------------------
# Standard Reference PyTorch Modules (clean Eager / torch.compile baseline)
# ---------------------------------------------------------------------------
class Int4Linear(nn.Module):
    """Group-quantized INT4 Linear layer (`y = x @ dequant(qweight, scales, zeros)^T`)."""

    exaforge_op = "fused_int4_dequant_gemv"

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 128,
        device: torch.device | str | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        assert in_features % 2 == 0 and in_features % group_size == 0
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size

        g = torch.Generator(device=device or "cpu")
        g.manual_seed(seed)
        qw = torch.randint(
            0, 256, (out_features, in_features // 2),
            generator=g, device=device, dtype=torch.uint8,
        )
        # Small scaled weights so deep 8-layer models maintain realistic unit-variance activations
        scale_mag = 0.02 / max((in_features / 128.0) ** 0.5, 1.0)
        sc = (
            torch.rand((out_features, in_features // group_size), generator=g, device=device, dtype=torch.float16)
            * scale_mag
            + (scale_mag * 0.25)
        )
        zp = (
            torch.rand((out_features, in_features // group_size), generator=g, device=device, dtype=torch.float16)
            * 1.0
            + 7.0
        )
        self.register_buffer("qweight", qw)
        self.register_buffer("scales", sc)
        self.register_buffer("zeros", zp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        low = (self.qweight & 0x0F).to(torch.float32)
        high = ((self.qweight >> 4) & 0x0F).to(torch.float32)
        unpacked = torch.stack((low, high), dim=-1).reshape(self.out_features, self.in_features)
        sc = self.scales.float().repeat_interleave(self.group_size, dim=-1)
        zp = self.zeros.float().repeat_interleave(self.group_size, dim=-1)
        w = (unpacked - zp) * sc
        out = torch.matmul(x2d.float(), w.t()).to(x.dtype)
        return out.reshape(*orig_shape, self.out_features)


class MoERouterTopK(nn.Module):
    """Sparse MoE Router: linear gate -> softmax -> Top-K -> renormalize."""

    exaforge_op = "fused_moe_router_topk"

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int = 8,
        device: torch.device | str | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        g = torch.Generator(device=device or "cpu")
        g.manual_seed(seed)
        w = (
            torch.randn((num_experts, hidden_size), generator=g, device=device, dtype=torch.float32)
            * (1.0 / (hidden_size ** 0.5))
        ).to(torch.float16)
        self.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x2d = x.reshape(-1, self.hidden_size)
        logits = F.linear(x2d, self.weight).float()
        probs = F.softmax(logits, dim=-1)
        top_w, top_i = torch.topk(probs, k=self.top_k, dim=-1, largest=True, sorted=True)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        return top_w.to(torch.float16), top_i.to(torch.int32)


class RMSNormSwiGLU(nn.Module):
    """Fused Residual + RMSNorm + SwiGLU activation (`RMSNorm(x + res) * SiLU(gate)`)."""

    exaforge_op = "fused_rmsnorm_swiglu"

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(
            torch.ones(hidden_size, device=device, dtype=torch.float16),
            requires_grad=False,
        )

    def forward(self, x: torch.Tensor, residual: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        h = x.float() + residual.float()
        rms = torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + self.eps)
        norm = h * rms * self.weight.float()
        out = norm * F.silu(gate.float())
        return out.to(x.dtype)


class RoPEQKNorm(nn.Module):
    """Per-head QK-RMSNorm + Rotary Position Embedding."""

    exaforge_op = "fused_rope_qknorm"

    def __init__(
        self,
        head_dim: int,
        eps: float = 1e-6,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.eps = eps
        self.weight = nn.Parameter(
            torch.ones(head_dim, device=device, dtype=torch.float16),
            requires_grad=False,
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        var = (xf * xf).mean(dim=-1, keepdim=True)
        xn = xf * torch.rsqrt(var + self.eps) * self.weight.float()
        half = xn.shape[-1] // 2
        x1 = xn[..., :half]
        x2 = xn[..., half:]
        c = cos.float().unsqueeze(1)
        s = sin.float().unsqueeze(1)
        y1 = x1 * c - x2 * s
        y2 = x1 * s + x2 * c
        return torch.cat((y1, y2), dim=-1).to(x.dtype)


# ---------------------------------------------------------------------------
# EXAFORGE Drop-In Accelerated Wrappers (with automatic safe fallback)
# ---------------------------------------------------------------------------
class ExaforgeInt4Linear(nn.Module):
    def __init__(self, orig: Int4Linear) -> None:
        super().__init__()
        self.orig = orig
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.group_size = orig.group_size
        self._kernel = _load_elite_kernel("fused_int4_dequant_gemv")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == torch.float16:
            orig_shape = x.shape[:-1]
            x2d = x.reshape(-1, self.in_features)
            if 1 <= x2d.shape[0] <= 8:
                out = self._kernel(
                    x2d, self.orig.qweight, self.orig.scales, self.orig.zeros, self.group_size
                )
                return out.reshape(*orig_shape, self.out_features)
        return self.orig(x)


class ExaforgeMoERouterTopK(nn.Module):
    def __init__(self, orig: MoERouterTopK) -> None:
        super().__init__()
        self.orig = orig
        self.hidden_size = orig.hidden_size
        self.num_experts = orig.num_experts
        self.top_k = orig.top_k
        self._kernel = _load_elite_kernel("fused_moe_router_topk")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.is_cuda and x.dtype == torch.float16:
            x2d = x.reshape(-1, self.hidden_size)
            logits = F.linear(x2d, self.orig.weight).float()
            return self._kernel(logits, self.top_k)
        return self.orig(x)


class ExaforgeRMSNormSwiGLU(nn.Module):
    def __init__(self, orig: RMSNormSwiGLU) -> None:
        super().__init__()
        self.orig = orig
        self.hidden_size = orig.hidden_size
        self.eps = orig.eps
        self._kernel = _load_elite_kernel("fused_rmsnorm_swiglu")

    def forward(self, x: torch.Tensor, residual: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == torch.float16 and x.shape == residual.shape == gate.shape:
            orig_shape = x.shape
            x2d = x.contiguous().reshape(-1, self.hidden_size)
            r2d = residual.contiguous().reshape(-1, self.hidden_size)
            g2d = gate.contiguous().reshape(-1, self.hidden_size)
            out = self._kernel(x2d, r2d, g2d, self.orig.weight, self.eps)
            return out.reshape(orig_shape)
        return self.orig(x, residual, gate)


class ExaforgeRoPEQKNorm(nn.Module):
    def __init__(self, orig: RoPEQKNorm) -> None:
        super().__init__()
        self.orig = orig
        self.head_dim = orig.head_dim
        self.eps = orig.eps
        self._kernel = _load_elite_kernel("fused_rope_qknorm")

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == torch.float16 and x.ndim == 3 and (x.shape[-1] % 2 == 0):
            return self._kernel(x.contiguous(), self.orig.weight, cos.contiguous(), sin.contiguous(), self.eps)
        return self.orig(x, cos, sin)


_WRAPPER_MAP: dict[str, tuple[type[nn.Module], str]] = {
    "fused_int4_dequant_gemv": (ExaforgeInt4Linear, "fused_int4_dequant_gemv"),
    "fused_moe_router_topk": (ExaforgeMoERouterTopK, "fused_moe_router_topk"),
    "fused_rmsnorm_swiglu": (ExaforgeRMSNormSwiGLU, "fused_rmsnorm_swiglu"),
    "fused_rope_qknorm": (ExaforgeRoPEQKNorm, "fused_rope_qknorm"),
}


@dataclass
class AccelerationReport:
    replaced_count: int = 0
    fallback_count: int = 0
    replaced_modules: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "replaced_count": self.replaced_count,
            "fallback_count": self.fallback_count,
            "replaced_modules": self.replaced_modules,
        }


def _clone_module_sharing_weights(model: nn.Module) -> nn.Module:
    """Shallow-copy module hierarchy while sharing parameter/buffer tensors (zero VRAM duplication)."""
    memo: dict[int, Any] = {}
    for p in model.parameters():
        memo[id(p)] = p
    for b in model.buffers():
        memo[id(b)] = b
    return copy.deepcopy(model, memo)


def _tensor_signature(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return ("T", tuple(obj.shape), str(obj.dtype), str(obj.device))
    if isinstance(obj, (list, tuple)):
        return (type(obj).__name__, tuple(_tensor_signature(x) for x in obj))
    return ("S", type(obj).__name__, obj)


def _clone_static_structure(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, list):
        return [_clone_static_structure(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_static_structure(x) for x in obj)
    return obj


def _copy_into_static(dst: Any, src: Any) -> None:
    if isinstance(dst, torch.Tensor):
        if dst.data_ptr() != src.data_ptr():
            dst.copy_(src)
    elif isinstance(dst, (list, tuple)):
        for d, s in zip(dst, src):
            _copy_into_static(d, s)


def _all_cuda_tensors(obj: Any) -> bool:
    if isinstance(obj, torch.Tensor):
        return bool(obj.is_cuda)
    if isinstance(obj, (list, tuple)):
        return all(_all_cuda_tensors(x) for x in obj)
    return True


class ExaforgeCudaGraphRunner(nn.Module):
    """Shape-keyed CUDA Graph wrapper eliminating Python/CPU dispatch overhead.

    Captures a static `torch.cuda.CUDAGraph` per unique input shape signature on first call,
    copies live inputs into static device buffers, and replays the full accelerated graph in
    ~1 us host overhead. Automatically falls back to eager accelerated execution on CPU inputs,
    grad-enabled calls, or unsupported dynamic ops.
    """

    def __init__(self, inner: nn.Module, warmup_iters: int = 3) -> None:
        super().__init__()
        self.inner = inner
        self.warmup_iters = warmup_iters
        self._graphs: dict[Any, tuple[torch.cuda.CUDAGraph, Any, Any]] = {}
        self._failed_sigs: set[Any] = set()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs or torch.is_grad_enabled() or not torch.cuda.is_available() or not _all_cuda_tensors(args):
            return self.inner(*args, **kwargs)

        sig = _tensor_signature(args)
        if sig in self._failed_sigs:
            return self.inner(*args)

        if sig in self._graphs:
            graph, static_in, static_out = self._graphs[sig]
            _copy_into_static(static_in, args)
            graph.replay()
            return static_out

        # Capture new CUDA Graph on a side stream so PyTorch allocator pools stay clean
        try:
            static_in = _clone_static_structure(args)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(self.warmup_iters):
                    _ = self.inner(*static_in)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = self.inner(*static_in)
            self._graphs[sig] = (graph, static_in, static_out)
            _copy_into_static(static_in, args)
            graph.replay()
            return static_out
        except Exception:
            self._failed_sigs.add(sig)
            return self.inner(*args)


def accelerate(
    model: nn.Module,
    inplace: bool = False,
    cudagraph: bool = False,
    verbose: bool = False,
) -> nn.Module:
    """Drop-in product API: replace compatible submodules with verified EXAFORGE kernels.

    Unsupported submodules remain untouched (safe fallback). By default, returns a
    lightweight wrapper clone sharing the exact same parameter/buffer tensors in VRAM.
    Set `cudagraph=True` to automatically capture shape-keyed CUDA Graphs eliminating
    Python/CPU launch overhead on datacenter GPUs (A100/H100/B200).
    """
    target = model if inplace else _clone_module_sharing_weights(model)
    report = AccelerationReport()

    def _visit(parent: nn.Module, prefix: str) -> None:
        for name, child in list(parent.named_children()):
            fqn = f"{prefix}.{name}" if prefix else name
            op = getattr(child, "exaforge_op", None)
            if op in _WRAPPER_MAP:
                wrapper_cls, task_id = _WRAPPER_MAP[op]
                cid, rel_path, backend = ELITE_KERNEL_PATHS[task_id]
                try:
                    wrapped = wrapper_cls(child)
                    setattr(parent, name, wrapped)
                    report.replaced_count += 1
                    report.replaced_modules.append(
                        {
                            "module": fqn,
                            "op": op,
                            "candidate_id": cid,
                            "backend": backend,
                            "kernel_path": rel_path,
                        }
                    )
                    if verbose:
                        print(f"[exaforge.accelerate] {fqn} -> {cid} ({backend})")
                except Exception as exc:
                    report.fallback_count += 1
                    if verbose:
                        print(f"[exaforge.accelerate] Fallback on {fqn}: {exc}")
            else:
                if len(list(child.children())) == 0:
                    report.fallback_count += 1
                else:
                    _visit(child, fqn)

    _visit(target, "")
    if cudagraph:
        runner = ExaforgeCudaGraphRunner(target)
        setattr(runner, "_exaforge_accel_report", report)
        return runner
    setattr(target, "_exaforge_accel_report", report)
    return target
