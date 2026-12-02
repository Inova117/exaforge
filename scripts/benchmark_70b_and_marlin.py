#!/usr/bin/env python3
"""EXAFORGE K1/K2 — 7B / 8B / 70B INT4 Pure-Silicon Showdown vs vLLM Marlin, tinygemm, torchao, bnb, cuBLAS.

Anti-cheat & statistical timing protocol (Kill Criteria K1 & K2):
  - True production shapes:
      * Qwen2.5-7B:  (3584, 3584), (18944, 3584)
      * Llama-3-8B:  (14336, 4096) M=1 & M=4  [true Llama-3-8B FFN intermediate_size=14336]
      * Llama-3-70B: (8192, 8192), (28672, 8192) M=1 & M=4
  - Zero selection bias & exact production dispatch:
      * Benchmarks `g29.run_kernel(x, qw, sc, zp, gs)` directly (exact production dispatch,
        same output allocation semantics as every baseline, zero best-of-2 oracle selection).
      * Verifies slot 0 output directly against exact FP32 oracle (TF32 OFF) before capture.
  - Interleaved cold-L2 multi-replay CUDA Graphs:
      * Allocates rotating weight slots using each backend's TRUE weight bytes so
        `working_set_bytes >= max(l2_evict_mb, 2 * GPU L2 cache)`.
      * Captures all available backends for a shape FIRST, then executes `samples` (default 200)
        randomized round-robin interleaved rounds (each round flushes L2 before each backend's
        100-replay graph) to cancel clock/thermal drift.
      * Unclamped roofline %: >105% flags warm-L2 leakage and invalidates the protocol.
  - Paired bootstrap 95% confidence intervals over interleaved rounds (`paired_interleaved`).
  - Strict `INVALID_PROTOCOL` gate in `evaluate_k1_k2` if replays < 100, samples < 200,
    non-interleaved, cold_l2_verified is False, or torchao falls back from requested compile mode.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import random
import re
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.generated.fused_int4_dequant_gemv import fused_int4_marlin_killer_g029_i3 as g29
from exaforge.core.provenance import collect_provenance, file_sha256
from exaforge.domains.gpu_kernels.benchmarks import TASKS
from exaforge.domains.gpu_kernels.verifier import measure_hardware_profile

SHAPES: tuple[dict[str, Any], ...] = (
    {"label": "Qwen2.5-7B QKV", "M": 1, "N": 3584, "K": 3584, "G": 128},
    {"label": "Qwen2.5-7B FFN", "M": 1, "N": 18944, "K": 3584, "G": 128},
    {"label": "Llama-3-8B FFN", "M": 1, "N": 14336, "K": 4096, "G": 128},
    {"label": "Llama-3-8B FFN M=4", "M": 4, "N": 14336, "K": 4096, "G": 128},
    {"label": "Llama-3-70B Attn", "M": 1, "N": 8192, "K": 8192, "G": 128},
    {"label": "Llama-3-70B FFN", "M": 1, "N": 28672, "K": 8192, "G": 128},
    {"label": "Llama-3-70B FFN M=4", "M": 4, "N": 28672, "K": 8192, "G": 128},
)

TORCHAO_COMPILE_MODES = ("max-autotune-no-cudagraphs", "default")
MIN_PROTOCOL_REPLAYS = 100
MIN_PROTOCOL_SAMPLES = 200
MAX_VALID_ROOFLINE_PCT = 105.0


@dataclass
class _CapturedBackend:
    name: str
    graph: torch.cuda.CUDAGraph
    slot_fns: list[Callable[[], Any]]  # kept alive so graph tensor pointers remain valid
    metric_bytes: int
    slot_weight_bytes: int
    cold_l2_slots: int
    cold_l2_verified: bool
    extra_meta: dict[str, Any]


def _gpu_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _geomean(vals: list[float]) -> float:
    pos = [v for v in vals if v > 0.0]
    return math.exp(sum(math.log(v) for v in pos) / len(pos)) if pos else 0.0


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _tensor_nbytes(obj: Any) -> int:
    """Estimate actual GPU storage bytes of a tensor, torchao quantized weight, or bnb Linear4bit."""
    seen: set[int] = set()

    def _walk(x: Any) -> int:
        if x is None:
            return 0
        oid = id(x)
        if oid in seen:
            return 0
        seen.add(oid)
        total = 0
        if isinstance(x, torch.Tensor):
            # 1. PyTorch tensor subclasses (e.g. torchao 0.18+ Int4TilePackedTo4dTensor)
            if type(x) is not torch.Tensor:
                inner_names: list[str] = []
                if hasattr(x, "__tensor_flatten__"):
                    try:
                        flat_names, _ = x.__tensor_flatten__()
                        inner_names.extend(str(n) for n in flat_names)
                    except Exception:
                        pass
                for meta_attr in ("tensor_data_names", "optional_tensor_data_names"):
                    names = getattr(type(x), meta_attr, None)
                    if names:
                        for n in names:
                            if str(n) not in inner_names:
                                inner_names.append(str(n))
                if inner_names:
                    for attr in inner_names:
                        sub = getattr(x, attr, None)
                        if sub is not None:
                            total += _walk(sub)
                    if total > 0:
                        return total
            # 2. Legacy torchao AffineQuantizedTensor (`tensor_impl`)
            impl = getattr(x, "tensor_impl", None)
            if impl is not None:
                for attr in ("packed_weight", "int_data", "scale_and_zero", "scales", "zeros", "data"):
                    sub = getattr(impl, attr, None)
                    if sub is not None:
                        total += _walk(sub)
                if total > 0:
                    return total
            # 3. bitsandbytes Params4bit (`quant_state`)
            qstate = getattr(x, "quant_state", None)
            if qstate is not None:
                total += x.numel() * x.element_size()
                for attr in ("absmax", "code", "offset"):
                    sub = getattr(qstate, attr, None)
                    if sub is not None:
                        total += _walk(sub)
                return total
            return int(x.numel() * x.element_size())
        if isinstance(x, nn.Module):
            for p in x.parameters():
                total += _walk(p)
            for b in x.buffers():
                total += _walk(b)
            return total
        if isinstance(x, (list, tuple)):
            return sum(_walk(v) for v in x)
        if isinstance(x, dict):
            return sum(_walk(v) for v in x.values())
        return 0

    return _walk(obj)


def compute_cold_l2_slots(
    slot_bytes: int,
    l2_evict_bytes: int,
    max_pool_bytes: int,
    replays_per_event: int,
) -> tuple[int, bool]:
    """Return `(num_slots, cold_l2_verified)` for rotating-buffer cold-L2 CUDA Graphs."""
    sb = max(int(slot_bytes), 1)
    if sb >= l2_evict_bytes:
        return 1, True
    needed = math.ceil(l2_evict_bytes / sb)
    max_by_mem = max(1, int(max_pool_bytes) // sb)
    slots = max(1, min(needed, max(1, int(replays_per_event)), max_by_mem))
    verified = (slots * sb) >= l2_evict_bytes
    return slots, verified


def bootstrap_median_ci(
    samples: list[float], n_boot: int = 2000, seed: int = 2026
) -> dict[str, float]:
    """Compute point estimates and non-parametric 95% bootstrap CI of the median."""
    if not samples:
        return {
            "median_ms": 0.0,
            "mean_ms": 0.0,
            "p10_ms": 0.0,
            "p90_ms": 0.0,
            "ci95_low_ms": 0.0,
            "ci95_high_ms": 0.0,
        }
    ordered = sorted(samples)
    n = len(ordered)
    p10 = ordered[max(0, int(0.10 * (n - 1)))]
    p90 = ordered[min(n - 1, int(0.90 * (n - 1)))]
    med = statistics.median(ordered)
    mean_v = statistics.mean(ordered)
    if n == 1:
        lo = hi = med
    else:
        rng = random.Random(seed)
        boot = sorted(statistics.median(rng.choices(ordered, k=n)) for _ in range(n_boot))
        lo = boot[int(0.025 * (n_boot - 1))]
        hi = boot[int(0.975 * (n_boot - 1))]
    return {
        "median_ms": round(med, 6),
        "mean_ms": round(mean_v, 6),
        "p10_ms": round(p10, 6),
        "p90_ms": round(p90, 6),
        "ci95_low_ms": round(lo, 6),
        "ci95_high_ms": round(hi, 6),
    }


def bootstrap_speedup_ci(
    baseline_samples: list[float],
    candidate_samples: list[float],
    n_boot: int = 2000,
    seed: int = 2026,
    paired: bool = True,
) -> dict[str, Any]:
    """Compute speedup (`median(baseline) / median(candidate)`) with 95% bootstrap CI.

    When `paired=True` (for round-robin interleaved runs of equal length), resamples round
    indices jointly so paired thermal/clock correlation cancels out.
    """
    base_med = statistics.median(baseline_samples)
    cand_med = statistics.median(candidate_samples)
    point_raw = base_med / max(cand_med, 1e-12)

    rng = random.Random(seed)
    nb = len(baseline_samples)
    nc = len(candidate_samples)
    use_paired = paired and (nb == nc) and nb > 0
    ratios: list[float] = []
    for _ in range(n_boot):
        if use_paired:
            idxs = rng.choices(range(nb), k=nb)
            bm = statistics.median([baseline_samples[i] for i in idxs])
            cm = statistics.median([candidate_samples[i] for i in idxs])
        else:
            bm = statistics.median(rng.choices(baseline_samples, k=nb))
            cm = statistics.median(rng.choices(candidate_samples, k=nc))
        ratios.append(bm / max(cm, 1e-12))
    ratios.sort()
    lo = ratios[int(0.025 * (n_boot - 1))]
    hi = ratios[int(0.975 * (n_boot - 1))]
    return {
        "speedup_raw": point_raw,
        "speedup": round(point_raw, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "ci95_excludes_1_0": bool(lo > 1.0 or hi < 1.0),
        "statistically_faster": bool(lo > 1.0),
        "bootstrap_mode": "paired_interleaved" if use_paired else "independent",
    }


def bootstrap_geomean_speedup_ci(
    per_shape_pairs: list[tuple[list[float], list[float]]],
    n_boot: int = 2000,
    seed: int = 2026,
    paired: bool = True,
) -> dict[str, Any]:
    """Compute cross-shape geometric mean speedup and its 95% bootstrap CI."""
    if not per_shape_pairs:
        return {
            "geomean_raw": 0.0,
            "geomean": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "ci95_excludes_1_0": False,
            "statistically_faster": False,
            "shapes_included": 0,
            "bootstrap_mode": "paired_interleaved" if paired else "independent",
        }
    point_ratios = [
        statistics.median(base) / max(statistics.median(cand), 1e-12)
        for base, cand in per_shape_pairs
    ]
    point_gm = _geomean(point_ratios)

    rng = random.Random(seed)
    gms: list[float] = []
    k_shapes = len(per_shape_pairs)
    all_paired = paired and all(len(b) == len(c) and len(b) > 0 for b, c in per_shape_pairs)
    for _ in range(n_boot):
        log_sum = 0.0
        for base, cand in per_shape_pairs:
            if all_paired:
                n = len(base)
                idxs = rng.choices(range(n), k=n)
                bm = statistics.median([base[i] for i in idxs])
                cm = statistics.median([cand[i] for i in idxs])
            else:
                bm = statistics.median(rng.choices(base, k=len(base)))
                cm = statistics.median(rng.choices(cand, k=len(cand)))
            log_sum += math.log(max(bm / max(cm, 1e-12), 1e-12))
        gms.append(math.exp(log_sum / k_shapes))
    gms.sort()
    lo = gms[int(0.025 * (n_boot - 1))]
    hi = gms[int(0.975 * (n_boot - 1))]
    return {
        "geomean_raw": point_gm,
        "geomean": round(point_gm, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "ci95_excludes_1_0": bool(lo > 1.0 or hi < 1.0),
        "statistically_faster": bool(lo > 1.0),
        "shapes_included": k_shapes,
        "bootstrap_mode": "paired_interleaved" if all_paired else "independent",
    }


def evaluate_k1_k2(
    rows: list[dict[str, Any]],
    geomean_cis: dict[str, dict[str, Any]],
    timing_protocol: dict[str, Any] | None = None,
    k1_min_shapes_won: int = 4,
    k2_min_geomean: float = 1.03,
    expected_total_shapes: int = len(SHAPES),
) -> dict[str, Any]:
    """Evaluate Bar Raiser Kill Criteria K1 (Marlin) & K2 (torchao IC95) with strict protocol enforcement."""
    total_shapes = len(rows)
    full_suite = total_shapes >= expected_total_shapes
    proto = timing_protocol or {}

    shared_violations: list[str] = []
    replays = int(proto.get("replays_per_event", 0))
    samples = int(proto.get("samples", 0))
    interleaved = bool(proto.get("timing_interleaved", False))

    if replays < MIN_PROTOCOL_REPLAYS:
        shared_violations.append(f"replays_per_event={replays} < {MIN_PROTOCOL_REPLAYS}")
    if samples < MIN_PROTOCOL_SAMPLES:
        shared_violations.append(f"samples={samples} < {MIN_PROTOCOL_SAMPLES}")
    if not interleaved:
        shared_violations.append("timing_interleaved=False (sequential timing risks thermal/clock drift)")

    for r in rows:
        lbl = r.get("spec", {}).get("label", "shape")
        for bname, bdata in r.get("backends", {}).items():
            if not bdata.get("available"):
                continue
            if not bdata.get("cold_l2_verified", False):
                shared_violations.append(f"{lbl}:{bname} cold_l2_verified=False")
            if bdata.get("roofline_exceeded_105pct", False):
                shared_violations.append(
                    f"{lbl}:{bname} roofline_pct={bdata.get('roofline_pct')}% > {MAX_VALID_ROOFLINE_PCT}%"
                )

    # K1: vLLM Marlin head-to-head across shapes (using UNROUNDED raw speedup ratio)
    marlin_avail = [
        r for r in rows if r["backends"].get("vllm_marlin_int4", {}).get("available")
    ]

    def _raw_ratio(row: dict[str, Any], backend: str) -> float:
        ci = row.get("exaforge_speedup_ci95_vs", {}).get(backend, {})
        if "speedup_raw" in ci:
            return float(ci["speedup_raw"])
        return float(row.get("exaforge_speedup_vs", {}).get(backend, 0.0))

    marlin_won = sum(1 for r in marlin_avail if _raw_ratio(r, "vllm_marlin_int4") >= 1.0)
    marlin_stat_won = sum(
        1
        for r in marlin_avail
        if r.get("exaforge_speedup_ci95_vs", {})
        .get("vllm_marlin_int4", {})
        .get("statistically_faster", False)
    )
    if len(marlin_avail) < total_shapes:
        k1_status = "BLOCKED_MARLIN_UNAVAILABLE"
    elif not full_suite:
        k1_status = "INCOMPLETE_SUBSET"
    elif shared_violations:
        k1_status = "INVALID_PROTOCOL"
    elif marlin_won >= k1_min_shapes_won:
        k1_status = "PASS"
    else:
        k1_status = "KILL"

    k1_eval = {
        "status": k1_status,
        "full_suite_complete": full_suite,
        "protocol_violations": list(shared_violations),
        "rule": f"EXAFORGE >= vllm_marlin_int4 (unrounded) on >= {k1_min_shapes_won}/{expected_total_shapes} shapes under valid protocol",
        "marlin_available_shapes": len(marlin_avail),
        "shapes_total": total_shapes,
        "expected_total_shapes": expected_total_shapes,
        "shapes_won": marlin_won,
        "shapes_statistically_won_ci95": marlin_stat_won,
        "geomean_ci95": geomean_cis.get("vllm_marlin_int4"),
    }

    # K2: torchao_int4_compile timing with protocol enforcement + compile mode parity
    k2_violations = list(shared_violations)
    ao_ci = geomean_cis.get("torchao_int4_compile")
    ao_avail = 0
    for r in rows:
        lbl = r.get("spec", {}).get("label", "shape")
        ao_b = r["backends"].get("torchao_int4_compile", {})
        if ao_b.get("available"):
            ao_avail += 1
            req = ao_b.get("compile_mode_requested")
            act = ao_b.get("compile_mode_actual")
            if req and act and req != act:
                k2_violations.append(f"{lbl}:torchao compile_mode downgraded ({req} -> {act})")

    if not ao_ci or ao_avail < total_shapes:
        k2_status = "BLOCKED_TORCHAO_UNAVAILABLE"
    elif not full_suite:
        k2_status = "INCOMPLETE_SUBSET"
    elif k2_violations:
        k2_status = "INVALID_PROTOCOL"
    elif ao_ci.get("geomean_raw", ao_ci["geomean"]) >= k2_min_geomean and ao_ci["ci95_low"] > 1.0:
        k2_status = "PASS"
    else:
        k2_status = "KILL"

    k2_eval = {
        "status": k2_status,
        "full_suite_complete": full_suite,
        "protocol_violations": k2_violations,
        "rule": f"geomean vs torchao_int4_compile >= {k2_min_geomean:.2f}x AND paired 95% CI lower bound > 1.0 across all {expected_total_shapes} shapes under valid protocol",
        "torchao_available_shapes": ao_avail,
        "shapes_total": total_shapes,
        "expected_total_shapes": expected_total_shapes,
        "geomean_ci95": ao_ci,
    }

    return {
        "K1_marlin": k1_eval,
        "K2_timing_torchao": k2_eval,
    }


def _capture_rotating_graph(
    slot_fns: list[Callable[[], Any]],
    replays_per_event: int = 100,
    warmup_rounds: int = 3,
) -> tuple[torch.cuda.CUDAGraph | None, str | None]:
    """Capture `replays_per_event` rotating-slot calls inside ONE CUDA Graph."""
    try:
        num_slots = len(slot_fns)
        if num_slots == 0:
            return None, "no slot functions provided"
        with torch.no_grad():
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(warmup_rounds):
                    for fn in slot_fns:
                        fn()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for r in range(replays_per_event):
                    slot_fns[r % num_slots]()
            torch.cuda.synchronize()
        return g, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _build_marlin_runner(
    x: torch.Tensor, M: int, N: int, K: int, G: int
) -> tuple[Callable[[], Callable[[], Any]] | None, int, str | None, str | None]:
    """Detect official vLLM GPTQ-Marlin INT4 kernel, verify output shape/finiteness, and return slot factory.

    Returns `(make_slot_fn, actual_slot_weight_bytes, vllm_version, error)`.
    """
    try:
        import vllm  # type: ignore
        from vllm import _custom_ops as ops  # type: ignore

        vllm_ver = str(getattr(vllm, "__version__", "unknown"))
        scalar_types = None
        try:
            from vllm.scalar_type import scalar_types as st  # type: ignore

            scalar_types = st
        except Exception:
            scalar_types = None

        marlin_op = None
        marlin_op_name = None
        for cand_obj, cand_name in (
            (ops, "gptq_marlin_gemm"),
            (ops, "marlin_gemm"),
            (getattr(torch.ops, "_C", None), "gptq_marlin_gemm"),
            (getattr(torch.ops, "_C", None), "marlin_gemm"),
        ):
            fn = getattr(cand_obj, cand_name, None) if cand_obj is not None else None
            if fn is not None:
                marlin_op = fn
                marlin_op_name = cand_name
                break
        if marlin_op is None:
            avail = [x for x in dir(ops) if "marlin" in x.lower()]
            return None, 0, vllm_ver, f"No vLLM Marlin GEMM op found (marlin attrs: {avail})"

        uint4b8 = getattr(scalar_types, "uint4b8", None) if scalar_types is not None else None
        uint4b8_id = getattr(uint4b8, "id", None) if uint4b8 is not None else None
        sig = None
        try:
            sig = inspect.signature(marlin_op)
        except Exception:
            sig = None

        def _alloc_tensors() -> dict[str, torch.Tensor]:
            return {
                "b_q_weight": torch.randint(
                    -(2**31), 2**31 - 1, (K // 16, N * 2), dtype=torch.int32, device="cuda"
                ),
                "b_scales": (
                    torch.rand((K // G, N), dtype=torch.float16, device="cuda") * 0.01 + 0.002
                ).contiguous(),
                "b_zeros": torch.empty(0, dtype=torch.int32, device="cuda"),
                "g_idx": torch.empty(0, dtype=torch.int32, device="cuda"),
                "perm": torch.empty(0, dtype=torch.int32, device="cuda"),
                "ws": torch.zeros(max(1, (N // 64) * 16), dtype=torch.int32, device="cuda"),
            }

        def _candidate_builders(t: dict[str, torch.Tensor]) -> list[tuple[str, Callable[[], Any]]]:
            out: list[tuple[str, Callable[[], Any]]] = []
            if uint4b8 is not None:
                if sig is not None and (
                    "b_q_type" in sig.parameters or "b_type_id" in sig.parameters
                ):
                    kwargs: dict[str, Any] = {
                        "a": x,
                        "c": None,
                        "c_or_none": None,
                        "b_q_weight": t["b_q_weight"],
                        "b_bias": None,
                        "b_bias_or_none": None,
                        "b_scales": t["b_scales"],
                        "b_scales2": None,
                        "a_scales": None,
                        "global_scale": None,
                        "b_zeros": t["b_zeros"],
                        "b_zeros_or_none": t["b_zeros"],
                        "g_idx": t["g_idx"],
                        "g_idx_or_none": t["g_idx"],
                        "perm": t["perm"],
                        "perm_or_none": t["perm"],
                        "workspace": t["ws"],
                        "b_q_type": uint4b8,
                        "b_type_id": uint4b8_id if uint4b8_id is not None else uint4b8,
                        "size_m": M,
                        "size_n": N,
                        "size_k": K,
                        "is_k_full": True,
                        "use_atomic_add": False,
                        "use_fp32_reduce": True,
                        "is_zp_float": False,
                    }
                    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
                    out.append((f"kwargs_{marlin_op_name}", lambda kw=filtered: marlin_op(**kw)))
                    if "b_zeros_or_none" in filtered:
                        kw_none_z = dict(filtered, b_zeros_or_none=None)
                        out.append(
                            (
                                f"kwargs_{marlin_op_name}_none_zeros",
                                lambda kw=kw_none_z: marlin_op(**kw),
                            )
                        )
                if uint4b8_id is not None:
                    out.append(
                        (
                            "pos_15_marlin_gemm_id",
                            lambda: marlin_op(
                                x,
                                None,
                                t["b_q_weight"],
                                None,
                                t["b_scales"],
                                None,
                                None,
                                t["ws"],
                                uint4b8_id,
                                M,
                                N,
                                K,
                                False,
                                True,
                                False,
                            ),
                        )
                    )
                    out.append(
                        (
                            "pos_18_marlin_gemm_id_gidx",
                            lambda: marlin_op(
                                x,
                                None,
                                t["b_q_weight"],
                                None,
                                t["b_scales"],
                                None,
                                None,
                                None,
                                t["g_idx"],
                                t["perm"],
                                t["ws"],
                                uint4b8_id,
                                M,
                                N,
                                K,
                                True,
                                False,
                                True,
                            ),
                        )
                    )
                out.append(
                    (
                        "pos_15_args_uint4b8",
                        lambda: marlin_op(
                            x,
                            None,
                            t["b_q_weight"],
                            None,
                            t["b_scales"],
                            None,
                            None,
                            t["b_zeros"],
                            t["g_idx"],
                            t["perm"],
                            t["ws"],
                            uint4b8,
                            M,
                            N,
                            K,
                            is_k_full=True,
                        ),
                    )
                )
                out.append(
                    (
                        "pos_13_args_uint4b8",
                        lambda: marlin_op(
                            x,
                            None,
                            t["b_q_weight"],
                            t["b_scales"],
                            None,
                            t["b_zeros"],
                            t["g_idx"],
                            t["perm"],
                            t["ws"],
                            uint4b8,
                            M,
                            N,
                            K,
                            is_k_full=True,
                        ),
                    )
                )
                out.append(
                    (
                        "pos_11_args_uint4b8",
                        lambda: marlin_op(
                            x,
                            t["b_q_weight"],
                            t["b_scales"],
                            t["b_zeros"],
                            t["g_idx"],
                            t["perm"],
                            t["ws"],
                            uint4b8,
                            M,
                            N,
                            K,
                            is_k_full=True,
                        ),
                    )
                )
            out.append(
                (
                    "pos_legacy_int4",
                    lambda: marlin_op(
                        x,
                        t["b_q_weight"],
                        t["b_scales"],
                        t["b_zeros"],
                        t["g_idx"],
                        t["perm"],
                        t["ws"],
                        4,
                        M,
                        N,
                        K,
                        True,
                    ),
                )
            )
            return out

        probe_tensors = _alloc_tensors()
        actual_weight_bytes = (
            probe_tensors["b_q_weight"].numel() * probe_tensors["b_q_weight"].element_size()
            + probe_tensors["b_scales"].numel() * probe_tensors["b_scales"].element_size()
        )
        matched_idx: int | None = None
        last_err: str | None = None
        for idx, (_name, fn) in enumerate(_candidate_builders(probe_tensors)):
            try:
                res = fn()
                torch.cuda.synchronize()
                if not isinstance(res, torch.Tensor) or tuple(res.shape) != (M, N):
                    raise ValueError(
                        f"Marlin output shape mismatch: expected {(M, N)}, got {getattr(res, 'shape', type(res))}"
                    )
                if not torch.isfinite(res).all():
                    raise ValueError("Marlin output contains NaN/Inf")
                matched_idx = idx
                break
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"

        del probe_tensors
        _free_cuda()

        if matched_idx is None:
            return None, 0, vllm_ver, f"gptq_marlin_gemm probe failed (sig={sig}): {last_err}"

        def _make_slot() -> Callable[[], Any]:
            t = _alloc_tensors()
            _, fn = _candidate_builders(t)[matched_idx]
            return fn

        return _make_slot, actual_weight_bytes, vllm_ver, None
    except Exception as exc:
        return None, 0, None, f"{type(exc).__name__}: {exc}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="EXAFORGE K1/K2 — 7B/8B/70B & vLLM Marlin Interleaved Cold-L2 Showdown"
    )
    parser.add_argument("--force-hardware", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--replays-per-event",
        type=int,
        default=100,
        help="Replays per CUDA-Event pair inside cold-L2 graph (default: 100 for 0.01us resolution)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=200,
        help="Number of outer interleaved L2-flushed rounds per shape (default: 200)",
    )
    parser.add_argument(
        "--l2-evict-mb",
        type=int,
        default=128,
        help="Minimum rotating working-set size in MB to guarantee cold-L2 per replay (default: 128)",
    )
    parser.add_argument(
        "--max-pool-mb",
        type=int,
        default=512,
        help="Max VRAM MB per backend rotating slot pool",
    )
    parser.add_argument(
        "--compile-mode",
        choices=list(TORCHAO_COMPILE_MODES),
        default="max-autotune-no-cudagraphs",
        help="torch.compile mode for torchao_int4_compile (default: max-autotune-no-cudagraphs)",
    )
    parser.add_argument(
        "--bootstrap-draws",
        type=int,
        default=2000,
        help="Bootstrap draws for paired 95%% confidence intervals (default: 2000)",
    )
    parser.add_argument(
        "--require-marlin",
        action="store_true",
        help="Fail with non-zero exit code if vllm_marlin_int4 is unavailable on any shape (K1 gate)",
    )
    parser.add_argument(
        "--max-shapes",
        type=int,
        default=0,
        help="Optional limit on number of shapes (0 = all 7 shapes; >0 marks subset INCOMPLETE_SUBSET)",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required.", file=sys.stderr)
        return 2

    hw = measure_hardware_profile(
        cache_path=REPO_ROOT / "data" / "hardware_profile.json",
        force=args.force_hardware,
    )
    slug = _gpu_slug(hw.device_name)
    out_path = args.output or (REPO_ROOT / "data" / f"marlin_70b_showdown_{slug}.json")
    props = torch.cuda.get_device_properties(0)
    num_sms = props.multi_processor_count
    gpu_l2_bytes = int(getattr(props, "L2_cache_size", 0) or 0)
    effective_l2_evict_bytes = max(args.l2_evict_mb * 1024 * 1024, 2 * gpu_l2_bytes)

    task = TASKS["fused_int4_dequant_gemv"]
    l2_buf_bytes = max(64 * 1024 * 1024, min(effective_l2_evict_bytes, 256 * 1024 * 1024))
    l2_buf = torch.empty((l2_buf_bytes // 4,), dtype=torch.int32, device="cuda")

    # Stabilize P0 clocks
    warm = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
    for _ in range(40):
        _ = warm @ warm
        l2_buf.zero_()
    torch.cuda.synchronize()
    del warm
    _free_cuda()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    has_torchao = False
    torchao_ver: str | None = None
    try:
        import torchao  # type: ignore
        from torchao.quantization import Int4WeightOnlyConfig, quantize_  # type: ignore

        has_torchao = True
        torchao_ver = str(getattr(torchao, "__version__", "unknown"))
    except Exception:
        pass

    has_bnb = False
    bnb_ver: str | None = None
    try:
        import bitsandbytes as bnb  # type: ignore

        has_bnb = True
        bnb_ver = str(getattr(bnb, "__version__", "unknown"))
    except Exception:
        pass

    shapes_to_run = SHAPES[: args.max_shapes] if args.max_shapes > 0 else SHAPES
    kernel_path = Path(g29.__file__).resolve()
    provenance = collect_provenance(REPO_ROOT)
    provenance["kernel_module_path"] = str(kernel_path)
    provenance["kernel_module_sha256"] = file_sha256(kernel_path)

    print("=" * 124)
    print(
        f"EXAFORGE K1/K2 INTERLEAVED SHOWDOWN | {hw.device_name} ({num_sms} SMs, L2={gpu_l2_bytes / (1024**2):.1f}MB) | "
        f"BW={hw.measured_bw_gb_s:.2f} GB/s"
    )
    print(
        f"Protocol: {args.replays_per_event} replays/event x {args.samples} randomized interleaved rounds | "
        f"Cold-L2 target={effective_l2_evict_bytes / (1024**2):.0f}MB | torchao={args.compile_mode} | require_marlin={args.require_marlin}"
    )
    print("=" * 124)

    rows: list[dict[str, Any]] = []
    per_backend_sample_pairs: dict[str, list[tuple[list[float], list[float]]]] = {}
    vllm_version_seen: str | None = None

    for idx, spec in enumerate(shapes_to_run):
        M, N, K, G = spec["M"], spec["N"], spec["K"], spec["G"]
        shape = {"M": M, "N": N, "K": K, "G": G}
        nbytes = task.analytical_bytes(shape)
        fp16_bytes = (M * K + N * K + M * N) * 2
        floor_ms = (nbytes / (hw.measured_bw_gb_s * 1e9)) * 1000.0

        x, qw, sc, zp, gs = task.make_inputs(shape, "normal", seed=4000 + idx)

        # Compute exact FP32 oracle once (TF32 OFF) to verify the EXACT timed EXAFORGE callable
        torch.backends.cuda.matmul.allow_tf32 = False
        ref_out = task.reference_fn(x, qw, sc, zp, gs)
        torch.cuda.synchronize()
        torch.backends.cuda.matmul.allow_tf32 = True

        backends: dict[str, dict[str, Any]] = {}
        captured: dict[str, _CapturedBackend] = {}

        free_b, _ = torch.cuda.mem_get_info()
        per_backend_cap = min(
            args.max_pool_mb * 1024 * 1024,
            max(effective_l2_evict_bytes + 32 * 1024 * 1024, int(free_b * 0.70 / 6)),
        )

        def _prepare_backend(
            name: str,
            metric_bytes: int,
            slot_weight_bytes: int,
            make_slot_fn: Callable[[], Callable[[], Any]],
            verify_against_ref: bool = False,
            extra_meta: dict[str, Any] | None = None,
        ) -> None:
            slots, cold_ok = compute_cold_l2_slots(
                slot_bytes=slot_weight_bytes,
                l2_evict_bytes=effective_l2_evict_bytes,
                max_pool_bytes=per_backend_cap,
                replays_per_event=args.replays_per_event,
            )
            slot_fns: list[Callable[[], Any]] = []
            try:
                slot_fns = [make_slot_fn() for _ in range(slots)]
                if verify_against_ref:
                    # Verify exact timed callable (slot 0) against FP32 oracle with TF32 OFF
                    torch.backends.cuda.matmul.allow_tf32 = False
                    cand_out = slot_fns[0]()
                    torch.cuda.synchronize()
                    torch.backends.cuda.matmul.allow_tf32 = True
                    if not torch.allclose(
                        cand_out.float(), ref_out.float(), atol=task.atol, rtol=task.rtol
                    ):
                        max_err = float((cand_out.float() - ref_out.float()).abs().max().item())
                        raise AssertionError(
                            f"Accuracy gate failed on {spec} ({name}): max_abs_err={max_err:.5g}"
                        )
                    del cand_out
                graph, err = _capture_rotating_graph(
                    slot_fns=slot_fns, replays_per_event=args.replays_per_event
                )
            except Exception as exc:
                graph, err = None, f"{type(exc).__name__}: {exc}"
                del slot_fns
                slot_fns = []

            if graph is None:
                rec: dict[str, Any] = {"available": False, "error": err or "cudagraph capture failed"}
                if extra_meta:
                    rec.update(extra_meta)
                backends[name] = rec
                return

            captured[name] = _CapturedBackend(
                name=name,
                graph=graph,
                slot_fns=slot_fns,
                metric_bytes=metric_bytes,
                slot_weight_bytes=slot_weight_bytes,
                cold_l2_slots=slots,
                cold_l2_verified=cold_ok,
                extra_meta=dict(extra_meta or {}),
            )

        # 1. EXAFORGE production dispatch (`g29.run_kernel` directly — zero oracle selection bias!)
        exa_slot_bytes = _tensor_nbytes((qw, sc, zp))
        _prepare_backend(
            "exaforge_run_kernel",
            nbytes,
            exa_slot_bytes,
            lambda: (
                lambda qw_s, sc_s, zp_s: (
                    lambda: g29.run_kernel(x, qw_s, sc_s, zp_s, gs)
                )
            )(qw.clone(), sc.clone(), zp.clone()),
            verify_against_ref=True,
            extra_meta={"dispatch": "g29.run_kernel"},
        )
        assert "exaforge_run_kernel" in captured, (
            f"EXAFORGE primary kernel failed capture/verification on {spec}: {backends.get('exaforge_run_kernel')}"
        )

        # 2. Real vLLM Marlin (K1)
        marlin_factory, marlin_slot_bytes, vllm_ver, marlin_err = _build_marlin_runner(x, M, N, K, G)
        if vllm_ver is not None:
            vllm_version_seen = vllm_ver
        if marlin_factory is not None:
            _prepare_backend(
                "vllm_marlin_int4",
                nbytes,
                marlin_slot_bytes,
                marlin_factory,
                extra_meta={"vllm_version": vllm_ver},
            )
        else:
            backends["vllm_marlin_int4"] = {
                "available": False,
                "vllm_version": vllm_ver,
                "error": marlin_err,
            }

        # 3. Meta aten::tinygemm
        try:
            x_bf16_tg = x.to(torch.bfloat16).contiguous()
            w_pack_base = torch.ops.aten._convert_weight_to_int4pack(qw.contiguous(), 2)
            sz_bf16_base = (
                torch.stack((sc.t().contiguous(), zp.t().contiguous()), dim=-1)
                .to(torch.bfloat16)
                .contiguous()
            )
            tiny_slot_bytes = _tensor_nbytes((w_pack_base, sz_bf16_base))
            _prepare_backend(
                "aten_tinygemm_int4",
                nbytes,
                tiny_slot_bytes,
                lambda: (
                    lambda wp, sz: (
                        lambda: torch.ops.aten._weight_int4pack_mm(x_bf16_tg, wp, G, sz)
                    )
                )(w_pack_base.clone(), sz_bf16_base.clone()),
            )
            del w_pack_base, sz_bf16_base
        except Exception as exc:
            backends["aten_tinygemm_int4"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}

        # 4. torchao compiled (K2 — quantize_ separated cleanly from torch.compile fallback)
        if has_torchao:
            try:
                x_bf16_ao = x.to(torch.bfloat16).contiguous()
                probe_lin = nn.Sequential(
                    nn.Linear(K, N, bias=False, dtype=torch.bfloat16, device="cuda")
                ).eval()
                quantize_(
                    probe_lin,
                    Int4WeightOnlyConfig(group_size=G, int4_packing_format="tile_packed_to_4d"),
                )
                ao_slot_bytes = _tensor_nbytes(probe_lin[0].weight) or exa_slot_bytes

                ao_compile_actual = args.compile_mode
                ao_compile_fallback_err: str | None = None
                try:
                    ao_fn = torch.compile(lambda a, w: F.linear(a, w), mode=args.compile_mode)
                    _ = ao_fn(x_bf16_ao, probe_lin[0].weight)
                    torch.cuda.synchronize()
                except Exception as exc:
                    if args.compile_mode != "default":
                        ao_compile_fallback_err = f"{type(exc).__name__}: {exc}"
                        ao_compile_actual = "default"
                        ao_fn = torch.compile(lambda a, w: F.linear(a, w), mode="default")
                        _ = ao_fn(x_bf16_ao, probe_lin[0].weight)
                        torch.cuda.synchronize()
                    else:
                        raise
                del probe_lin

                def _make_ao_slot() -> Callable[[], Any]:
                    lin = nn.Sequential(
                        nn.Linear(K, N, bias=False, dtype=torch.bfloat16, device="cuda")
                    ).eval()
                    quantize_(
                        lin,
                        Int4WeightOnlyConfig(group_size=G, int4_packing_format="tile_packed_to_4d"),
                    )
                    w_q = lin[0].weight
                    return lambda w=w_q, f=ao_fn, xb=x_bf16_ao: f(xb, w)

                _prepare_backend(
                    "torchao_int4_compile",
                    nbytes,
                    ao_slot_bytes,
                    _make_ao_slot,
                    extra_meta={
                        "torchao_version": torchao_ver,
                        "compile_mode_requested": args.compile_mode,
                        "compile_mode_actual": ao_compile_actual,
                        "compile_fallback_error": ao_compile_fallback_err,
                    },
                )
            except Exception as exc:
                backends["torchao_int4_compile"] = {
                    "available": False,
                    "torchao_version": torchao_ver,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        # 5. bitsandbytes NF4
        if has_bnb:
            try:
                probe_bnb = (
                    bnb.nn.Linear4bit(
                        K, N, bias=False, compute_dtype=torch.float16, quant_type="nf4"
                    )
                    .to("cuda")
                    .eval()
                )
                bnb_slot_bytes = _tensor_nbytes(probe_bnb) or exa_slot_bytes
                del probe_bnb

                def _make_bnb_slot() -> Callable[[], Any]:
                    bnb_lin = (
                        bnb.nn.Linear4bit(
                            K, N, bias=False, compute_dtype=torch.float16, quant_type="nf4"
                        )
                        .to("cuda")
                        .eval()
                    )
                    return lambda m=bnb_lin: m(x)

                _prepare_backend(
                    "bitsandbytes_nf4",
                    nbytes,
                    bnb_slot_bytes,
                    _make_bnb_slot,
                    extra_meta={"bitsandbytes_version": bnb_ver},
                )
            except Exception as exc:
                backends["bitsandbytes_nf4"] = {
                    "available": False,
                    "bitsandbytes_version": bnb_ver,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        # 6. cuBLAS FP16
        fp16_weight_bytes = N * K * 2
        _prepare_backend(
            "cublas_fp16_linear",
            fp16_bytes,
            fp16_weight_bytes,
            lambda: (
                lambda w_f: (lambda: F.linear(x, w_f))
            )(torch.randn((N, K), dtype=torch.float16, device="cuda") * 0.02),
        )

        # Interleaved round-robin randomized sampling across ALL captured graphs (cancels thermal/clock drift!)
        active_names = list(captured.keys())
        # 2 unmeasured warmup rounds across all graphs
        for _ in range(2):
            for bname in active_names:
                l2_buf.zero_()
                captured[bname].graph.replay()
        torch.cuda.synchronize()

        raw_samples: dict[str, list[float]] = {bname: [] for bname in active_names}
        rng_order = random.Random(2026 + idx)
        for _round in range(args.samples):
            order = list(active_names)
            rng_order.shuffle(order)
            for bname in order:
                l2_buf.zero_()
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                captured[bname].graph.replay()
                e.record()
                torch.cuda.synchronize()
                raw_samples[bname].append(
                    float(s.elapsed_time(e)) / float(args.replays_per_event)
                )

        # Summarize each captured backend (UNCLAMPED roofline %; >105% flags warm-L2 leakage!)
        for bname, cap in captured.items():
            samples_ms = raw_samples[bname]
            stats = bootstrap_median_ci(samples_ms, n_boot=args.bootstrap_draws, seed=2026 + idx)
            med_ms = stats["median_ms"]
            bw = round((cap.metric_bytes / (max(med_ms, 1e-12) / 1000.0)) / 1e9, 2)
            rf_unclamped = round((bw / max(hw.measured_bw_gb_s, 1e-9)) * 100.0, 2)
            rf_exceeded = bool(rf_unclamped > MAX_VALID_ROOFLINE_PCT)
            cold_ok = bool(cap.cold_l2_verified and not rf_exceeded)
            rec = {
                "available": True,
                "graph_ms": round(med_ms, 5),
                "median_ms": stats["median_ms"],
                "mean_ms": stats["mean_ms"],
                "p10_ms": stats["p10_ms"],
                "p90_ms": stats["p90_ms"],
                "ci95_low_ms": stats["ci95_low_ms"],
                "ci95_high_ms": stats["ci95_high_ms"],
                "bw_gb_s": bw,
                "roofline_pct": rf_unclamped,
                "roofline_exceeded_105pct": rf_exceeded,
                "replays_per_event": args.replays_per_event,
                "samples": len(samples_ms),
                "timing_interleaved": True,
                "slot_weight_mb": round(cap.slot_weight_bytes / (1024 * 1024), 3),
                "cold_l2_slots": cap.cold_l2_slots,
                "working_set_mb": round((cap.cold_l2_slots * cap.slot_weight_bytes) / (1024 * 1024), 2),
                "l2_evict_target_mb": round(effective_l2_evict_bytes / (1024 * 1024), 2),
                "cold_l2_verified": cold_ok,
            }
            rec.update(cap.extra_meta)
            backends[bname] = rec

        exa_rec = backends["exaforge_run_kernel"]
        exa_samples = raw_samples["exaforge_run_kernel"]

        # Paired bootstrap speedups across interleaved rounds
        speedups: dict[str, float] = {}
        speedups_ci95: dict[str, dict[str, Any]] = {}
        for k, v in backends.items():
            if k == "exaforge_run_kernel" or not v.get("available"):
                continue
            ci = bootstrap_speedup_ci(
                raw_samples[k],
                exa_samples,
                n_boot=args.bootstrap_draws,
                seed=3000 + idx,
                paired=True,
            )
            speedups[k] = round(ci["speedup_raw"], 3)
            speedups_ci95[k] = ci
            per_backend_sample_pairs.setdefault(k, []).append((raw_samples[k], exa_samples))

        def _f(k: str) -> str:
            b = backends.get(k, {})
            if not b.get("available"):
                return "N/A"
            ci = speedups_ci95[k]
            return f"{b['bw_gb_s']:6.1f}GB/s ({ci['speedup']:.3f}x [{ci['ci95_low']:.3f},{ci['ci95_high']:.3f}])"

        print(
            f"{spec['label']:<20s} | EXA={exa_rec['median_ms']:.5f}ms "
            f"[{exa_rec['ci95_low_ms']:.5f},{exa_rec['ci95_high_ms']:.5f}] "
            f"({exa_rec['bw_gb_s']:6.1f}GB/s, {exa_rec['roofline_pct']:5.1f}%RF, S={exa_rec['cold_l2_slots']}) | "
            f"Marlin={_f('vllm_marlin_int4')} | torchao={_f('torchao_int4_compile')}",
            flush=True,
        )
        rows.append(
            {
                "spec": spec,
                "int4_bytes": nbytes,
                "physics_floor_ms": round(floor_ms, 5),
                "best_exaforge_kernel": "exaforge_run_kernel",
                "best_exaforge": exa_rec,
                "backends": backends,
                "exaforge_speedup_vs": speedups,
                "exaforge_speedup_ci95_vs": speedups_ci95,
            }
        )

        del captured, raw_samples, ref_out, x, qw, sc, zp
        _free_cuda()

    summary: dict[str, float] = {}
    geomean_cis: dict[str, dict[str, Any]] = {}
    for k in (
        "vllm_marlin_int4",
        "aten_tinygemm_int4",
        "torchao_int4_compile",
        "bitsandbytes_nf4",
        "cublas_fp16_linear",
    ):
        pairs = per_backend_sample_pairs.get(k, [])
        if pairs:
            gm_ci = bootstrap_geomean_speedup_ci(
                pairs, n_boot=args.bootstrap_draws, seed=5000, paired=True
            )
            geomean_cis[k] = gm_ci
            summary[k] = round(gm_ci["geomean_raw"], 3)

    peak_bw = max(r["best_exaforge"]["bw_gb_s"] for r in rows)
    peak_rf = max(r["best_exaforge"]["roofline_pct"] for r in rows)

    all_shapes_interleaved = bool(rows) and all(
        all(b.get("timing_interleaved", False) for b in r["backends"].values() if b.get("available"))
        for r in rows
    )
    timing_protocol = {
        "replays_per_event": args.replays_per_event,
        "samples": args.samples,
        "timing_interleaved": all_shapes_interleaved,
        "bootstrap_mode": "paired_interleaved",
        "effective_timer_resolution_us": round(1.024 / max(args.replays_per_event, 1), 5),
        "l2_evict_target_mb": round(effective_l2_evict_bytes / (1024 * 1024), 2),
        "gpu_l2_cache_mb": round(gpu_l2_bytes / (1024 * 1024), 2),
        "roofline_unclamped_max_valid_pct": MAX_VALID_ROOFLINE_PCT,
        "exaforge_dispatch": "g29.run_kernel (production dispatch, zero best-of-2 selection bias)",
        "torchao_compile_mode_requested": args.compile_mode,
        "torchao_compile_mode_rationale": (
            "max-autotune-no-cudagraphs enables full TorchInductor kernel autotuning while "
            "avoiding nested-CUDAGraph capture conflicts inside the outer cold-L2 rotating CUDAGraph."
        ),
        "marlin_validation_note": (
            "vLLM Marlin probe validates output tensor shape (M, N) and finiteness on random packed "
            "weights for pure-silicon latency timing (not numerical equivalence)."
        ),
        "bootstrap_draws": args.bootstrap_draws,
        "vllm_version": vllm_version_seen,
        "torchao_version": torchao_ver,
        "bitsandbytes_version": bnb_ver,
    }
    kill_eval = evaluate_k1_k2(rows, geomean_cis, timing_protocol=timing_protocol)

    payload = {
        "schema_version": "exaforge_marlin_70b_showdown_v3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": provenance["git_commit"],
        "provenance": provenance,
        "timing_protocol": timing_protocol,
        "hardware_profile": hw.to_dict(),
        "num_sms": num_sms,
        "peak_exaforge_bw_gb_s": peak_bw,
        "peak_exaforge_rf_pct": peak_rf,
        "geomean_exaforge_speedup_vs": summary,
        "geomean_exaforge_speedup_ci95_vs": geomean_cis,
        "kill_criteria_eval": kill_eval,
        "shapes": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=" * 124)
    print(
        f"K1/K2 SHOWDOWN COMPLETE | PEAK EXAFORGE: {peak_bw:.1f} GB/s ({peak_rf:.1f}% of {hw.measured_bw_gb_s:.1f} GB/s Roofline)"
    )
    print(f"  Geomean EXAFORGE Speedup: {summary}")
    print(f"  K1 (Marlin):          {kill_eval['K1_marlin']['status']} -> {kill_eval['K1_marlin']}")
    print(f"  K2 (torchao IC95):    {kill_eval['K2_timing_torchao']['status']} -> {kill_eval['K2_timing_torchao']}")
    print(f"  Saved to: {out_path}")
    print("=" * 124)

    if args.require_marlin and kill_eval["K1_marlin"]["status"] == "BLOCKED_MARLIN_UNAVAILABLE":
        print(
            "ERROR: --require-marlin set, but vllm_marlin_int4 was unavailable on one or more shapes.",
            file=sys.stderr,
        )
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
