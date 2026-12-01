#!/usr/bin/env python3
"""EXAFORGE Phase 2 — 7B / 8B / 70B INT4 Pure-Silicon Showdown vs vLLM Marlin, tinygemm, torchao, bnb, cuBLAS.

Measures CUDA-Graphed Pure-Silicon bandwidth (64 MB L2 flush before EVERY replay) across:
  - Qwen2.5-7B shapes:  (3584, 3584), (18944, 3584)
  - Llama-3-8B shapes:  (4096, 4096), (11008, 4096)
  - Llama-3-70B shapes: (8192, 8192), (28672, 8192)  <- amortizes ~11us event floor to <5%!

Auto-detects real `vLLM` Marlin (`vllm._custom_ops.gptq_marlin_gemm`) when `vllm` is installed!
Writes audited JSON to `data/marlin_70b_showdown_<gpu_slug>.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from exaforge.domains.gpu_kernels.benchmarks import TASKS
from exaforge.domains.gpu_kernels.verifier import measure_hardware_profile
from data.generated.fused_int4_dequant_gemv import fused_int4_marlin_killer_g029_i3 as g29

SHAPES: tuple[dict[str, Any], ...] = (
    {"label": "Qwen2.5-7B QKV", "M": 1, "N": 3584, "K": 3584, "G": 128},
    {"label": "Qwen2.5-7B FFN", "M": 1, "N": 18944, "K": 3584, "G": 128},
    {"label": "Llama-3-8B FFN", "M": 1, "N": 11008, "K": 4096, "G": 128},
    {"label": "Llama-3-8B FFN M=4", "M": 4, "N": 11008, "K": 4096, "G": 128},
    {"label": "Llama-3-70B Attn", "M": 1, "N": 8192, "K": 8192, "G": 128},
    {"label": "Llama-3-70B FFN", "M": 1, "N": 28672, "K": 8192, "G": 128},
    {"label": "Llama-3-70B FFN M=4", "M": 4, "N": 28672, "K": 8192, "G": 128},
)


def _gpu_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _geomean(vals: list[float]) -> float:
    pos = [v for v in vals if v > 0.0]
    return math.exp(sum(math.log(v) for v in pos) / len(pos)) if pos else 0.0


def _time_graph_l2(fn: Callable[[], Any], l2_buf: torch.Tensor, warmup: int = 5, iters: int = 35) -> float | None:
    try:
        with torch.no_grad():
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(warmup):
                    fn()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            torch.cuda.synchronize()

            ts: list[float] = []
            for _ in range(iters):
                l2_buf.zero_()
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                g.replay()
                e.record()
                torch.cuda.synchronize()
                ts.append(float(s.elapsed_time(e)))
        return round(statistics.median(ts), 5)
    except Exception:
        return None


def _try_vllm_marlin(x: torch.Tensor, M: int, N: int, K: int, G: int) -> tuple[Callable[[], Any] | None, str | None]:
    """Construct an official vLLM GPTQ-Marlin INT4 kernel runner (handles vLLM 0.6–0.9+ signatures)."""
    try:
        from vllm import _custom_ops as ops  # type: ignore
        from vllm.scalar_type import scalar_types  # type: ignore

        b_q_weight = torch.randint(-2**31, 2**31 - 1, (K // 16, N * 2), dtype=torch.int32, device="cuda")
        b_scales = (torch.rand((K // G, N), dtype=torch.float16, device="cuda") * 0.01 + 0.002).contiguous()
        b_zeros = torch.empty(0, dtype=torch.int32, device="cuda")
        g_idx = torch.empty(0, dtype=torch.int32, device="cuda")
        perm = torch.empty(0, dtype=torch.int32, device="cuda")
        ws = torch.zeros(max(1, N // 64 * 16), dtype=torch.int32, device="cuda")

        # Try modern vLLM signature first, then fallback signatures
        candidates = [
            lambda: ops.gptq_marlin_gemm(
                x, None, b_q_weight, None, b_scales, None, None, b_zeros, g_idx, perm, ws,
                scalar_types.uint4b8, M, N, K, is_k_full=True
            ),
            lambda: ops.gptq_marlin_gemm(
                x, b_q_weight, b_scales, b_zeros, g_idx, perm, ws,
                scalar_types.uint4b8, M, N, K, is_k_full=True
            ),
            lambda: ops.gptq_marlin_gemm(
                x, b_q_weight, b_scales, b_zeros, g_idx, perm, ws,
                4, M, N, K, True
            ),
        ]
        last_err = None
        for fn in candidates:
            try:
                _ = fn()
                torch.cuda.synchronize()
                return fn, None
            except Exception as exc:
                last_err = repr(exc)
        return None, f"vllm gptq_marlin_gemm signature mismatch: {last_err}"
    except Exception as exc:
        return None, repr(exc)


def main() -> int:
    parser = argparse.ArgumentParser(description="EXAFORGE 7B/70B & vLLM Marlin Pure-Silicon Showdown")
    parser.add_argument("--force-hardware", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required.", file=sys.stderr)
        return 2

    hw = measure_hardware_profile(cache_path=REPO_ROOT / "data" / "hardware_profile.json", force=args.force_hardware)
    slug = _gpu_slug(hw.device_name)
    out_path = args.output or (REPO_ROOT / "data" / f"marlin_70b_showdown_{slug}.json")
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count

    task = TASKS["fused_int4_dequant_gemv"]
    l2_buf = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device="cuda")

    # Stabilize P0 clocks
    warm = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
    for _ in range(40):
        _ = warm @ warm
        l2_buf.zero_()
    torch.cuda.synchronize()
    del warm

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    has_torchao = False
    try:
        from torchao.quantization import Int4WeightOnlyConfig, quantize_
        has_torchao = True
    except Exception:
        pass

    has_bnb = False
    try:
        import bitsandbytes as bnb
        has_bnb = True
    except Exception:
        pass

    print("=" * 116)
    print(f"EXAFORGE PHASE 2 — 7B/8B/70B & vLLM MARLIN SHOWDOWN | {hw.device_name} ({num_sms} SMs) | BW={hw.measured_bw_gb_s:.2f} GB/s")
    print("=" * 116)

    rows: list[dict[str, Any]] = []
    for idx, spec in enumerate(SHAPES):
        M, N, K, G = spec["M"], spec["N"], spec["K"], spec["G"]
        shape = {"M": M, "N": N, "K": K, "G": G}
        nbytes = task.analytical_bytes(shape)
        fp16_bytes = (M * K + N * K + M * N) * 2
        floor_ms = (nbytes / (hw.measured_bw_gb_s * 1e9)) * 1000.0

        x, qw, sc, zp, gs = task.make_inputs(shape, "normal", seed=4000 + idx)

        # Verify EXAFORGE exact FP32 oracle accuracy
        torch.backends.cuda.matmul.allow_tf32 = False
        ref_out = task.reference_fn(x, qw, sc, zp, gs)
        exa_out = g29.run_kernel(x, qw, sc, zp, gs)
        torch.cuda.synchronize()
        torch.backends.cuda.matmul.allow_tf32 = True
        assert torch.allclose(exa_out.float(), ref_out.float(), atol=task.atol, rtol=task.rtol), f"Accuracy fail on {spec}"

        out_buf = torch.empty((M, N), dtype=torch.float16, device="cuda")
        num_tiles = (N + 15) // 16

        backends: dict[str, dict[str, Any]] = {}

        def _rec(name: str, fn: Callable[[], Any], metric_bytes: int) -> None:
            ms = _time_graph_l2(fn, l2_buf)
            if ms is None:
                backends[name] = {"available": False, "error": "cudagraph capture failed"}
                return
            bw = round((metric_bytes / (max(ms, 1e-9) / 1000.0)) / 1e9, 2)
            rf = round(min(100.0, bw / hw.measured_bw_gb_s * 100.0), 2)
            backends[name] = {"available": True, "graph_ms": ms, "bw_gb_s": bw, "roofline_pct": rf}

        # EXAFORGE g029_sk8 & g029_sk2_pers (pick best per shape)
        _rec("exaforge_g29_sk8", lambda: g29._get_fn("int4_lop3_sk8")((num_tiles,), (256,), x, qw, sc, zp, out_buf, M, N, K, gs), nbytes)
        _rec("exaforge_g29_sk2_pers", lambda: g29._get_fn("int4_lop3_sk2_pers")((min(num_tiles, num_sms * 16),), (64,), x, qw, sc, zp, out_buf, M, N, K, gs), nbytes)
        best_exa_k = "exaforge_g29_sk8" if backends["exaforge_g29_sk8"]["graph_ms"] <= backends["exaforge_g29_sk2_pers"]["graph_ms"] else "exaforge_g29_sk2_pers"
        best_exa = backends[best_exa_k]

        # Real vLLM Marlin
        marlin_fn, marlin_err = _try_vllm_marlin(x, M, N, K, G)
        if marlin_fn is not None:
            _rec("vllm_marlin_int4", marlin_fn, nbytes)
        else:
            backends["vllm_marlin_int4"] = {"available": False, "error": marlin_err}

        # Meta aten::tinygemm
        try:
            x_bf16 = x.to(torch.bfloat16).contiguous()
            w_pack = torch.ops.aten._convert_weight_to_int4pack(qw.contiguous(), 2)
            sz_bf16 = torch.stack((sc.t().contiguous(), zp.t().contiguous()), dim=-1).to(torch.bfloat16).contiguous()
            _rec("aten_tinygemm_int4", lambda: torch.ops.aten._weight_int4pack_mm(x_bf16, w_pack, G, sz_bf16), nbytes)
        except Exception as exc:
            backends["aten_tinygemm_int4"] = {"available": False, "error": repr(exc)}

        # torchao compiled
        if has_torchao:
            try:
                x_bf16 = x.to(torch.bfloat16).contiguous()
                ao_lin = nn.Sequential(nn.Linear(K, N, bias=False, dtype=torch.bfloat16, device="cuda")).eval()
                quantize_(ao_lin, Int4WeightOnlyConfig(group_size=G, int4_packing_format="tile_packed_to_4d"))
                ao_comp = torch.compile(ao_lin, mode="default")
                _rec("torchao_int4_compile", lambda: ao_comp(x_bf16), nbytes)
            except Exception as exc:
                backends["torchao_int4_compile"] = {"available": False, "error": repr(exc)}

        # bitsandbytes NF4
        if has_bnb:
            try:
                bnb_lin = bnb.nn.Linear4bit(K, N, bias=False, compute_dtype=torch.float16, quant_type="nf4").to("cuda").eval()
                _rec("bitsandbytes_nf4", lambda: bnb_lin(x), nbytes)
            except Exception as exc:
                backends["bitsandbytes_nf4"] = {"available": False, "error": repr(exc)}

        # cuBLAS FP16
        w_fp16 = torch.randn((N, K), dtype=torch.float16, device="cuda") * 0.02
        _rec("cublas_fp16_linear", lambda: F.linear(x, w_fp16), fp16_bytes)

        speedups = {
            k: round(v["graph_ms"] / best_exa["graph_ms"], 3)
            for k, v in backends.items()
            if not k.startswith("exaforge_") and v.get("available")
        }

        def _f(k: str) -> str:
            b = backends.get(k, {})
            if not b.get("available"):
                return "N/A"
            return f"{b['bw_gb_s']:6.1f}GB/s ({speedups[k]:.2f}x)"

        print(
            f"{spec['label']:<20s} | EXA={best_exa['graph_ms']:.4f}ms ({best_exa['bw_gb_s']:6.1f}GB/s, {best_exa['roofline_pct']:5.1f}%RF) | "
            f"Marlin={_f('vllm_marlin_int4'):<19s} | tinygemm={_f('aten_tinygemm_int4'):<19s} | "
            f"torchao={_f('torchao_int4_compile'):<19s} | cuBLAS={_f('cublas_fp16_linear')}",
            flush=True,
        )
        rows.append({
            "spec": spec,
            "int4_bytes": nbytes,
            "physics_floor_ms": round(floor_ms, 5),
            "best_exaforge_kernel": best_exa_k,
            "best_exaforge": best_exa,
            "backends": backends,
            "exaforge_speedup_vs": speedups,
        })

    summary = {}
    for k in ("vllm_marlin_int4", "aten_tinygemm_int4", "torchao_int4_compile", "bitsandbytes_nf4", "cublas_fp16_linear"):
        vals = [r["exaforge_speedup_vs"][k] for r in rows if k in r["exaforge_speedup_vs"]]
        if vals:
            summary[k] = round(_geomean(vals), 3)

    peak_bw = max(r["best_exaforge"]["bw_gb_s"] for r in rows)
    peak_rf = max(r["best_exaforge"]["roofline_pct"] for r in rows)

    payload = {
        "schema_version": "exaforge_marlin_70b_showdown_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_profile": hw.to_dict(),
        "num_sms": num_sms,
        "peak_exaforge_bw_gb_s": peak_bw,
        "peak_exaforge_rf_pct": peak_rf,
        "geomean_exaforge_speedup_vs": summary,
        "shapes": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=" * 116)
    print(f"7B/70B SHOWDOWN COMPLETE | PEAK EXAFORGE: {peak_bw:.1f} GB/s ({peak_rf:.1f}% of {hw.measured_bw_gb_s:.1f} GB/s Roofline)")
    print(f"  Geomean EXAFORGE Speedup (CUDA-Graphed Pure Silicon): {summary}")
    print(f"Saved to: {out_path}")
    print("=" * 116)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
