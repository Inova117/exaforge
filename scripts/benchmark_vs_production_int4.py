#!/usr/bin/env python3
"""Anti-Strawman Production INT4 Benchmark: EXAFORGE vs torchao, aten::tinygemm, bitsandbytes, cuBLAS FP16 & Physical Roofline.

Protocol (identical for every backend):
  - CUDA Events (`enable_timing=True`)
  - 64 MB L2 cache flush (`l2_buf.zero_()`) before EVERY timed iteration
  - 10 warmup iterations + 40 timed iterations (median, p10, p90)
  - TF32 ON for baselines; exact FP32 oracle (TF32 OFF) accuracy check for EXAFORGE
  - Shapes: M in {1, 4}, N in {4096, 11008}, K = 4096, G = 128

Outputs audited JSON to `data/production_int4_comparison.json`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import platform
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from exaforge.core.types import HardwareProfile
from exaforge.domains.gpu_kernels.benchmarks import TASKS
from exaforge.domains.gpu_kernels.verifier import measure_hardware_profile

SHAPES: tuple[dict[str, int], ...] = (
    {"M": 1, "N": 4096, "K": 4096, "G": 128},
    {"M": 1, "N": 11008, "K": 4096, "G": 128},
    {"M": 4, "N": 4096, "K": 4096, "G": 128},
    {"M": 4, "N": 11008, "K": 4096, "G": 128},
)

EXAFORGE_INT4_PATH = REPO_ROOT / "data" / "generated" / "fused_int4_dequant_gemv" / "fused_int4_mma_g025_i3.py"


def _load_exaforge_int4(kernel_path: Path):
    spec = importlib.util.spec_from_file_location("exaforge_int4_kernel", str(kernel_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.run_kernel


def _time_l2_flushed(fn, l2_buf: torch.Tensor, warmup: int = 10, iters: int = 40) -> dict[str, float]:
    with torch.no_grad():
        for _ in range(warmup):
            _ = fn()
        torch.cuda.synchronize()

        times_ms: list[float] = []
        for _ in range(iters):
            l2_buf.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            _ = fn()
            e.record()
            torch.cuda.synchronize()
            times_ms.append(float(s.elapsed_time(e)))

    times_ms.sort()
    return {
        "median_ms": round(statistics.median(times_ms), 4),
        "p10_ms": round(times_ms[max(0, int(0.10 * len(times_ms)))], 4),
        "p90_ms": round(times_ms[min(len(times_ms) - 1, int(0.90 * len(times_ms)))], 4),
    }


def _time_l2_flushed_cudagraph(fn, l2_buf: torch.Tensor, warmup: int = 5, iters: int = 40) -> dict[str, float] | None:
    """Measure pure silicon latency inside a CUDA Graph with 64 MB L2 flush before every replay."""
    try:
        with torch.no_grad():
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(warmup):
                    _ = fn()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _ = fn()
            torch.cuda.synchronize()

            times_ms: list[float] = []
            for _ in range(iters):
                l2_buf.zero_()
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                g.replay()
                e.record()
                torch.cuda.synchronize()
                times_ms.append(float(s.elapsed_time(e)))

        times_ms.sort()
        return {
            "median_ms": round(statistics.median(times_ms), 4),
            "p10_ms": round(times_ms[max(0, int(0.10 * len(times_ms)))], 4),
            "p90_ms": round(times_ms[min(len(times_ms) - 1, int(0.90 * len(times_ms)))], 4),
        }
    except Exception:
        return None


def _geomean(vals: list[float]) -> float:
    pos = [v for v in vals if v > 0.0]
    return math.exp(sum(math.log(v) for v in pos) / len(pos)) if pos else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark EXAFORGE INT4 vs Production Libraries")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "production_int4_comparison.json")
    parser.add_argument("--kernel-path", type=Path, default=EXAFORGE_INT4_PATH)
    parser.add_argument("--force-hardware", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required.", file=sys.stderr)
        return 2

    data_dir = args.data_dir.resolve()
    hw = measure_hardware_profile(cache_path=data_dir / "hardware_profile.json", force=args.force_hardware)
    exaforge_fn = _load_exaforge_int4(args.kernel_path.resolve())
    task = TASKS["fused_int4_dequant_gemv"]

    # Detect available production INT4 libraries cleanly
    lib_versions: dict[str, str | None] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "torchao": None,
        "bitsandbytes": None,
    }
    has_torchao = False
    try:
        import torchao
        from torchao.quantization import Int4WeightOnlyConfig, quantize_
        lib_versions["torchao"] = getattr(torchao, "__version__", "installed")
        has_torchao = True
    except Exception as exc:
        lib_versions["torchao_error"] = repr(exc)

    has_bnb = False
    try:
        import bitsandbytes as bnb
        lib_versions["bitsandbytes"] = getattr(bnb, "__version__", "installed")
        has_bnb = True
    except Exception as exc:
        lib_versions["bitsandbytes_error"] = repr(exc)

    # 64 MB L2 cache flush buffer + stabilize laptop GPU P0 GDDR7 & SM boost clocks
    l2_buf = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device="cuda")
    warm_a = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
    for _ in range(40):
        _ = warm_a @ warm_a
        l2_buf.zero_()
    torch.cuda.synchronize()
    del warm_a

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    compiled_ref = torch.compile(task.reference_fn, mode="default")

    print("=" * 104)
    print(f"PRODUCTION INT4 BENCHMARK | {hw.device_name} (sm_{hw.compute_capability.replace('.', '')}) | Empirical BW={hw.measured_bw_gb_s:.2f} GB/s")
    print(f"Libraries: torch={lib_versions['torch']} | torchao={lib_versions['torchao']} | bitsandbytes={lib_versions['bitsandbytes']}")
    print("Protocol:  CUDA Events + 64 MB L2 cache flush every iter | 10 warmup + 40 timed iters | TF32 ON")
    print("=" * 104)

    shape_rows: list[dict[str, Any]] = []
    for idx, shape in enumerate(SHAPES):
        M, N, K, G = shape["M"], shape["N"], shape["K"], shape["G"]
        int4_bytes = task.analytical_bytes(shape)
        fp16_bytes = (M * K + N * K + M * N) * 2
        phys_floor_ms = round((int4_bytes / (hw.measured_bw_gb_s * 1e9)) * 1000.0, 4)

        x, qw, sc, zp, gs = task.make_inputs(shape, "normal", seed=3000 + idx)

        # Verify EXAFORGE exact FP32 oracle accuracy (TF32 OFF)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.no_grad():
            ref_out = task.reference_fn(x, qw, sc, zp, gs)
            exa_out = exaforge_fn(x, qw, sc, zp, gs)
            torch.cuda.synchronize()
            max_abs = float((exa_out.float() - ref_out.float()).abs().max().item())
            acc_ok = bool(torch.allclose(exa_out.float(), ref_out.float(), atol=task.atol, rtol=task.rtol))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if not acc_ok:
            raise RuntimeError(f"EXAFORGE accuracy check failed on {shape}: max_abs={max_abs}")

        backends: dict[str, dict[str, Any]] = {}

        def _record(name: str, stats: dict[str, float], nbytes: int, note: str = "") -> None:
            med = stats["median_ms"]
            bw = round((nbytes / (max(med, 1e-9) / 1000.0)) / 1e9, 2)
            rf = round(min(100.0, (bw / hw.measured_bw_gb_s) * 100.0), 2)
            backends[name] = {
                "available": True,
                "median_ms": med,
                "p10_ms": stats["p10_ms"],
                "p90_ms": stats["p90_ms"],
                "effective_bw_gb_s": bw,
                "roofline_pct": rf,
                "note": note,
            }

        # 1. EXAFORGE CUDA PTX MMA (`g025_i3`)
        _record(
            "exaforge_int4_g025",
            _time_l2_flushed(lambda: exaforge_fn(x, qw, sc, zp, gs), l2_buf),
            int4_bytes,
            note="EXAFORGE CUDA C++/PTX mma.sync.m16n8k16 (FP16 in/out, group=128)",
        )

        # 2. PyTorch native aten::_weight_int4pack_mm (raw tinygemm INT4 Tensor Core kernel)
        try:
            x_bf16 = x.to(torch.bfloat16).contiguous()
            w_pack = torch.ops.aten._convert_weight_to_int4pack(qw.contiguous(), 2)
            sz_bf16 = torch.stack((sc.t().contiguous(), zp.t().contiguous()), dim=-1).to(torch.bfloat16).contiguous()
            _record(
                "aten_tinygemm_int4",
                _time_l2_flushed(lambda: torch.ops.aten._weight_int4pack_mm(x_bf16, w_pack, G, sz_bf16), l2_buf),
                int4_bytes,
                note="PyTorch native aten::_weight_int4pack_mm (tinygemm BF16, zero wrapper overhead)",
            )
        except Exception as exc:
            backends["aten_tinygemm_int4"] = {"available": False, "error": repr(exc)}

        # 3. torchao Int4WeightOnlyConfig (tile_packed_to_4d, eager & compiled)
        if has_torchao:
            try:
                x_bf16 = x.to(torch.bfloat16).contiguous()
                ao_lin = nn.Sequential(nn.Linear(K, N, bias=False, dtype=torch.bfloat16, device="cuda")).eval()
                quantize_(ao_lin, Int4WeightOnlyConfig(group_size=G, int4_packing_format="tile_packed_to_4d"))
                _record(
                    "torchao_int4_eager",
                    _time_l2_flushed(lambda: ao_lin(x_bf16), l2_buf),
                    int4_bytes,
                    note="torchao Int4WeightOnlyConfig(tile_packed_to_4d, group=128, BF16)",
                )
                ao_comp = torch.compile(ao_lin, mode="default")
                _record(
                    "torchao_int4_compile",
                    _time_l2_flushed(lambda: ao_comp(x_bf16), l2_buf),
                    int4_bytes,
                    note="torch.compile(torchao Int4WeightOnlyConfig(tile_packed_to_4d))",
                )
            except Exception as exc:
                backends["torchao_int4_eager"] = {"available": False, "error": repr(exc)}
                backends["torchao_int4_compile"] = {"available": False, "error": repr(exc)}
        else:
            backends["torchao_int4_eager"] = {"available": False, "error": "torchao not installed"}
            backends["torchao_int4_compile"] = {"available": False, "error": "torchao not installed"}

        # 4. bitsandbytes Linear4bit (NF4 & FP4)
        if has_bnb:
            for qtype in ("nf4", "fp4"):
                key = f"bitsandbytes_{qtype}"
                try:
                    bnb_lin = bnb.nn.Linear4bit(
                        K, N, bias=False, compute_dtype=torch.float16, quant_type=qtype
                    ).to("cuda").eval()
                    _record(
                        key,
                        _time_l2_flushed(lambda: bnb_lin(x), l2_buf),
                        int4_bytes,
                        note=f"bitsandbytes Linear4bit(quant_type={qtype}, compute_dtype=fp16)",
                    )
                except Exception as exc:
                    backends[key] = {"available": False, "error": repr(exc)}
        else:
            backends["bitsandbytes_nf4"] = {"available": False, "error": "bitsandbytes not installed"}
            backends["bitsandbytes_fp4"] = {"available": False, "error": "bitsandbytes not installed"}

        # 5. cuBLAS FP16 F.linear (4x heavier uncompressed FP16 baseline)
        w_fp16 = torch.randn((N, K), dtype=torch.float16, device="cuda") * 0.02
        _record(
            "cublas_fp16_linear",
            _time_l2_flushed(lambda: F.linear(x, w_fp16), l2_buf),
            fp16_bytes,
            note="NVIDIA cuBLAS FP16 F.linear (uncompressed 16-bit weights, 4x heavier DRAM)",
        )

        # 6. torch.compile INT4 unpack+matmul reference baseline
        _record(
            "torch_compile_int4_ref",
            _time_l2_flushed(lambda: compiled_ref(x, qw, sc, zp, gs), l2_buf),
            int4_bytes,
            note="torch.compile(mode='default') on PyTorch INT4 reference (TF32 ON)",
        )

        exa_ms = backends["exaforge_int4_g025"]["median_ms"]
        speedups = {
            name: round(b["median_ms"] / max(exa_ms, 1e-9), 3)
            for name, b in backends.items()
            if name != "exaforge_int4_g025" and b.get("available")
        }

        row = {
            "shape": shape,
            "int4_bytes": int4_bytes,
            "fp16_bytes": fp16_bytes,
            "theoretical_gddr7_floor_ms": phys_floor_ms,
            "exaforge_accuracy_passed": acc_ok,
            "exaforge_max_abs_err": round(max_abs, 6),
            "exaforge_pct_of_physical_limit": backends["exaforge_int4_g025"]["roofline_pct"],
            "backends": backends,
            "exaforge_speedup_vs": speedups,
        }
        shape_rows.append(row)

        def _fmt(k: str) -> str:
            b = backends.get(k, {})
            if not b.get("available"):
                return "N/A"
            sp = speedups.get(k, 1.0)
            return f"{b['median_ms']:.4f}ms ({sp:.2f}x)"

        print(
            f"M={M} N={N:5d} K={K} | PhysFloor={phys_floor_ms:.4f}ms | "
            f"EXAFORGE={exa_ms:.4f}ms ({backends['exaforge_int4_g025']['effective_bw_gb_s']:.1f}GB/s, {backends['exaforge_int4_g025']['roofline_pct']:.1f}%RF) | "
            f"tinygemm={_fmt('aten_tinygemm_int4')} | torchao={_fmt('torchao_int4_compile')} | "
            f"bnb_nf4={_fmt('bitsandbytes_nf4')} | cuBLAS_FP16={_fmt('cublas_fp16_linear')} | compile={_fmt('torch_compile_int4_ref')}",
            flush=True,
        )

    # Aggregate geomean speedups across all 4 shapes
    all_keys = [
        "aten_tinygemm_int4",
        "torchao_int4_eager",
        "torchao_int4_compile",
        "bitsandbytes_nf4",
        "bitsandbytes_fp4",
        "cublas_fp16_linear",
        "torch_compile_int4_ref",
    ]
    summary_speedups: dict[str, float] = {}
    for k in all_keys:
        vals = [r["exaforge_speedup_vs"][k] for r in shape_rows if k in r["exaforge_speedup_vs"]]
        if vals:
            summary_speedups[k] = round(_geomean(vals), 3)

    mean_exa_bw = round(statistics.mean([r["backends"]["exaforge_int4_g025"]["effective_bw_gb_s"] for r in shape_rows]), 2)
    mean_exa_rf = round(statistics.mean([r["backends"]["exaforge_int4_g025"]["roofline_pct"] for r in shape_rows]), 2)

    report = {
        "schema_version": "exaforge_production_int4_comparison_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            **lib_versions,
        },
        "hardware_profile": hw.to_dict(),
        "protocol": {
            "l2_flush_mb": 64,
            "warmup_iters": 10,
            "timed_iters": 40,
            "tf32_enabled_in_timing": True,
            "exaforge_oracle": "exact_fp32_tf32_off",
        },
        "summary": {
            "exaforge_mean_bw_gb_s": mean_exa_bw,
            "exaforge_mean_roofline_pct": mean_exa_rf,
            "geomean_exaforge_speedup_vs": summary_speedups,
        },
        "shapes": shape_rows,
    }

    out_path = args.output.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 104)
    print(f"EXAFORGE INT4 MEAN: {mean_exa_bw:.1f} GB/s ({mean_exa_rf:.1f}% of physical {hw.measured_bw_gb_s:.1f} GB/s GDDR7 limit)")
    print("GEOMEAN SPEEDUP OF EXAFORGE vs PRODUCTION BASELINES:")
    for k, v in summary_speedups.items():
        print(f"  vs {k:<24s}: {v:.2f}x")
    print(f"Saved audited comparison to: {out_path}")
    print("=" * 104)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
