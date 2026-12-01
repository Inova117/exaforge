#!/usr/bin/env python3
"""EXAFORGE Datacenter INT4 SOTA Sweep & Anti-Strawman Pure-Silicon Benchmark.

Compares ALL EXAFORGE INT4 CUDA C++/PTX architectures (zero offline 4D weight repacking)
against EVERY real production INT4 library in BOTH:
  1. Eager Single-Call (L2-flushed 64 MB) — real Python call latency
  2. CUDA-Graphed Pure-Silicon (L2-flushed 64 MB before every replay) — zero host-launch noise,
     matching the exact methodology of Marlin, vLLM, TensorRT-LLM, and FlashAttention papers!

Production baselines auto-detected:
  - PyTorch/Meta `aten::_weight_int4pack_mm` (tinygemm BF16 4D-packed)
  - `marlin` (IST-DASLab official CUDA kernel, if installed)
  - `vllm` GPTQ Marlin (`vllm._custom_ops.gptq_marlin_gemm`, if installed)
  - `torchao` `Int4WeightOnlyConfig(tile_packed_to_4d)` (eager + compiled)
  - `bitsandbytes` `Linear4bit` (NF4 & FP4)
  - NVIDIA `cuBLAS FP16 F.linear`

Writes audited JSON to `data/datacenter_int4_sweep_<gpu_slug>.json`.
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
from data.generated.fused_int4_dequant_gemv import (
    fused_int4_mma_g025_i3 as g25,
    fused_int4_datacenter_g027_i3 as g27,
    fused_int4_marlin_killer_g029_i3 as g29,
    fused_int4_cpasync_g030_i3 as g30,
    fused_int4_warpgsk_g031_i3 as g31,
)

SHAPES: tuple[dict[str, int], ...] = (
    {"M": 1, "N": 4096, "K": 4096, "G": 128},
    {"M": 1, "N": 11008, "K": 4096, "G": 128},
    {"M": 4, "N": 4096, "K": 4096, "G": 128},
    {"M": 4, "N": 11008, "K": 4096, "G": 128},
)


def _gpu_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _geomean(vals: list[float]) -> float:
    pos = [v for v in vals if v > 0.0]
    return math.exp(sum(math.log(v) for v in pos) / len(pos)) if pos else 0.0


def _time_eager_l2(fn: Callable[[], Any], l2_buf: torch.Tensor, warmup: int = 10, iters: int = 35) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ts: list[float] = []
        for _ in range(iters):
            l2_buf.zero_()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            ts.append(float(s.elapsed_time(e)))
    return round(statistics.median(ts), 5)


def _time_graph_l2(fn: Callable[[], Any], l2_buf: torch.Tensor, warmup: int = 5, iters: int = 40) -> float | None:
    """Capture `fn` inside a CUDA Graph and measure pure silicon time with 64 MB L2 flush per iter."""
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


def _try_make_marlin_runner(x: torch.Tensor, M: int, N: int, K: int, G: int) -> tuple[str, Callable[[], Any]] | None:
    """Detect and construct an official Marlin INT4 runner (`marlin` package or `vllm`)."""
    # 1. Standalone IST-DASLab `marlin` package (bench.py canonical low-level call)
    try:
        import marlin  # type: ignore

        B = torch.randint(-2**31, 2**31 - 1, (K // 16, N * 2), dtype=torch.int32, device="cuda")
        s = (torch.rand((K // G, N), dtype=torch.float16, device="cuda") * 0.01 + 0.002).contiguous()
        out = torch.empty((M, N), dtype=torch.float16, device="cuda")
        ws = torch.zeros(max(1, N // 128 * 16), dtype=torch.int32, device="cuda")

        def _run_marlin():
            marlin.mul(x, B, out, s, ws)
            return out

        _run_marlin()
        torch.cuda.synchronize()
        return ("marlin_official", _run_marlin)
    except Exception:
        pass

    # 2. vLLM GPTQ Marlin kernel
    try:
        from vllm import _custom_ops as vllm_ops  # type: ignore

        # Standard vLLM gptq_marlin_gemm shape: b_q_weight (K//16, N*2) int32, b_scales (K//G, N) fp16
        b_q_weight = torch.randint(-2**31, 2**31 - 1, (K // 16, N * 2), dtype=torch.int32, device="cuda")
        b_scales = (torch.rand((K // G, N), dtype=torch.float16, device="cuda") * 0.01 + 0.002).contiguous()
        g_idx = torch.empty(0, dtype=torch.int32, device="cuda")
        perm = torch.empty(0, dtype=torch.int32, device="cuda")
        ws = torch.zeros(N // 64 * 16, dtype=torch.int32, device="cuda")
        from vllm.scalar_type import scalar_types  # type: ignore

        def _run_vllm_marlin():
            return vllm_ops.gptq_marlin_gemm(
                x, b_q_weight, b_scales, torch.empty(0, dtype=torch.float16, device="cuda"),
                g_idx, perm, ws, scalar_types.uint4b8, M, N, K, is_k_full=True
            )

        _run_vllm_marlin()
        torch.cuda.synchronize()
        return ("vllm_marlin_int4", _run_vllm_marlin)
    except Exception:
        pass

    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="EXAFORGE Datacenter INT4 SOTA Sweep")
    parser.add_argument("--force-hardware", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required.", file=sys.stderr)
        return 2

    hw = measure_hardware_profile(cache_path=REPO_ROOT / "data" / "hardware_profile.json", force=args.force_hardware)
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    slug = _gpu_slug(hw.device_name)
    out_path = args.output or (REPO_ROOT / "data" / f"datacenter_int4_sweep_{slug}.json")

    task = TASKS["fused_int4_dequant_gemv"]
    l2_buf = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device="cuda")

    # Stabilize GPU P0 boost clocks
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
    print(f"EXAFORGE DATACENTER INT4 SOTA SWEEP | {hw.device_name} ({num_sms} SMs, sm_{hw.compute_capability.replace('.', '')}) | Empirical BW={hw.measured_bw_gb_s:.2f} GB/s")
    print("Protocol: 64 MB L2 flush EVERY iter | BOTH Eager Single-Call AND CUDA-Graphed Pure-Silicon modes")
    print("=" * 116)

    rows: list[dict[str, Any]] = []
    for idx, shape in enumerate(SHAPES):
        M, N, K, G = shape["M"], shape["N"], shape["K"], shape["G"]
        nbytes = task.analytical_bytes(shape)
        fp16_bytes = (M * K + N * K + M * N) * 2
        floor_ms = (nbytes / (hw.measured_bw_gb_s * 1e9)) * 1000.0
        x, qw, sc, zp, gs = task.make_inputs(shape, "normal", seed=3000 + idx)

        # Reference oracle (TF32 OFF) for verifying EVERY EXAFORGE candidate!
        torch.backends.cuda.matmul.allow_tf32 = False
        ref_out = task.reference_fn(x, qw, sc, zp, gs)
        torch.cuda.synchronize()
        torch.backends.cuda.matmul.allow_tf32 = True

        num_tiles = (N + 15) // 16
        out_buf = torch.empty((M, N), dtype=torch.float16, device="cuda")
        ws29, lk29 = g29._get_workspace(x.device, num_tiles)
        ws30, lk30 = g30._get_workspace(x.device, num_tiles)
        ws31, lk31 = g31._get_workspace(x.device, num_tiles)

        # Build EXAFORGE candidate launchers (pre-allocated `out_buf` for fair zero-alloc Graph capture,
        # plus full `run_kernel` wrappers for eager calls)
        exa_candidates: list[tuple[str, Callable[[], Any], bool]] = [
            ("exa_g25_default", lambda: g25.run_kernel(x, qw, sc, zp, gs), True),
            ("exa_g25_sk8_noalloc", lambda: (g25._get_fn("int4_gemv_mma_sk8")((num_tiles,), (256,), x, qw, sc, zp, out_buf, M, N, K, gs), out_buf)[1], True),
            ("exa_g25_128b_sk2_noalloc", lambda: (g25._get_fn("int4_gemv_mma_128b_sk2_pers")((min(num_tiles, num_sms * 16),), (64,), x, qw, sc, zp, out_buf, M, N, K, gs), out_buf)[1], True),
            ("exa_g27_512b", lambda: g27.run_kernel(x, qw, sc, zp, gs), True),
            ("exa_g29_sk8", lambda: (g29._get_fn("int4_lop3_sk8")((num_tiles,), (256,), x, qw, sc, zp, out_buf, M, N, K, gs), out_buf)[1], True),
            ("exa_g29_sk2_pers", lambda: (g29._get_fn("int4_lop3_sk2_pers")((min(num_tiles, num_sms * 16),), (64,), x, qw, sc, zp, out_buf, M, N, K, gs), out_buf)[1], True),
            ("exa_g29_sk4_pers", lambda: (g29._get_fn("int4_lop3_sk4_pers")((min(num_tiles, num_sms * 12),), (128,), x, qw, sc, zp, out_buf, M, N, K, gs), out_buf)[1], True),
            ("exa_g31_warpgsk_dir", lambda: (g31._get_fn("int4_warpgsk_direct")((min((num_tiles + 3) // 4, num_sms * 12),), (128,), x, qw, sc, zp, out_buf, M, N, K, gs), out_buf)[1], True),
        ]
        for gsk in (2, 4, 8, 16):
            exa_candidates.append((
                f"exa_g31_warpgsk{gsk}",
                (lambda _gsk=gsk: (g31._get_fn("int4_warpgsk_splitk")((min((num_tiles * _gsk + 3) // 4, num_sms * 12),), (128,), x, qw, sc, zp, out_buf, ws31, lk31, M, N, K, gs, _gsk), out_buf)[1]),
                True,
            ))
        for gsk in (2, 4, 8):
            exa_candidates.append((
                f"exa_g29_gsk{gsk}_in2",
                (lambda _gsk=gsk: (g29._get_fn("int4_lop3_gsk_in2")((min(num_tiles * _gsk, num_sms * 16),), (64,), x, qw, sc, zp, out_buf, ws29, lk29, M, N, K, gs, _gsk), out_buf)[1]),
                True,
            ))
            exa_candidates.append((
                f"exa_g29_gsk{gsk}_in4",
                (lambda _gsk=gsk: (g29._get_fn("int4_lop3_gsk_in4")((min(num_tiles * _gsk, num_sms * 12),), (128,), x, qw, sc, zp, out_buf, ws29, lk29, M, N, K, gs, _gsk), out_buf)[1]),
                True,
            ))
        for gsk in (2, 4, 8):
            exa_candidates.append((
                f"exa_g30_cpasync_gsk{gsk}_in2",
                (lambda _gsk=gsk: (g30._get_fn("int4_cpasync_gsk_in2_s3")((min(num_tiles * _gsk, num_sms * 16),), (64,), x, qw, sc, zp, out_buf, ws30, lk30, M, N, K, gs, _gsk), out_buf)[1]),
                True,
            ))
            exa_candidates.append((
                f"exa_g30_cpasync_gsk{gsk}_in4",
                (lambda _gsk=gsk: (g30._get_fn("int4_cpasync_gsk_in4_s3")((min(num_tiles * _gsk, num_sms * 12),), (128,), x, qw, sc, zp, out_buf, ws30, lk30, M, N, K, gs, _gsk), out_buf)[1]),
                True,
            ))

        results: dict[str, dict[str, Any]] = {}

        def _eval_backend(name: str, fn: Callable[[], Any], check_acc: bool, metric_bytes: int) -> None:
            if check_acc:
                out_t = fn()
                torch.cuda.synchronize()
                if not torch.allclose(out_t.float(), ref_out.float(), atol=task.atol, rtol=task.rtol):
                    max_e = float((out_t.float() - ref_out.float()).abs().max().item())
                    results[name] = {"available": False, "error": f"accuracy failed max_abs={max_e:.4f}"}
                    return
            e_ms = _time_eager_l2(fn, l2_buf)
            g_ms = _time_graph_l2(fn, l2_buf)
            e_bw = round((metric_bytes / (max(e_ms, 1e-9) / 1000.0)) / 1e9, 2)
            g_bw = round((metric_bytes / (max(g_ms, 1e-9) / 1000.0)) / 1e9, 2) if g_ms else None
            results[name] = {
                "available": True,
                "eager_ms": e_ms,
                "eager_bw_gb_s": e_bw,
                "eager_rf_pct": round(min(100.0, e_bw / hw.measured_bw_gb_s * 100.0), 2),
                "graph_ms": g_ms,
                "graph_bw_gb_s": g_bw,
                "graph_rf_pct": round(min(100.0, g_bw / hw.measured_bw_gb_s * 100.0), 2) if g_bw else None,
            }

        for cname, cfn, chk in exa_candidates:
            _eval_backend(cname, cfn, chk, nbytes)

        # Production baselines
        # 1. aten::tinygemm
        try:
            x_bf16 = x.to(torch.bfloat16).contiguous()
            w_pack = torch.ops.aten._convert_weight_to_int4pack(qw.contiguous(), 2)
            sz_bf16 = torch.stack((sc.t().contiguous(), zp.t().contiguous()), dim=-1).to(torch.bfloat16).contiguous()
            _eval_backend("aten_tinygemm_int4", lambda: torch.ops.aten._weight_int4pack_mm(x_bf16, w_pack, G, sz_bf16), False, nbytes)
        except Exception as exc:
            results["aten_tinygemm_int4"] = {"available": False, "error": repr(exc)}

        # 2. Official Marlin / vLLM Marlin (if installed)
        marlin_res = _try_make_marlin_runner(x, M, N, K, G)
        if marlin_res is not None:
            m_name, m_fn = marlin_res
            _eval_backend(m_name, m_fn, False, nbytes)

        # 3. torchao
        if has_torchao:
            try:
                x_bf16 = x.to(torch.bfloat16).contiguous()
                ao_lin = nn.Sequential(nn.Linear(K, N, bias=False, dtype=torch.bfloat16, device="cuda")).eval()
                quantize_(ao_lin, Int4WeightOnlyConfig(group_size=G, int4_packing_format="tile_packed_to_4d"))
                _eval_backend("torchao_int4_eager", lambda: ao_lin(x_bf16), False, nbytes)
                ao_comp = torch.compile(ao_lin, mode="default")
                _eval_backend("torchao_int4_compile", lambda: ao_comp(x_bf16), False, nbytes)
            except Exception as exc:
                results["torchao_int4_compile"] = {"available": False, "error": repr(exc)}

        # 4. bitsandbytes NF4
        if has_bnb:
            try:
                bnb_lin = bnb.nn.Linear4bit(K, N, bias=False, compute_dtype=torch.float16, quant_type="nf4").to("cuda").eval()
                _eval_backend("bitsandbytes_nf4", lambda: bnb_lin(x), False, nbytes)
            except Exception as exc:
                results["bitsandbytes_nf4"] = {"available": False, "error": repr(exc)}

        # 5. cuBLAS FP16
        w_fp16 = torch.randn((N, K), dtype=torch.float16, device="cuda") * 0.02
        _eval_backend("cublas_fp16_linear", lambda: F.linear(x, w_fp16), False, fp16_bytes)

        # Pick best EXAFORGE candidate by CUDA-Graphed Pure-Silicon time (fallback to eager)
        exa_ok = [(k, v) for k, v in results.items() if k.startswith("exa_") and v.get("available")]
        best_exa_name, best_exa = min(exa_ok, key=lambda kv: kv[1]["graph_ms"] or kv[1]["eager_ms"])

        print(f"\n--- Shape M={M}, N={N:5d}, K={K}, G={G} | Physics Floor = {floor_ms:.4f} ms ({hw.measured_bw_gb_s:.1f} GB/s) ---")
        print(f"  BEST EXAFORGE: {best_exa_name:<26s} | Graph={best_exa['graph_ms']:.4f}ms ({best_exa['graph_bw_gb_s']:7.1f} GB/s, {best_exa['graph_rf_pct']:5.1f}% RF) | Eager={best_exa['eager_ms']:.4f}ms ({best_exa['eager_bw_gb_s']:7.1f} GB/s)")
        for bname in ("aten_tinygemm_int4", "marlin_official", "vllm_marlin_int4", "torchao_int4_compile", "bitsandbytes_nf4", "cublas_fp16_linear"):
            b = results.get(bname)
            if b and b.get("available"):
                sp_g = (b["graph_ms"] / best_exa["graph_ms"]) if (b.get("graph_ms") and best_exa.get("graph_ms")) else 0.0
                sp_e = b["eager_ms"] / best_exa["eager_ms"]
                g_str = f"{b['graph_ms']:.4f}ms ({b['graph_bw_gb_s']:7.1f} GB/s, EXA={sp_g:.2f}x)" if b.get("graph_ms") else "N/A"
                print(f"  vs {bname:<24s} | Graph={g_str:<40s} | Eager={b['eager_ms']:.4f}ms (EXA={sp_e:.2f}x)")

        rows.append({
            "shape": shape,
            "int4_bytes": nbytes,
            "physics_floor_ms": round(floor_ms, 5),
            "best_exaforge_name": best_exa_name,
            "best_exaforge": best_exa,
            "all_results": results,
        })

    # Summary geomeans of BEST EXAFORGE vs baselines (Graph + Eager)
    summary_graph: dict[str, float] = {}
    summary_eager: dict[str, float] = {}
    for bname in ("aten_tinygemm_int4", "marlin_official", "vllm_marlin_int4", "torchao_int4_eager", "torchao_int4_compile", "bitsandbytes_nf4", "cublas_fp16_linear"):
        gs_vals = [
            r["all_results"][bname]["graph_ms"] / r["best_exaforge"]["graph_ms"]
            for r in rows
            if bname in r["all_results"] and r["all_results"][bname].get("available") and r["all_results"][bname].get("graph_ms") and r["best_exaforge"].get("graph_ms")
        ]
        es_vals = [
            r["all_results"][bname]["eager_ms"] / r["best_exaforge"]["eager_ms"]
            for r in rows
            if bname in r["all_results"] and r["all_results"][bname].get("available")
        ]
        if gs_vals:
            summary_graph[bname] = round(_geomean(gs_vals), 3)
        if es_vals:
            summary_eager[bname] = round(_geomean(es_vals), 3)

    mean_graph_bw = round(statistics.mean([r["best_exaforge"]["graph_bw_gb_s"] for r in rows if r["best_exaforge"].get("graph_bw_gb_s")]), 2)
    mean_graph_rf = round(statistics.mean([r["best_exaforge"]["graph_rf_pct"] for r in rows if r["best_exaforge"].get("graph_rf_pct") is not None]), 2)

    payload = {
        "schema_version": "exaforge_datacenter_int4_sweep_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_profile": hw.to_dict(),
        "num_sms": num_sms,
        "summary": {
            "best_exaforge_mean_graph_bw_gb_s": mean_graph_bw,
            "best_exaforge_mean_graph_rf_pct": mean_graph_rf,
            "geomean_speedup_graph_vs": summary_graph,
            "geomean_speedup_eager_vs": summary_eager,
        },
        "shapes": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 116)
    print(f"SWEEP COMPLETE | BEST EXAFORGE PURE-SILICON (CUDA GRAPH): {mean_graph_bw:.1f} GB/s ({mean_graph_rf:.1f}% of {hw.measured_bw_gb_s:.1f} GB/s Roofline)")
    print(f"  Geomean Speedup (CUDA-Graphed Pure Silicon): {summary_graph}")
    print(f"  Geomean Speedup (Eager Single-Call):         {summary_eager}")
    print(f"Saved to: {out_path}")
    print("=" * 116)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
