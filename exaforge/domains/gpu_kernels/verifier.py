"""Hermetic Anti-Cheat Subprocess Verifier (KernelBench-Verified Grade).

Every candidate kernel runs in an isolated child process with:
  - Strict timeout (CUDA illegal memory access or hang cannot crash the engine)
  - TF32 Tensor Cores enabled for fair baselines
  - Comparison against BOTH PyTorch Eager AND strongest torch.compile baseline
    (default `max-autotune-best`: times both `max-autotune` and `max-autotune-no-cudagraphs`
    per shape and uses `min(...)` so CUDAGraph input-copy overhead can never weaken the baseline)
  - Multi-distribution numerical stress tests (normal, uniform_shifted, extreme)
  - Hidden dynamic / prime / non-power-of-2 shapes (anti-hardcoding)
  - Explicit 64MB GPU L2 cache flush before EVERY CUDA-Event timed iteration
  - Empirical Hardware Roofline % and concrete silicon-physics diagnostics
"""

from __future__ import annotations

import importlib.util
import json
import random
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

from exaforge.core.evaluator import DomainEvaluator
from exaforge.core.types import EvalResult, HardwareProfile
from exaforge.domains.gpu_kernels.benchmarks import TASKS, KernelTaskSpec
from exaforge.domains.gpu_kernels.hardware import measure_hardware_profile

VALID_COMPILE_MODES = ("max-autotune-best", "max-autotune", "max-autotune-no-cudagraphs", "default")


def _mark_cudagraph_step() -> None:
    import torch

    compiler_mod = getattr(torch, "compiler", None)
    if compiler_mod is not None and hasattr(compiler_mod, "cudagraph_mark_step_begin"):
        compiler_mod.cudagraph_mark_step_begin()


def _bootstrap_median_ci95(
    samples: list[float], n_boot: int = 1000, seed: int = 2026
) -> tuple[float, float]:
    if not samples:
        return 0.0, 0.0
    if len(samples) == 1:
        v = round(samples[0], 5)
        return v, v
    rng = random.Random(seed)
    n = len(samples)
    meds = sorted(statistics.median(rng.choices(samples, k=n)) for _ in range(n_boot))
    lo = meds[int(0.025 * (n_boot - 1))]
    hi = meds[int(0.975 * (n_boot - 1))]
    return round(lo, 5), round(hi, 5)


def _compile_fallback_chain(requested_mode: str) -> tuple[str, ...]:
    if requested_mode == "max-autotune-best":
        return ("max-autotune", "max-autotune-no-cudagraphs", "default")
    if requested_mode == "max-autotune":
        return ("max-autotune", "max-autotune-no-cudagraphs", "default")
    if requested_mode == "max-autotune-no-cudagraphs":
        return ("max-autotune-no-cudagraphs", "default")
    if requested_mode == "default":
        return ("default",)
    raise ValueError(f"Unsupported compile_mode={requested_mode!r}; expected one of {VALID_COMPILE_MODES}")


def _compile_reference_candidates(
    reference_fn: Any,
    probe_inputs: tuple[Any, ...],
    requested_mode: str = "max-autotune-best",
) -> tuple[dict[str, Any], bool, str, dict[str, str]]:
    """Compile reference baseline(s) with explicit mode provenance (never silent downgrade).

    For `max-autotune-best`, compiles BOTH `max-autotune` and `max-autotune-no-cudagraphs` so
    per-shape timing always takes `min(...)` — eliminating CUDAGraph input-copy penalties on
    large memory-bound inputs while keeping CUDAGraph wins on small launch-bound shapes.
    """
    import torch

    errors: dict[str, str] = {}
    compiled_map: dict[str, Any] = {}

    if requested_mode == "max-autotune-best":
        for mode in ("max-autotune", "max-autotune-no-cudagraphs"):
            try:
                compiled = torch.compile(reference_fn, mode=mode)
                _mark_cudagraph_step()
                _ = compiled(*probe_inputs)
                torch.cuda.synchronize()
                compiled_map[mode] = compiled
            except Exception as exc:
                errors[mode] = f"{type(exc).__name__}: {exc}"
        if compiled_map:
            actual = (
                "max-autotune-best"
                if len(compiled_map) == 2
                else next(iter(compiled_map.keys()))
            )
            return compiled_map, True, actual, errors
        # Last-resort fallback to default if both max-autotune variants failed
        try:
            compiled = torch.compile(reference_fn, mode="default")
            _mark_cudagraph_step()
            _ = compiled(*probe_inputs)
            torch.cuda.synchronize()
            return {"default": compiled}, True, "default", errors
        except Exception as exc:
            errors["default"] = f"{type(exc).__name__}: {exc}"
            return {}, False, "eager_fallback", errors

    for mode in _compile_fallback_chain(requested_mode):
        try:
            compiled = torch.compile(reference_fn, mode=mode)
            _mark_cudagraph_step()
            _ = compiled(*probe_inputs)
            torch.cuda.synchronize()
            return {mode: compiled}, True, mode, errors
        except Exception as exc:
            errors[mode] = f"{type(exc).__name__}: {exc}"
    return {}, False, "eager_fallback", errors


def _load_candidate_fn(candidate_path: Path):
    spec = importlib.util.spec_from_file_location("exaforge_candidate", str(candidate_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {candidate_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "run_kernel"):
        raise AttributeError(
            f"Candidate {candidate_path} must expose a top-level function `run_kernel(*inputs)`."
        )
    return mod.run_kernel


def _check_outputs(task_id: str, out: Any, ref: Any, atol: float, rtol: float) -> tuple[bool, float, float, str]:
    import torch

    if task_id == "fused_moe_router_topk":
        if not (isinstance(out, (tuple, list)) and len(out) == 2):
            return False, float("inf"), float("inf"), "MoE kernel must return (weights, indices)"
        cand_w, cand_idx = out
        ref_w, ref_idx = ref
        if cand_w.shape != ref_w.shape or cand_idx.shape != ref_idx.shape:
            return (
                False,
                float("inf"),
                float("inf"),
                f"Shape mismatch: got ({cand_w.shape}, {cand_idx.shape}), expected ({ref_w.shape}, {ref_idx.shape})",
            )
        if not torch.isfinite(cand_w).all():
            return False, float("inf"), float("inf"), "Non-finite values (NaN/Inf) in routing weights"
        abs_diff = (cand_w.float() - ref_w.float()).abs()
        max_abs = float(abs_diff.max().item())
        max_rel = float((abs_diff / (ref_w.float().abs() + 1e-6)).max().item())
        # Verify sorted top-k indices match exact reference (ties broken deterministically by ramp)
        idx_mismatch = float((cand_idx.to(torch.int64) != ref_idx.to(torch.int64)).float().mean().item())
        ok = (
            torch.allclose(cand_w.float(), ref_w.float(), atol=atol, rtol=rtol)
            and idx_mismatch <= 0.002
        )
        msg = "" if ok else f"max_abs={max_abs:.4g}, max_rel={max_rel:.4g}, idx_mismatch={idx_mismatch:.4%}"
        return ok, max_abs, max_rel, msg

    if not isinstance(out, torch.Tensor):
        return False, float("inf"), float("inf"), f"Expected torch.Tensor, got {type(out).__name__}"
    if out.shape != ref.shape:
        return False, float("inf"), float("inf"), f"Shape mismatch: got {tuple(out.shape)}, expected {tuple(ref.shape)}"
    if not torch.isfinite(out).all():
        return False, float("inf"), float("inf"), "Non-finite values (NaN/Inf) detected in output"
    abs_diff = (out.float() - ref.float()).abs()
    max_abs = float(abs_diff.max().item())
    max_rel = float((abs_diff / (ref.float().abs() + 1e-5)).max().item())
    ok = bool(torch.allclose(out.float(), ref.float(), atol=atol, rtol=rtol))
    msg = "" if ok else f"max_abs={max_abs:.4g}, max_rel={max_rel:.4g} (tol atol={atol}, rtol={rtol})"
    return ok, max_abs, max_rel, msg


def _time_fn_l2_flush(fn, inputs, l2_flush_buf, warmup: int = 8, iters: int = 30) -> dict[str, Any]:
    import torch

    for _ in range(warmup):
        _mark_cudagraph_step()
        _ = fn(*inputs)
    torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(iters):
        # Explicitly evict L2 cache before every timed run
        l2_flush_buf.zero_()
        _mark_cudagraph_step()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        _ = fn(*inputs)
        end.record()
        torch.cuda.synchronize()
        times_ms.append(float(start.elapsed_time(end)))

    times_ms.sort()
    p10 = times_ms[max(0, int(0.10 * len(times_ms)))]
    p90 = times_ms[min(len(times_ms) - 1, int(0.90 * len(times_ms)))]
    ci_lo, ci_hi = _bootstrap_median_ci95(times_ms)
    return {
        "median_ms": round(statistics.median(times_ms), 4),
        "p10_ms": round(p10, 4),
        "p90_ms": round(p90, 4),
        "ci95_low_ms": ci_lo,
        "ci95_high_ms": ci_hi,
    }


def _classify_and_diagnose(
    task: KernelTaskSpec,
    shape: dict[str, int],
    median_ms: float,
    hw: HardwareProfile,
    speedup_vs_compile: float,
) -> tuple[float, float, float, str, str]:
    sec = max(median_ms / 1000.0, 1e-9)
    nbytes = task.analytical_bytes(shape)
    nflops = task.analytical_flops(shape)
    eff_bw = (nbytes / sec) / 1e9  # GB/s
    eff_tflops = (nflops / sec) / 1e12  # TFLOPs
    arith_intensity = nflops / max(nbytes, 1)

    if arith_intensity < hw.ridge_point_fp16:
        bottleneck = "memory_bound"
        roofline_pct = min(100.0, (eff_bw / max(hw.measured_bw_gb_s, 1e-6)) * 100.0)
        if median_ms < 0.04:
            bottleneck = "launch_bound"
            diag = (
                f"Launch-latency/small-grid bound ({median_ms:.4f}ms, {roofline_pct:.1f}% BW roofline). "
                "Use persistent CTAs, fuse more work per block, or tune num_warps/num_stages."
            )
        elif roofline_pct < 50.0:
            diag = (
                f"Severely memory-bound ({eff_bw:.1f}/{hw.measured_bw_gb_s:.1f} GB/s = {roofline_pct:.1f}% roofline). "
                "Check uncoalesced loads, redundant DRAM passes, register spills, or sub-optimal BLOCK_SIZE/num_warps."
            )
        elif roofline_pct < 80.0:
            diag = (
                f"Memory-bound ({eff_bw:.1f}/{hw.measured_bw_gb_s:.1f} GB/s = {roofline_pct:.1f}% roofline, "
                f"{speedup_vs_compile:.2f}x vs compile). Vectorize 128-bit loads, increase software pipelining "
                "(num_stages), reduce register pressure, or use warp-level reductions."
            )
        else:
            diag = (
                f"Near speed-of-light ({eff_bw:.1f}/{hw.measured_bw_gb_s:.1f} GB/s = {roofline_pct:.1f}% roofline, "
                f"{speedup_vs_compile:.2f}x vs compile). Remaining headroom requires PTX/inline asm, async TMA, or algorithmic fusion."
            )
    else:
        bottleneck = "compute_bound"
        roofline_pct = min(100.0, (eff_tflops / max(hw.measured_fp16_tflops, 1e-6)) * 100.0)
        diag = (
            f"Compute-bound ({eff_tflops:.2f}/{hw.measured_fp16_tflops:.2f} TFLOPs = {roofline_pct:.1f}% roofline). "
            "Maximize Tensor Core utilization (tl.dot), tune M/N/K tile shapes, and overlap loads with compute."
        )

    return round(eff_bw, 2), round(eff_tflops, 4), round(roofline_pct, 2), bottleneck, diag


def _run_worker(
    task_id: str,
    candidate_path: str | None,
    candidate_id: str,
    hw_path: str,
    compile_mode: str = "max-autotune-best",
) -> dict[str, Any]:
    """Executed inside an isolated subprocess."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    task = TASKS[task_id]
    hw = HardwareProfile.from_dict(json.loads(Path(hw_path).read_text(encoding="utf-8")))

    cand_fn = None
    if candidate_path is not None:
        cand_fn = _load_candidate_fn(Path(candidate_path))

    # 64 MB L2 cache flush buffer (exceeds RTX 5060 / A100 / H100 L2 caches)
    l2_buf = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device="cuda")

    # Prepare compiled baseline(s) with explicit requested & actual mode provenance
    probe_in = task.make_inputs(task.benchmark_shapes[0], "normal", 100)
    compiled_refs, compile_available, compile_mode_actual, compile_fallback_errors = (
        _compile_reference_candidates(task.reference_fn, probe_in, requested_mode=compile_mode)
    )

    max_abs_overall = 0.0
    max_rel_overall = 0.0

    # 1. Strict correctness gate across ALL benchmark + hidden dynamic shapes & distributions
    # Disable TF32 strictly during reference ground-truth computation so exact FP32 is the oracle,
    # then re-enable TF32 for maximum-speed PyTorch baselines during timing.
    if cand_fn is not None:
        all_check_shapes = list(task.benchmark_shapes) + list(task.hidden_shapes)
        dists = ("normal", "uniform_shifted", "extreme")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            for s_idx, shape in enumerate(all_check_shapes):
                for d_idx, dist in enumerate(dists):
                    inputs = task.make_inputs(shape, dist, seed=1000 + s_idx * 17 + d_idx)
                    ref_out = task.reference_fn(*inputs)
                    cand_out = cand_fn(*inputs)
                    torch.cuda.synchronize()
                    ok, ma, mr, msg = _check_outputs(task_id, cand_out, ref_out, task.atol, task.rtol)
                    max_abs_overall = max(max_abs_overall, ma)
                    max_rel_overall = max(max_rel_overall, mr)
                    if not ok:
                        return EvalResult(
                            task_id=task_id,
                            candidate_id=candidate_id,
                            passed=False,
                            score=0.0,
                            primary_metric=float("inf"),
                            baseline_eager_ms=0.0,
                            baseline_compile_ms=0.0,
                            speedup_vs_eager=0.0,
                            speedup_vs_compile=0.0,
                            roofline_pct=0.0,
                            effective_bw_gb_s=0.0,
                            effective_tflops=0.0,
                            max_abs_err=ma,
                            max_rel_err=mr,
                            niche_key="failed",
                            bottleneck="failed",
                            diagnostics=f"Correctness failed on shape={shape}, dist={dist}: {msg}",
                            error=f"Correctness failed on shape={shape}, dist={dist}: {msg}",
                            compile_mode=compile_mode_actual,
                        ).to_dict()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    # 2. Rigorous L2-flushed timing across all benchmark shapes
    shape_results: list[dict[str, Any]] = []
    eager_times: list[float] = []
    compile_times: list[float] = []
    cand_times: list[float] = []
    roofline_pcts: list[float] = []
    bws: list[float] = []
    tflops_list: list[float] = []
    last_bottleneck = "memory_bound"
    last_diag = ""

    for s_idx, shape in enumerate(task.benchmark_shapes):
        inputs = task.make_inputs(shape, "normal", seed=2000 + s_idx)
        t_eager = _time_fn_l2_flush(task.reference_fn, inputs, l2_buf)

        compile_candidates_ms: dict[str, float] = {}
        compile_mode_winner = "eager_fallback"
        if compile_available and compiled_refs:
            best_t_compile: dict[str, Any] | None = None
            for cmode, cfn in compiled_refs.items():
                try:
                    t_cm = _time_fn_l2_flush(cfn, inputs, l2_buf)
                    compile_candidates_ms[cmode] = t_cm["median_ms"]
                    if best_t_compile is None or t_cm["median_ms"] < best_t_compile["median_ms"]:
                        best_t_compile = t_cm
                        compile_mode_winner = cmode
                except Exception as exc:
                    compile_fallback_errors[f"{cmode}@shape{s_idx}"] = f"{type(exc).__name__}: {exc}"
            t_compile = best_t_compile if best_t_compile is not None else t_eager
        else:
            t_compile = t_eager

        if cand_fn is not None:
            t_cand = _time_fn_l2_flush(cand_fn, inputs, l2_buf)
            target_ms = t_cand["median_ms"]
        else:
            t_cand = t_compile
            target_ms = t_compile["median_ms"]

        sp_eager = round(t_eager["median_ms"] / max(target_ms, 1e-9), 3)
        sp_compile = round(t_compile["median_ms"] / max(target_ms, 1e-9), 3)
        bw, tf, rf_pct, bn, diag = _classify_and_diagnose(task, shape, target_ms, hw, sp_compile)

        eager_times.append(t_eager["median_ms"])
        compile_times.append(t_compile["median_ms"])
        cand_times.append(target_ms)
        roofline_pcts.append(rf_pct)
        bws.append(bw)
        tflops_list.append(tf)
        last_bottleneck = bn
        last_diag = diag

        shape_results.append(
            {
                "shape": shape,
                "eager_ms": t_eager["median_ms"],
                "compile_ms": t_compile["median_ms"],
                "compile_ci95_ms": [t_compile["ci95_low_ms"], t_compile["ci95_high_ms"]],
                "compile_available": compile_available,
                "compile_mode_requested": compile_mode,
                "compile_mode_actual": compile_mode_actual,
                "compile_mode_winner": compile_mode_winner,
                "compile_candidates_ms": compile_candidates_ms,
                "compile_fallback_errors": compile_fallback_errors,
                "candidate_ms": target_ms,
                "candidate_ci95_ms": [t_cand["ci95_low_ms"], t_cand["ci95_high_ms"]],
                "speedup_vs_eager": sp_eager,
                "speedup_vs_compile": sp_compile,
                "effective_bw_gb_s": bw,
                "effective_tflops": tf,
                "roofline_pct": rf_pct,
                "bottleneck": bn,
            }
        )

    # Geometric mean of speedups across shapes (standard KernelBench practice)
    geomean_eager = round(
        (statistics.geometric_mean([r["speedup_vs_eager"] for r in shape_results])), 4
    )
    geomean_compile = round(
        (statistics.geometric_mean([r["speedup_vs_compile"] for r in shape_results])), 4
    )
    mean_cand_ms = round(statistics.mean(cand_times), 4)
    mean_eager_ms = round(statistics.mean(eager_times), 4)
    mean_compile_ms = round(statistics.mean(compile_times), 4)
    mean_roofline = round(statistics.mean(roofline_pcts), 2)
    mean_bw = round(statistics.mean(bws), 2)
    mean_tf = round(statistics.mean(tflops_list), 4)

    # Compute MAP-Elites behavioral niche key (bottleneck x roofline tier x code size)
    rf_bucket = "rf_high" if mean_roofline >= 75 else ("rf_mid" if mean_roofline >= 45 else "rf_low")
    loc_bucket = "baseline"
    if candidate_path is not None:
        loc = len(Path(candidate_path).read_text(encoding="utf-8").splitlines())
        loc_bucket = "compact" if loc <= 80 else ("medium" if loc <= 160 else "complex")
    niche_key = f"{last_bottleneck}:{rf_bucket}:{loc_bucket}"

    return EvalResult(
        task_id=task_id,
        candidate_id=candidate_id,
        passed=True,
        score=geomean_compile,  # Primary score: geomean speedup vs strongest baseline (torch.compile)
        primary_metric=mean_cand_ms,
        baseline_eager_ms=mean_eager_ms,
        baseline_compile_ms=mean_compile_ms,
        speedup_vs_eager=geomean_eager,
        speedup_vs_compile=geomean_compile,
        roofline_pct=mean_roofline,
        effective_bw_gb_s=mean_bw,
        effective_tflops=mean_tf,
        max_abs_err=round(max_abs_overall, 6),
        max_rel_err=round(max_rel_overall, 6),
        niche_key=niche_key,
        bottleneck=last_bottleneck,
        diagnostics=last_diag,
        error=None,
        shape_results=shape_results,
        compile_mode=compile_mode_actual,
    ).to_dict()


class GPUKernelEvaluator(DomainEvaluator):
    """DomainEvaluator implementation that delegates every run to an isolated subprocess."""

    domain_name = "gpu_kernels"

    def __init__(
        self,
        data_dir: Path,
        timeout_s: int = 300,
        compile_mode: str = "max-autotune-best",
    ) -> None:
        if compile_mode not in VALID_COMPILE_MODES:
            raise ValueError(f"Unsupported compile_mode={compile_mode!r}; expected one of {VALID_COMPILE_MODES}")
        self.data_dir = data_dir
        self.timeout_s = timeout_s
        self.compile_mode = compile_mode
        self.hw_path = data_dir / "hardware_profile.json"

    def list_tasks(self) -> list[str]:
        return list(TASKS.keys())

    def ensure_hardware_profile(self, force: bool = False) -> HardwareProfile:
        return measure_hardware_profile(cache_path=self.hw_path, force=force)

    def measure_baseline(self, task_id: str) -> EvalResult:
        self.ensure_hardware_profile()
        return self._invoke_subprocess(task_id=task_id, candidate_path=None, candidate_id="baseline")

    def evaluate(self, task_id: str, candidate_path: Path, candidate_id: str) -> EvalResult:
        self.ensure_hardware_profile()
        return self._invoke_subprocess(
            task_id=task_id,
            candidate_path=candidate_path.resolve(),
            candidate_id=candidate_id,
        )

    def _invoke_subprocess(
        self, task_id: str, candidate_path: Path | None, candidate_id: str
    ) -> EvalResult:
        cmd = [
            sys.executable,
            "-m",
            "exaforge.domains.gpu_kernels.verifier",
            "--task",
            task_id,
            "--candidate-id",
            candidate_id,
            "--hw-path",
            str(self.hw_path),
            "--compile-mode",
            self.compile_mode,
        ]
        if candidate_path is not None:
            cmd.extend(["--candidate-path", str(candidate_path)])

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return EvalResult(
                task_id=task_id,
                candidate_id=candidate_id,
                passed=False,
                score=0.0,
                primary_metric=float("inf"),
                baseline_eager_ms=0.0,
                baseline_compile_ms=0.0,
                speedup_vs_eager=0.0,
                speedup_vs_compile=0.0,
                roofline_pct=0.0,
                effective_bw_gb_s=0.0,
                effective_tflops=0.0,
                max_abs_err=float("inf"),
                max_rel_err=float("inf"),
                niche_key="failed",
                bottleneck="failed",
                diagnostics=f"Timeout after {self.timeout_s}s (possible infinite loop or slow compilation).",
                error=f"TimeoutExpired({self.timeout_s}s)",
                compile_mode="not_run",
            )

        # Parse JSON result marker from stdout
        marker = "__EXAFORGE_RESULT_JSON__:"
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(marker):
                payload = json.loads(line[len(marker):])
                return EvalResult.from_dict(payload)

        err_tail = (proc.stderr or proc.stdout)[-1500:].strip()
        return EvalResult(
            task_id=task_id,
            candidate_id=candidate_id,
            passed=False,
            score=0.0,
            primary_metric=float("inf"),
            baseline_eager_ms=0.0,
            baseline_compile_ms=0.0,
            speedup_vs_eager=0.0,
            speedup_vs_compile=0.0,
            roofline_pct=0.0,
            effective_bw_gb_s=0.0,
            effective_tflops=0.0,
            max_abs_err=float("inf"),
            max_rel_err=float("inf"),
            niche_key="failed",
            bottleneck="failed",
            diagnostics=f"Subprocess crashed (exit={proc.returncode}): {err_tail}",
            error=f"SubprocessCrash(exit={proc.returncode}): {err_tail}",
            compile_mode="not_run",
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--candidate-path", default=None)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--hw-path", required=True)
    parser.add_argument("--compile-mode", choices=list(VALID_COMPILE_MODES), default="max-autotune-best")
    args = parser.parse_args()

    res = _run_worker(
        args.task,
        args.candidate_path,
        args.candidate_id,
        args.hw_path,
        compile_mode=args.compile_mode,
    )
    print("__EXAFORGE_RESULT_JSON__:" + json.dumps(res, ensure_ascii=False))
