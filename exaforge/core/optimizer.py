"""EXAFORGE General Zero-Touch Optimizer (`exaforge optimize <target_py_file>`).

100% general, zero-hardcoding optimization pipeline for ANY arbitrary PyTorch
module following the standard KernelBench contract (`class Model(nn.Module)` +
`get_inputs()` + optional `get_init_inputs()`).

Two strictly honest execution backends (`--backend {auto,llm,local}`):
  1. `llm` (default when GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY is set):
     - Analyzes arbitrary `Model` source via Python AST + live input shapes/dtypes.
     - Automatically builds a hermetic anti-cheat subprocess verifier (exact FP32
       oracle with TF32 OFF, fair TF32-ON Eager & `torch.compile` baselines, 64 MB
       L2 cache flush, dynamic shapes & extreme distributions).
     - Retrieves relevant verified primitives from `data/primitives.json`.
     - Executes a genuine closed-loop multi-island evolutionary loop:
         Physics Prompt -> LLM API -> Hermetic Verification -> Roofline/Error
         Feedback -> Next Generation.
     - Saves every exact prompt and raw LLM transcript in `data/transcripts/` for
       full third-party auditability.
  2. `local` (default when no API key is configured):
     - Uses ONLY genuinely general, model-agnostic strategies (zero demo-specific
       templates): EXAFORGE runtime acceleration (`exaforge.accelerate`) +
       hermetically verified TorchInductor configuration sweeps (`epilogue_fusion`,
       `max-autotune-no-cudagraphs`, `coordinate_descent_tuning`).
     - Emits the exact silicon-physics prompt to `data/transcripts/<task_id>_next_prompt.md`
       so an external agent or API key can immediately continue custom Triton /
       CUDA NVRTC evolution.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
import textwrap
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from exaforge.core.archive import IslandArchive
from exaforge.core.ledger import DiscoveryLedger
from exaforge.core.types import Candidate, EvalResult, HardwareProfile, MetaDirective, Primitive
from exaforge.domains.gpu_kernels.verifier import measure_hardware_profile

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def inspect_target_module(source_text: str) -> dict[str, Any]:
    """General Python AST analysis of any arbitrary PyTorch `nn.Module` file."""
    ops: set[str] = set()
    class_names: list[str] = []
    forward_args: list[str] = []

    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return {"detected_ops": [], "classes": [], "forward_args": []}

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            class_names.append(node.name)
            if node.name == "Model":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "forward":
                        forward_args = [a.arg for a in item.args.args if a.arg != "self"]
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute):
                ops.add(fn.attr.lower())
            elif isinstance(fn, ast.Name):
                ops.add(fn.id.lower())

    # Normalize common PyTorch call names into clean semantic tags
    semantic_tags: set[str] = set()
    tag_map = {
        "rsqrt": "rmsnorm",
        "layer_norm": "layernorm",
        "layernorm": "layernorm",
        "group_norm": "groupnorm",
        "gelu": "gelu",
        "silu": "silu",
        "sigmoid": "sigmoid",
        "tanh": "tanh",
        "softmax": "softmax",
        "logsumexp": "logsumexp",
        "matmul": "matmul",
        "linear": "matmul",
        "addmm": "matmul",
        "bmm": "matmul",
        "scaled_dot_product_attention": "attention",
        "topk": "topk",
        "tril": "causal",
        "masked_fill": "mask",
        "permute": "transpose",
        "transpose": "transpose",
        "clamp": "clamp",
    }
    for op in ops:
        if op in tag_map:
            semantic_tags.add(tag_map[op])
        elif len(op) >= 3:
            semantic_tags.add(op)

    return {
        "detected_ops": sorted(semantic_tags),
        "raw_calls": sorted(ops),
        "classes": class_names,
        "forward_args": forward_args,
    }


def retrieve_relevant_primitives(
    primitives: list[Primitive], detected_ops: list[str], top_k: int = 5
) -> list[Primitive]:
    """Rank primitives from `data/primitives.json` by general semantic overlap."""
    op_set = {o.lower() for o in detected_ops}
    scored: list[tuple[float, Primitive]] = []
    for p in primitives:
        hay = (p.name + " " + p.description + " " + " ".join(p.tags)).lower()
        overlap = sum(1 for op in op_set if op in hay)
        bonus = 0.5 if any(t in p.tags for t in ("fusion", "memory_bound", "cuda_nvrtc", "tensor_core")) else 0.0
        score = overlap * 10.0 + bonus + min(p.observed_gain_pct / 250.0, 2.0)
        scored.append((score, p))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [p for _, p in scored[:top_k]]


def build_unseen_physics_prompt(
    task_id: str,
    target_source: str,
    analysis: dict[str, Any],
    hw: HardwareProfile,
    primitives: list[Primitive],
    parent: Candidate | None,
    recent_failures: list[Candidate],
    directive: MetaDirective,
) -> str:
    """Build a silicon-physics-grounded prompt for optimizing ANY arbitrary PyTorch module."""
    prim_block = "\n".join(
        f"- `{p.name}` (+{p.observed_gain_pct:.1f}%): {p.description}"
        for p in primitives
    ) or "(None registered yet)"

    fail_block = "\n".join(
        f"- {c.candidate_id} ({c.hypothesis}): {c.eval_result.diagnostics if c.eval_result else 'unknown'}"
        for c in recent_failures[-4:]
    ) or "(None)"

    parent_block = "(No passing custom kernel yet — synthesize a clean, high-performance fused seed kernel.)"
    if parent is not None and parent.eval_result is not None:
        ev = parent.eval_result
        pcode = Path(parent.code_path).read_text(encoding="utf-8") if Path(parent.code_path).exists() else ""
        parent_block = (
            f"Best Parent: {parent.candidate_id}\n"
            f"Performance: {ev.speedup_vs_compile:.3f}x vs torch.compile | {ev.speedup_vs_eager:.3f}x vs eager | "
            f"{ev.roofline_pct:.1f}% Roofline ({ev.effective_bw_gb_s:.1f} GB/s)\n"
            f"Diagnostics: {ev.diagnostics}\n"
            f"```python\n{pcode}\n```"
        )

    return textwrap.dedent(f"""\
        # EXAFORGE Autonomous Silicon-Physics Optimization Prompt
        Task ID: `{task_id}`
        Target Hardware: {hw.device_name} (`sm_{hw.compute_capability.replace('.', '')}`)
        Empirical Roofline: BW={hw.measured_bw_gb_s:.2f} GB/s | FP16={hw.measured_fp16_tflops:.2f} TFLOPs | TF32={hw.measured_tf32_tflops:.2f} TFLOPs | Ridge={hw.ridge_point_fp16:.1f} FLOPs/B
        AST Detected Ops: {analysis.get('detected_ops', [])}
        Forward Signature: `run_kernel({', '.join(analysis.get('forward_args', ['*inputs']))})`
        Meta-Strategist Directive: `[{directive.action}]` {directive.guidance}

        ## Target PyTorch Reference Module
        ```python
        {target_source}
        ```

        ## Relevant Verified Primitives from Knowledge Graph
        {prim_block}

        ## Current Best Parent
        {parent_block}

        ## Recent Failures / Dead-Ends to Avoid
        {fail_block}

        ## Strict Requirements
        1. Emit a single self-contained Python module exposing `run_kernel(*inputs)` matching `Model.forward(*inputs)` exactly.
        2. You may write Triton (`@triton.jit`) or native CUDA C++/PTX via `from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source` (do not `#include <stdint.h>` in NVRTC sources).
        3. Must pass ALL out-of-distribution dynamic shapes and extreme distributions (`normal`, `uniform_shifted`, `extreme` with sigma=8 and 5% zeros) against an exact FP32 oracle (`allow_tf32=False`).
        4. Return ONLY valid Python code inside a single ```python ... ``` code fence, with a brief docstring stating your silicon-physics hypothesis.
    """)


# ---------------------------------------------------------------------------
# General LLM API Client (Gemini / OpenAI / Anthropic — zero extra deps)
# ---------------------------------------------------------------------------
def detect_llm_provider() -> tuple[str | None, str | None]:
    """Return `(provider, api_key)` if an LLM API key is configured in the environment."""
    for provider, env_var in (
        ("gemini", "GEMINI_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
    ):
        val = os.environ.get(env_var, "").strip()
        if val:
            return provider, val
    return None, None


def _extract_python_code(raw_text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", raw_text, re.S)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", raw_text, re.S)
    if m2:
        return m2.group(1).strip()
    return raw_text.strip()


def call_llm_api(
    provider: str, api_key: str, prompt: str, model_override: str | None = None
) -> tuple[str, str]:
    """Call Gemini, OpenAI, or Anthropic REST API. Returns `(model_name, raw_response_text)`."""
    if provider == "gemini":
        model = model_override or os.environ.get("EXAFORGE_LLM_MODEL", "gemini-2.5-pro")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            f"?key={api_key}"
        )
        body = json.dumps(
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.35},
            }
        ).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        text = payload["candidates"][0]["content"]["parts"][0]["text"]
        return model, text

    if provider == "openai":
        model = model_override or os.environ.get("EXAFORGE_LLM_MODEL", "gpt-4o")
        body = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.35,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return model, payload["choices"][0]["message"]["content"]

    if provider == "anthropic":
        model = model_override or os.environ.get("EXAFORGE_LLM_MODEL", "claude-sonnet-4-20250514")
        body = json.dumps(
            {
                "model": model,
                "max_tokens": 4096,
                "temperature": 0.35,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=body,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        text = "".join(b.get("text", "") for b in payload.get("content", []) if b.get("type") == "text")
        return model, text

    raise ValueError(f"Unsupported LLM provider: {provider}")


# ---------------------------------------------------------------------------
# General Local (No-API) Strategy Sweep — ZERO Hardcoded Demo Kernels
# ---------------------------------------------------------------------------
def _build_general_local_candidates(target_abs: Path) -> list[dict[str, Any]]:
    """Generate strictly general, model-agnostic candidates using EXAFORGE runtime + Inductor sweeps.

    Contains ZERO demo-specific templates or op-name branches.
    """
    target_str = repr(str(target_abs))

    # Candidate 1 (Island 0): General EXAFORGE Runtime Accelerator (`exaforge.accelerate`) + `torch.compile`
    cand_runtime = textwrap.dedent(f'''\
        """General Local Strategy 1 (Island 0): exaforge.accelerate() runtime pass + TorchInductor fallback."""

        import importlib.util
        import torch
        import exaforge

        _spec = importlib.util.spec_from_file_location("_exaforge_target_m0", {target_str})
        _tmod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_tmod)
        _init = _tmod.get_init_inputs() if hasattr(_tmod, "get_init_inputs") else []
        _base = _tmod.Model(*_init).cuda().eval()
        _accel = exaforge.accelerate(_base, inplace=False).eval()
        _rep = getattr(_accel, "_exaforge_accel_report", None)
        if _rep is not None and _rep.replaced_count > 0:
            _runner = _accel
        else:
            _runner = torch.compile(_base, options={{"epilogue_fusion": True, "triton.cudagraphs": False}})


        def run_kernel(*args):
            with torch.no_grad():
                return _runner(*args)
    ''')

    # Candidate 2 (Island 1): TorchInductor `max-autotune-no-cudagraphs`
    cand_autotune = textwrap.dedent(f'''\
        """General Local Strategy 2 (Island 1): TorchInductor max-autotune-no-cudagraphs general sweep."""

        import importlib.util
        import torch

        _spec = importlib.util.spec_from_file_location("_exaforge_target_m1", {target_str})
        _tmod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_tmod)
        _init = _tmod.get_init_inputs() if hasattr(_tmod, "get_init_inputs") else []
        _base = _tmod.Model(*_init).cuda().eval()
        _runner = torch.compile(_base, mode="max-autotune-no-cudagraphs")


        def run_kernel(*args):
            with torch.no_grad():
                return _runner(*args)
    ''')

    # Candidate 3 (Island 2): TorchInductor `epilogue_fusion + coordinate_descent_tuning`
    cand_coord = textwrap.dedent(f'''\
        """General Local Strategy 3 (Island 2): TorchInductor epilogue_fusion + coordinate_descent_tuning."""

        import importlib.util
        import torch

        _spec = importlib.util.spec_from_file_location("_exaforge_target_m2", {target_str})
        _tmod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_tmod)
        _init = _tmod.get_init_inputs() if hasattr(_tmod, "get_init_inputs") else []
        _base = _tmod.Model(*_init).cuda().eval()
        _runner = torch.compile(
            _base,
            options={{
                "epilogue_fusion": True,
                "coordinate_descent_tuning": True,
                "triton.cudagraphs": False,
            }},
        )


        def run_kernel(*args):
            with torch.no_grad():
                return _runner(*args)
    ''')

    return [
        {
            "island_id": 0,
            "hypothesis": "Local general pass: exaforge.accelerate(model) runtime dispatch (fallback: Inductor epilogue_fusion)",
            "code": cand_runtime,
        },
        {
            "island_id": 1,
            "hypothesis": "Local general pass: TorchInductor max-autotune-no-cudagraphs sweep",
            "code": cand_autotune,
        },
        {
            "island_id": 2,
            "hypothesis": "Local general pass: TorchInductor epilogue_fusion + coordinate_descent_tuning",
            "code": cand_coord,
        },
    ]


# ---------------------------------------------------------------------------
# Hermetic Subprocess Verifier Worker for Arbitrary External Module Files
# ---------------------------------------------------------------------------
def _eval_unseen_worker(
    target_path: str,
    candidate_path: str,
    task_id: str,
    candidate_id: str,
    hw_path: str,
) -> dict[str, Any]:
    import torch

    def _load_mod(path: str, mod_name: str):
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load module from {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    hw = HardwareProfile.from_dict(json.loads(Path(hw_path).read_text(encoding="utf-8")))
    tmod = _load_mod(target_path, "exaforge_unseen_target")
    cmod = _load_mod(candidate_path, "exaforge_unseen_cand")

    init_args = tmod.get_init_inputs() if hasattr(tmod, "get_init_inputs") else []
    model = tmod.Model(*init_args).cuda().eval()
    cand_fn = getattr(cmod, "run_kernel")

    has_shape_fn = hasattr(tmod, "get_benchmark_shapes")
    bench_shapes = list(tmod.get_benchmark_shapes()) if has_shape_fn else [{}]
    hidden_shapes = list(tmod.get_hidden_shapes()) if hasattr(tmod, "get_hidden_shapes") else []

    def _make_inputs(shape: dict[str, int], dist: str, seed: int) -> list[Any]:
        if shape:
            return list(tmod.get_inputs(**shape, seed=seed, dist=dist))
        base = list(tmod.get_inputs())
        if dist == "normal":
            return base
        out = []
        g = torch.Generator(device="cuda")
        g.manual_seed(seed)
        for t in base:
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                if dist == "uniform_shifted":
                    out.append((torch.rand(t.shape, generator=g, device=t.device, dtype=t.dtype) * 4.0 - 1.5))
                else:
                    x = torch.randn(t.shape, generator=g, device=t.device, dtype=torch.float32) * 8.0
                    mask = torch.rand(t.shape, generator=g, device=t.device) < 0.05
                    out.append(x.masked_fill(mask, 0.0).to(t.dtype))
            else:
                out.append(t)
        return out

    # 1. Exact FP32 Oracle Correctness Gate (TF32 OFF!)
    all_shapes = bench_shapes + hidden_shapes
    dists = ("normal", "uniform_shifted", "extreme")
    max_abs_overall = 0.0
    max_rel_overall = 0.0
    atol, rtol = 5e-2, 2e-2

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            for s_idx, shape in enumerate(all_shapes):
                for d_idx, dist in enumerate(dists):
                    inputs = _make_inputs(shape, dist, seed=1000 + s_idx * 17 + d_idx)
                    ref = model(*inputs)
                    cand = cand_fn(*inputs)
                    torch.cuda.synchronize()
                    if cand.shape != ref.shape or not torch.isfinite(cand).all():
                        return EvalResult(
                            task_id=task_id, candidate_id=candidate_id, passed=False,
                            score=0.0, primary_metric=float("inf"),
                            baseline_eager_ms=0.0, baseline_compile_ms=0.0,
                            speedup_vs_eager=0.0, speedup_vs_compile=0.0,
                            roofline_pct=0.0, effective_bw_gb_s=0.0, effective_tflops=0.0,
                            max_abs_err=float("inf"), max_rel_err=float("inf"),
                            niche_key="failed", bottleneck="failed",
                            diagnostics=f"Shape/NaN failure on shape={shape}, dist={dist}",
                            error="ShapeOrNaNFailure",
                        ).to_dict()
                    diff = (cand.float() - ref.float()).abs()
                    ma = float(diff.max().item())
                    mr = float((diff / (ref.float().abs() + 1e-5)).max().item())
                    max_abs_overall = max(max_abs_overall, ma)
                    max_rel_overall = max(max_rel_overall, mr)
                    if not torch.allclose(cand.float(), ref.float(), atol=atol, rtol=rtol):
                        return EvalResult(
                            task_id=task_id, candidate_id=candidate_id, passed=False,
                            score=0.0, primary_metric=float("inf"),
                            baseline_eager_ms=0.0, baseline_compile_ms=0.0,
                            speedup_vs_eager=0.0, speedup_vs_compile=0.0,
                            roofline_pct=0.0, effective_bw_gb_s=0.0, effective_tflops=0.0,
                            max_abs_err=ma, max_rel_err=mr,
                            niche_key="failed", bottleneck="failed",
                            diagnostics=f"Accuracy failed on shape={shape}, dist={dist}: max_abs={ma:.3g}",
                            error=f"AccuracyFail(max_abs={ma:.3g})",
                        ).to_dict()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # 2. L2-Flushed (64 MB) Timing with TF32 ON for Eager & torch.compile
    l2_buf = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device="cuda")
    compiled_model = torch.compile(model, mode="default")

    def _bench(fn, inputs, warmup=6, iters=25) -> float:
        with torch.no_grad():
            for _ in range(warmup):
                _ = fn(*inputs)
            torch.cuda.synchronize()
            ts = []
            for _ in range(iters):
                l2_buf.zero_()
                s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                s.record()
                _ = fn(*inputs)
                e.record()
                torch.cuda.synchronize()
                ts.append(float(s.elapsed_time(e)))
        return round(statistics.median(ts), 4)

    shape_results: list[dict[str, Any]] = []
    for s_idx, shape in enumerate(bench_shapes):
        inputs = _make_inputs(shape, "normal", seed=2000 + s_idx)
        with torch.no_grad():
            ref_sample = model(*inputs)
        in_bytes = sum(t.numel() * t.element_size() for t in inputs if isinstance(t, torch.Tensor))
        out_bytes = ref_sample.numel() * ref_sample.element_size()
        total_bytes = in_bytes + out_bytes

        t_eager = _bench(model, inputs)
        t_compile = _bench(compiled_model, inputs)
        t_cand = _bench(cand_fn, inputs)

        bw = round((total_bytes / (max(t_cand, 1e-9) / 1000.0)) / 1e9, 2)
        rf = round(min(100.0, (bw / max(hw.measured_bw_gb_s, 1e-6)) * 100.0), 2)
        sp_e = round(t_eager / max(t_cand, 1e-9), 3)
        sp_c = round(t_compile / max(t_cand, 1e-9), 3)
        shape_results.append(
            {
                "shape": shape,
                "eager_ms": t_eager,
                "compile_ms": t_compile,
                "candidate_ms": t_cand,
                "speedup_vs_eager": sp_e,
                "speedup_vs_compile": sp_c,
                "effective_bw_gb_s": bw,
                "roofline_pct": rf,
            }
        )

    gm_eager = round(statistics.geometric_mean([r["speedup_vs_eager"] for r in shape_results]), 4)
    gm_compile = round(statistics.geometric_mean([r["speedup_vs_compile"] for r in shape_results]), 4)
    mean_cand = round(statistics.mean([r["candidate_ms"] for r in shape_results]), 4)
    mean_eager = round(statistics.mean([r["eager_ms"] for r in shape_results]), 4)
    mean_compile = round(statistics.mean([r["compile_ms"] for r in shape_results]), 4)
    mean_bw = round(statistics.mean([r["effective_bw_gb_s"] for r in shape_results]), 2)
    mean_rf = round(statistics.mean([r["roofline_pct"] for r in shape_results]), 2)

    rf_bin = "rf_high" if mean_rf >= 75.0 else ("rf_mid" if mean_rf >= 45.0 else "rf_low")
    return EvalResult(
        task_id=task_id,
        candidate_id=candidate_id,
        passed=True,
        score=gm_compile,
        primary_metric=mean_cand,
        baseline_eager_ms=mean_eager,
        baseline_compile_ms=mean_compile,
        speedup_vs_eager=gm_eager,
        speedup_vs_compile=gm_compile,
        roofline_pct=mean_rf,
        effective_bw_gb_s=mean_bw,
        effective_tflops=0.0,
        max_abs_err=round(max_abs_overall, 6),
        max_rel_err=round(max_rel_overall, 6),
        niche_key=f"general:{rf_bin}:unseen",
        bottleneck="memory_bound",
        diagnostics=(
            f"Verified across {len(all_shapes) * len(dists)} OOD checks: "
            f"{gm_compile:.2f}x compile / {gm_eager:.2f}x eager ({mean_bw:.1f} GB/s = {mean_rf:.1f}% Roofline)."
        ),
        shape_results=shape_results,
    ).to_dict()


def _invoke_unseen_subprocess(
    target_path: Path,
    candidate_path: Path,
    task_id: str,
    candidate_id: str,
    hw_path: Path,
    timeout_s: int = 240,
) -> EvalResult:
    cmd = [
        sys.executable,
        "-m",
        "exaforge.core.optimizer",
        "--worker",
        "--target-path",
        str(target_path.resolve()),
        "--candidate-path",
        str(candidate_path.resolve()),
        "--task-id",
        task_id,
        "--candidate-id",
        candidate_id,
        "--hw-path",
        str(hw_path.resolve()),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False, env=env)
    marker = "__EXAFORGE_OPT_JSON__:"
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            return EvalResult.from_dict(json.loads(line[len(marker):]))
    err_tail = (proc.stderr or proc.stdout)[-1200:].strip()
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
        diagnostics=f"Subprocess failed (exit={proc.returncode}): {err_tail}",
        error=f"SubprocessCrash(exit={proc.returncode})",
    )


def optimize_module(
    target_path: Path,
    data_dir: Path = REPO_ROOT / "data",
    output_dir: Path | None = None,
    task_id: str | None = None,
    generations: int = 3,
    backend: str = "auto",
    model_override: str | None = None,
) -> dict[str, Any]:
    """General, zero-hardcoding optimizer for any arbitrary PyTorch `Model` file."""
    target_abs = target_path.resolve()
    if not target_abs.exists():
        raise FileNotFoundError(f"Target module not found: {target_abs}")

    provider, api_key = detect_llm_provider()
    if backend == "auto":
        resolved_backend = "llm" if (provider and api_key) else "local"
    elif backend == "llm":
        if not (provider and api_key):
            raise RuntimeError(
                "Requested `--backend llm`, but none of GEMINI_API_KEY, OPENAI_API_KEY, "
                "or ANTHROPIC_API_KEY is set. Export an API key or run with `--backend local`."
            )
        resolved_backend = "llm"
    elif backend == "local":
        resolved_backend = "local"
    else:
        raise ValueError(f"Unknown backend: {backend}")

    tid = task_id or f"opt_{target_abs.stem}"
    data_dir = data_dir.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    hw_path = data_dir / "hardware_profile.json"
    hw = measure_hardware_profile(cache_path=hw_path, force=False)

    ledger = DiscoveryLedger(data_dir)
    all_prims = ledger.load_primitives()
    target_source = target_abs.read_text(encoding="utf-8")
    analysis = inspect_target_module(target_source)
    relevant_prims = retrieve_relevant_primitives(all_prims, analysis["detected_ops"], top_k=5)

    gen_dir = data_dir / "generated" / tid
    gen_dir.mkdir(parents=True, exist_ok=True)
    out_dir = (output_dir or (data_dir / "optimized")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    transcript_dir = data_dir / "transcripts"
    transcript_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 94)
    print(f"EXAFORGE GENERAL OPTIMIZER | Target: {target_abs.name} (task_id={tid})")
    print(f"Backend: {resolved_backend.upper()}" + (f" ({provider})" if resolved_backend == "llm" else " (no API key — runtime + Inductor sweep + physics prompt)"))
    print(f"AST Ops: {analysis['detected_ops']} | Retrieved {len(relevant_prims)} primitives: {[p.name for p in relevant_prims]}")
    print("=" * 94)

    existing = ledger.load_candidates(tid)
    gen_offset = max((c.generation for c in existing), default=0)
    archive = IslandArchive.from_candidates(existing, num_islands=4)

    evaluated: list[Candidate] = []
    transcript_paths: list[str] = []

    if resolved_backend == "local":
        local_plans = _build_general_local_candidates(target_abs)[:generations]
        for idx, plan in enumerate(local_plans, start=1):
            gen_num = gen_offset + idx
            island_id = int(plan["island_id"])
            cid = f"{tid}_g{gen_num:03d}_i{island_id}"
            code_file = gen_dir / f"{cid}.py"
            code_file.write_text(plan["code"], encoding="utf-8")
            parent_best = archive.best_overall()

            print(f"[Gen {gen_num:02d} | Island {island_id} | LOCAL] Evaluating {cid}: {plan['hypothesis']}", flush=True)
            ev = _invoke_unseen_subprocess(
                target_path=target_abs,
                candidate_path=code_file,
                task_id=tid,
                candidate_id=cid,
                hw_path=hw_path,
            )
            cand = Candidate(
                candidate_id=cid,
                task_id=tid,
                domain="gpu_kernels",
                island_id=island_id,
                generation=gen_num,
                parent_id=parent_best.candidate_id if parent_best else None,
                code_path=str(code_file),
                code_sha256=_sha256_short(plan["code"]),
                hypothesis=plan["hypothesis"],
                primitives_used=[p.name for p in relevant_prims[:3]],
                eval_result=ev,
            )
            ledger.append_candidate(cand)
            archive.insert(cand)
            evaluated.append(cand)

            if ev.passed:
                print(
                    f"   -> PASS | {ev.primary_metric:.4f}ms (eager={ev.baseline_eager_ms:.4f}ms, "
                    f"compile={ev.baseline_compile_ms:.4f}ms) | "
                    f"{ev.speedup_vs_compile:.3f}x compile / {ev.speedup_vs_eager:.3f}x eager | "
                    f"{ev.effective_bw_gb_s:.1f} GB/s ({ev.roofline_pct:.1f}% RF)",
                    flush=True,
                )
            else:
                print(f"   -> FAIL ({ev.error}): {ev.diagnostics}", flush=True)
    else:
        assert provider is not None and api_key is not None
        for idx in range(1, generations + 1):
            gen_num = gen_offset + idx
            island_id = (idx - 1) % 4
            cid = f"{tid}_g{gen_num:03d}_i{island_id}"
            parent = archive.best_overall()
            recent_fails = [c for c in evaluated if c.eval_result and not c.eval_result.passed]
            directive = archive.check_meta_directive(tid, island_id=island_id)

            prompt = build_unseen_physics_prompt(
                task_id=tid,
                target_source=target_source,
                analysis=analysis,
                hw=hw,
                primitives=relevant_prims,
                parent=parent,
                recent_failures=recent_fails,
                directive=directive,
            )
            print(f"[Gen {gen_num:02d} | Island {island_id} | LLM:{provider}] Synthesizing {cid}...", flush=True)
            model_used, raw_resp = call_llm_api(provider, api_key, prompt, model_override=model_override)
            code = _extract_python_code(raw_resp)
            code_file = gen_dir / f"{cid}.py"
            code_file.write_text(code, encoding="utf-8")

            ev = _invoke_unseen_subprocess(
                target_path=target_abs,
                candidate_path=code_file,
                task_id=tid,
                candidate_id=cid,
                hw_path=hw_path,
            )

            # Extract first docstring line as hypothesis if present
            hyp_m = re.search(r'"""([^\n"]+)', code)
            hypothesis = hyp_m.group(1).strip() if hyp_m else f"LLM ({provider}/{model_used}) gen {gen_num}"

            cand = Candidate(
                candidate_id=cid,
                task_id=tid,
                domain="gpu_kernels",
                island_id=island_id,
                generation=gen_num,
                parent_id=parent.candidate_id if parent else None,
                code_path=str(code_file),
                code_sha256=_sha256_short(code),
                hypothesis=hypothesis,
                primitives_used=[p.name for p in relevant_prims[:3]],
                eval_result=ev,
            )
            ledger.append_candidate(cand)
            archive.insert(cand)
            evaluated.append(cand)

            # Persist exact audit transcript (prompt + raw LLM output + hermetic verdict)
            t_path = transcript_dir / f"{cid}.json"
            t_path.write_text(
                json.dumps(
                    {
                        "candidate_id": cid,
                        "provider": provider,
                        "model": model_used,
                        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                        "prompt": prompt,
                        "raw_response": raw_resp,
                        "extracted_code": code,
                        "eval_result": ev.to_dict(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            transcript_paths.append(str(t_path))

            if ev.passed:
                print(
                    f"   -> PASS | {ev.primary_metric:.4f}ms | {ev.speedup_vs_compile:.3f}x compile / "
                    f"{ev.speedup_vs_eager:.3f}x eager | {ev.effective_bw_gb_s:.1f} GB/s ({ev.roofline_pct:.1f}% RF)",
                    flush=True,
                )
            else:
                print(f"   -> FAIL ({ev.error}): {ev.diagnostics}", flush=True)

    # Always emit the exact next-generation silicon-physics prompt for external agents / API continuation
    best = archive.best_overall()
    recent_fails = [c for c in evaluated if c.eval_result and not c.eval_result.passed]
    next_prompt = build_unseen_physics_prompt(
        task_id=tid,
        target_source=target_source,
        analysis=analysis,
        hw=hw,
        primitives=relevant_prims,
        parent=best,
        recent_failures=recent_fails,
        directive=archive.check_meta_directive(tid, island_id=0),
    )
    next_prompt_path = transcript_dir / f"{tid}_next_prompt.md"
    next_prompt_path.write_text(next_prompt, encoding="utf-8")

    dropin_path = out_dir / f"{target_abs.stem}_optimized.py"
    if best is not None and best.eval_result is not None:
        best_code = Path(best.code_path).read_text(encoding="utf-8")
        dropin_code = (
            f'"""EXAFORGE Emitted Drop-In Optimized Module for {target_abs.name}.\n\n'
            f"Backend: {resolved_backend} | Winner: {best.candidate_id} | "
            f"{best.eval_result.speedup_vs_compile:.3f}x vs torch.compile | "
            f"{best.eval_result.speedup_vs_eager:.3f}x vs Eager | {best.eval_result.roofline_pct:.1f}% Roofline\n"
            f'"""\n\n'
            + best_code
            + "\n\nclass OptimizedModel(torch.nn.Module):\n"
            + "    def forward(self, *args):\n"
            + "        return run_kernel(*args)\n"
        )
        dropin_path.write_text(dropin_code, encoding="utf-8")

    report = {
        "schema_version": "exaforge_general_optimize_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task_id": tid,
        "backend": resolved_backend,
        "llm_provider": provider if resolved_backend == "llm" else None,
        "target_file": str(target_abs),
        "device_name": hw.device_name,
        "analysis": analysis,
        "retrieved_primitives": [p.name for p in relevant_prims],
        "generations_run": len(evaluated),
        "best_candidate_id": best.candidate_id if best else None,
        "dropin_module_path": str(dropin_path) if best else None,
        "next_physics_prompt_path": str(next_prompt_path),
        "transcripts": transcript_paths,
        "best_result": best.eval_result.to_dict() if (best and best.eval_result) else None,
        "history": [
            {
                "candidate_id": c.candidate_id,
                "island_id": c.island_id,
                "generation": c.generation,
                "hypothesis": c.hypothesis,
                "passed": c.eval_result.passed if c.eval_result else False,
                "speedup_vs_compile": c.eval_result.speedup_vs_compile if c.eval_result else 0.0,
                "speedup_vs_eager": c.eval_result.speedup_vs_eager if c.eval_result else 0.0,
                "effective_bw_gb_s": c.eval_result.effective_bw_gb_s if c.eval_result else 0.0,
                "roofline_pct": c.eval_result.roofline_pct if c.eval_result else 0.0,
            }
            for c in evaluated
        ],
    }

    report_path = data_dir / f"optimize_{tid}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=" * 94)
    if best and best.eval_result:
        ev = best.eval_result
        print(
            f"BEST VERIFIED ({resolved_backend.upper()}): {best.candidate_id} | {ev.speedup_vs_compile:.3f}x compile | "
            f"{ev.speedup_vs_eager:.3f}x eager | {ev.effective_bw_gb_s:.1f} GB/s ({ev.roofline_pct:.1f}% RF)"
        )
        print(f"Drop-in module:       {dropin_path}")
    print(f"Next physics prompt:  {next_prompt_path}")
    print(f"Audit report:         {report_path}")
    print("=" * 94)
    return report


def _main() -> int:
    parser = argparse.ArgumentParser(description="EXAFORGE General Optimizer Subprocess Worker")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--target-path", type=str)
    parser.add_argument("--candidate-path", type=str)
    parser.add_argument("--task-id", type=str)
    parser.add_argument("--candidate-id", type=str)
    parser.add_argument("--hw-path", type=str)
    args = parser.parse_args()

    if args.worker:
        res = _eval_unseen_worker(
            target_path=args.target_path,
            candidate_path=args.candidate_path,
            task_id=args.task_id,
            candidate_id=args.candidate_id,
            hw_path=args.hw_path,
        )
        print("__EXAFORGE_OPT_JSON__:" + json.dumps(res))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_main())
