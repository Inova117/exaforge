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
import copy
import hashlib
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
import textwrap
import time
import urllib.error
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


def inspect_candidate_code(code: str) -> dict[str, Any]:
    """Static audit of generated candidate code (honest custom-kernel vs wrapper classification)."""
    has_triton = ("@triton.jit" in code) or ("@triton.autotune" in code)
    has_cuda_nvrtc = "compile_cuda_source" in code
    has_cuda_inline = ("load_inline" in code) or ("torch.utils.cpp_extension" in code)
    uses_torch_compile = "torch.compile(" in code
    is_custom_kernel = bool(has_triton or has_cuda_nvrtc or has_cuda_inline)
    return {
        "is_custom_kernel": is_custom_kernel,
        "has_triton": has_triton,
        "has_cuda_nvrtc": has_cuda_nvrtc,
        "has_cuda_inline": has_cuda_inline,
        "uses_torch_compile": uses_torch_compile,
    }


def build_unseen_physics_prompt(
    task_id: str,
    target_source: str,
    analysis: dict[str, Any],
    hw: HardwareProfile,
    primitives: list[Primitive],
    parent: Candidate | None,
    recent_failures: list[Candidate],
    directive: MetaDirective,
    baseline_probe: dict[str, Any] | None = None,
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

    has_params = bool(baseline_probe and baseline_probe.get("has_parameters"))
    probe_block = ""
    if baseline_probe and baseline_probe.get("ok"):
        probe_block = (
            f"\n## Empirical Baseline Silicon Profile (Measured Live Before Gen 1)\n"
            f"- Inputs: {baseline_probe.get('input_specs')}\n"
            f"- Output: {baseline_probe.get('output_specs')}\n"
            f"- Model Parameters/Buffers ({baseline_probe.get('num_params', 0)} tensors, "
            f"{baseline_probe.get('param_mb', 0.0):.2f} MB): {baseline_probe.get('param_specs')}\n"
            f"- Baseline Latency (64 MB L2 flushed, TF32 ON): "
            f"Eager = {baseline_probe.get('eager_ms', 0.0):.4f} ms | "
            f"torch.compile = {baseline_probe.get('compile_ms', 0.0):.4f} ms\n"
            f"- Minimum DRAM Traffic: {baseline_probe.get('total_mb', 0.0):.2f} MB "
            f"(Baseline Effective BW = {baseline_probe.get('compile_bw_gb_s', 0.0):.1f} GB/s = "
            f"{baseline_probe.get('compile_roofline_pct', 0.0):.1f}% Roofline)\n"
        )

    if has_params:
        contract_req = (
            "1. Because `Model` holds learned weights/buffers, expose `def build_optimized(ref_model: torch.nn.Module):` "
            "returning a callable `( *inputs ) -> output` (or `nn.Module`) initialized directly from `ref_model`'s exact "
            "parameters/buffers (e.g. `ref_model.gemm.weight`, `ref_model.bn.running_mean`). You MAY pre-fold mathematically "
            "equivalent eval-mode weights/scales/BatchNorms once inside `build_optimized(ref_model)` (zero runtime overhead!) "
            "and execute custom fused Triton (`@triton.jit`) or CUDA NVRTC (`compile_cuda_source`) kernels during forward!\n"
            "2. Do NOT wrap `ref_model.forward` directly and do NOT use `torch.compile(...)` as a shortcut — write genuine "
            "fused Triton (`@triton.jit`) or native CUDA C++/PTX kernels (you may combine cuBLAS/cuDNN `F.linear`/`F.conv*` "
            "with custom fused Triton/CUDA epilogues, algebraic weight folding, or custom kernels where faster)."
        )
    else:
        contract_req = (
            "1. Emit a single self-contained Python module exposing `def run_kernel(*inputs):` matching `Model.forward(*inputs)` exactly.\n"
            "2. Do NOT use `torch.compile(...)` as a shortcut — write genuine custom Triton (`@triton.jit`) or native CUDA C++/PTX "
            "kernels via `from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source` (do not `#include <stdint.h>` in NVRTC sources)."
        )

    return textwrap.dedent(f"""\
        # EXAFORGE Autonomous Silicon-Physics Optimization Prompt
        Task ID: `{task_id}`
        Target Hardware: {hw.device_name} (`sm_{hw.compute_capability.replace('.', '')}`)
        Empirical Roofline: BW={hw.measured_bw_gb_s:.2f} GB/s | FP16={hw.measured_fp16_tflops:.2f} TFLOPs | TF32={hw.measured_tf32_tflops:.2f} TFLOPs | Ridge={hw.ridge_point_fp16:.1f} FLOPs/B
        AST Detected Ops: {analysis.get('detected_ops', [])}
        Forward Signature: `({', '.join(analysis.get('forward_args', ['*inputs']))})`
        Meta-Strategist Directive: `[{directive.action}]` {directive.guidance}
        {probe_block}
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
        {contract_req}
        3. Must pass ALL out-of-distribution dynamic shapes and stress distributions (`normal`, `uniform_shifted`, `extreme`) against an exact FP32 oracle (`allow_tf32=False`) with `atol=1e-2, rtol=1e-2` (normal) / `5e-2, 2e-2` (extreme/FP16). Always preserve exact output shape, dtype, and contiguity.
        4. General Silicon-Physics Guidance: for heavy dense Conv/GEMM stages, cuBLAS/cuDNN (via `F.linear`/`F.conv*`) is already near Tensor-Core peak—maximize speedups by (a) algebraically folding eval-mode affine/Scale/BatchNorm ops into weights, (b) fusing multi-op epilogues/normalizations/activations/pooling/reductions into single-pass `@triton.jit` or NVRTC CUDA kernels to eliminate intermediate DRAM round-trips, and (c) eliminating redundant transposes/allocations. In Triton 3.x, pass `input_precision="ieee"` (NOT `precision=`) to `tl.dot` on FP32 tensors so accuracy passes the exact FP32 oracle (`allow_tf32=False`), and keep shared memory under 96 KB (`num_stages <= 2` for large blocks). Make sure every tensor is contiguous before Triton/CUDA pointer indexing, avoid integer overflow on large tensors (`tl.int64` offsets if `numel >= 2**31`), and keep register pressure low.
        5. Return ONLY valid Python code inside a single ```python ... ``` code fence, with a brief docstring on line 1 stating your silicon-physics hypothesis.
    """)


# ---------------------------------------------------------------------------
# General LLM API Client (Gemini / OpenAI / Anthropic — zero extra deps)
# ---------------------------------------------------------------------------
def detect_llm_provider() -> tuple[str | None, str | None]:
    """Return `(provider, api_key)` if an LLM API key is configured in the environment."""
    preferred = os.environ.get("EXAFORGE_LLM_PROVIDER", "").strip().lower()
    candidates = [
        ("gemini", "GEMINI_API_KEY"),
        ("gemini", "GOOGLE_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
    ]
    if preferred:
        candidates = [c for c in candidates if c[0] == preferred] + [c for c in candidates if c[0] != preferred]
    for provider, env_var in candidates:
        val = os.environ.get(env_var, "").strip()
        if val:
            return provider, val
    return None, None


def _extract_python_code(raw_text: str) -> str:
    # Prefer the largest fenced python block (guards against tiny snippet fences in prose)
    matches = re.findall(r"```python\s*(.*?)```", raw_text, re.S)
    if matches:
        return max(matches, key=len).strip()
    matches2 = re.findall(r"```\s*(.*?)```", raw_text, re.S)
    if matches2:
        return max(matches2, key=len).strip()
    # Handle truncated response with an opening ```python fence
    m_open = re.search(r"```python\s*(.*)", raw_text, re.S)
    if m_open:
        return m_open.group(1).strip()
    return raw_text.strip()


def call_llm_api_with_usage(
    provider: str,
    api_key: str,
    prompt: str,
    model_override: str | None = None,
    max_retries: int = 4,
    timeout_s: int = 180,
) -> tuple[str, str, dict[str, Any]]:
    """Call Gemini, OpenAI, or Anthropic REST API with backoff retries and comma-separated model failover.

    Returns `(model_name, raw_response_text, usage_dict)`.
    """
    raw_models = (model_override or os.environ.get("EXAFORGE_LLM_MODEL", "")).strip()
    model_list = [m.strip() for m in raw_models.split(",") if m.strip()] if raw_models else [None]
    last_err: Exception | None = None

    for m_idx, cur_model in enumerate(model_list):
        has_next_model = m_idx + 1 < len(model_list)
        for attempt in range(max_retries):
            try:
                if provider == "gemini":
                    model = cur_model or "gemini-3.1-pro-preview"
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                    body = json.dumps(
                        {
                            "contents": [{"parts": [{"text": prompt}]}],
                            "generationConfig": {
                                "temperature": 0.35,
                                "maxOutputTokens": 16384,
                                "thinkingConfig": {"thinkingBudget": 3072},
                            },
                        }
                    ).encode("utf-8")
                    req = urllib.request.Request(
                        url,
                        data=body,
                        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    )
                    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                        payload = json.loads(resp.read().decode("utf-8"))
                    parts = payload["candidates"][0]["content"].get("parts", [])
                    non_thought = [p.get("text", "") for p in parts if not p.get("thought") and p.get("text")]
                    text = "\n".join(non_thought) if non_thought else "\n".join(p.get("text", "") for p in parts if p.get("text"))
                    um = payload.get("usageMetadata", {})
                    usage = {
                        "prompt_tokens": int(um.get("promptTokenCount", 0)),
                        "output_tokens": int(um.get("candidatesTokenCount", 0)),
                        "thought_tokens": int(um.get("thoughtsTokenCount", 0)),
                        "total_tokens": int(um.get("totalTokenCount", 0)),
                    }
                    return model, text, usage

                if provider == "openai":
                    model = cur_model or "gpt-4o"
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
                    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                        payload = json.loads(resp.read().decode("utf-8"))
                    um = payload.get("usage", {})
                    usage = {
                        "prompt_tokens": int(um.get("prompt_tokens", 0)),
                        "output_tokens": int(um.get("completion_tokens", 0)),
                        "total_tokens": int(um.get("total_tokens", 0)),
                    }
                    return model, payload["choices"][0]["message"]["content"], usage

                if provider == "anthropic":
                    model = cur_model or "claude-sonnet-4-20250514"
                    body = json.dumps(
                        {
                            "model": model,
                            "max_tokens": 8192,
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
                    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                        payload = json.loads(resp.read().decode("utf-8"))
                    text = "".join(b.get("text", "") for b in payload.get("content", []) if b.get("type") == "text")
                    um = payload.get("usage", {})
                    usage = {
                        "prompt_tokens": int(um.get("input_tokens", 0)),
                        "output_tokens": int(um.get("output_tokens", 0)),
                        "total_tokens": int(um.get("input_tokens", 0)) + int(um.get("output_tokens", 0)),
                    }
                    return model, text, usage

                raise ValueError(f"Unsupported LLM provider: {provider}")
            except urllib.error.HTTPError as exc:
                last_err = exc
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    pass
                is_daily_quota = exc.code == 429 and ("per day" in err_body.lower() or "limit: 0" in err_body.lower())
                if is_daily_quota:
                    if has_next_model:
                        print(f"   [LLM failover] {cur_model} daily quota exhausted; switching to {model_list[m_idx+1]}...", flush=True)
                        break
                    raise RuntimeError(f"LLM HTTP 429 (daily quota): {err_body}") from exc
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                    if exc.code == 429:
                        m_wait = re.search(r"retry in\s+([0-9.]+)s", err_body, re.I)
                        hint_s = float(m_wait.group(1)) + 2.0 if m_wait else 0.0
                        sleep_s = max(hint_s, min(65.0, 15.0 * (attempt + 1)))
                    else:
                        sleep_s = min(45.0, 3.0 * (2**attempt))
                    print(f"   [LLM retry {attempt+1}/{max_retries-1}] HTTP {exc.code}, sleeping {sleep_s:.1f}s...", flush=True)
                    time.sleep(sleep_s)
                    continue
                if has_next_model and exc.code in (429, 503):
                    print(f"   [LLM failover] {cur_model} unavailable ({exc.code}); switching to {model_list[m_idx+1]}...", flush=True)
                    break
                raise RuntimeError(f"LLM HTTP {exc.code}: {err_body}") from exc
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError) as exc:
                last_err = exc
                if attempt + 1 < max_retries:
                    sleep_s = min(30.0, 2.0 * (2**attempt))
                    print(f"   [LLM retry {attempt+1}/{max_retries-1}] {type(exc).__name__}: {exc}, sleeping {sleep_s:.1f}s...", flush=True)
                    time.sleep(sleep_s)
                    continue
                if has_next_model:
                    break
                raise
    raise RuntimeError(f"LLM call failed after retries/failover: {last_err}")


def call_llm_api(
    provider: str, api_key: str, prompt: str, model_override: str | None = None
) -> tuple[str, str]:
    """Call Gemini, OpenAI, or Anthropic REST API. Returns `(model_name, raw_response_text)`."""
    model, text, _ = call_llm_api_with_usage(provider, api_key, prompt, model_override=model_override)
    return model, text


# ---------------------------------------------------------------------------
# General Local (No-API) Strategy Sweep — ZERO Hardcoded Demo Kernels
# ---------------------------------------------------------------------------
def _build_general_local_candidates(target_abs: Path) -> list[dict[str, Any]]:
    """Generate strictly general, model-agnostic candidates using EXAFORGE runtime + Inductor sweeps.

    Contains ZERO demo-specific templates or op-name branches. Uses `build_optimized(ref_model)`
    so stateful `nn.Module` weights match the reference oracle bit-for-bit.
    """
    _ = target_abs  # unused because build_optimized receives ref_model directly

    # Candidate 1 (Island 0): General EXAFORGE Runtime Accelerator (`exaforge.accelerate`) + `torch.compile`
    cand_runtime = textwrap.dedent('''\
        """General Local Strategy 1 (Island 0): exaforge.accelerate() runtime pass + TorchInductor fallback."""

        import torch
        import exaforge


        def build_optimized(ref_model: torch.nn.Module):
            accel = exaforge.accelerate(ref_model, inplace=False).eval()
            rep = getattr(accel, "_exaforge_accel_report", None)
            if rep is not None and rep.replaced_count > 0:
                runner = accel
            else:
                runner = torch.compile(ref_model, options={"epilogue_fusion": True, "triton.cudagraphs": False})

            def _forward(*args):
                with torch.no_grad():
                    return runner(*args)

            return _forward
    ''')

    # Candidate 2 (Island 1): TorchInductor `max-autotune-no-cudagraphs`
    cand_autotune = textwrap.dedent('''\
        """General Local Strategy 2 (Island 1): TorchInductor max-autotune-no-cudagraphs general sweep."""

        import torch


        def build_optimized(ref_model: torch.nn.Module):
            runner = torch.compile(ref_model, mode="max-autotune-no-cudagraphs")

            def _forward(*args):
                with torch.no_grad():
                    return runner(*args)

            return _forward
    ''')

    # Candidate 3 (Island 2): TorchInductor `epilogue_fusion + coordinate_descent_tuning`
    cand_coord = textwrap.dedent('''\
        """General Local Strategy 3 (Island 2): TorchInductor epilogue_fusion + coordinate_descent_tuning."""

        import torch


        def build_optimized(ref_model: torch.nn.Module):
            runner = torch.compile(
                ref_model,
                options={
                    "epilogue_fusion": True,
                    "coordinate_descent_tuning": True,
                    "triton.cudagraphs": False,
                },
            )

            def _forward(*args):
                with torch.no_grad():
                    return runner(*args)

            return _forward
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
# Hermetic Subprocess Baseline Probe & Verifier Worker for Arbitrary Modules
# ---------------------------------------------------------------------------
def _move_to_cuda(obj: Any) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.cuda() if not obj.is_cuda else obj
    if isinstance(obj, list):
        return [_move_to_cuda(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_move_to_cuda(x) for x in obj)
    if isinstance(obj, dict):
        return {k: _move_to_cuda(v) for k, v in obj.items()}
    return obj


def _flatten_tensors(obj: Any) -> list[Any]:
    import torch

    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, (list, tuple)):
        out: list[Any] = []
        for item in obj:
            out.extend(_flatten_tensors(item))
        return out
    if isinstance(obj, dict):
        out = []
        for v in obj.values():
            out.extend(_flatten_tensors(v))
        return out
    return []


def _load_python_module(path: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _instantiate_target_model(tmod: Any):
    import torch

    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    raw_init = tmod.get_init_inputs() if hasattr(tmod, "get_init_inputs") else []
    init_args = _move_to_cuda(list(raw_init)) if isinstance(raw_init, (list, tuple)) else _move_to_cuda([raw_init])
    model = tmod.Model(*init_args).cuda().eval()
    return model, init_args


def _resolve_candidate_callable(cmod: Any, ref_model: Any, init_args: list[Any]):
    import torch

    if hasattr(cmod, "build_optimized"):
        ref_copy = copy.deepcopy(ref_model).cuda().eval()
        fn = cmod.build_optimized(ref_copy)
        if hasattr(fn, "eval"):
            fn = fn.eval()
        return fn
    if hasattr(cmod, "ModelNew"):
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)
        cand_mod = cmod.ModelNew(*init_args).cuda().eval()
        try:
            ref_sd = ref_model.state_dict()
            cand_sd = cand_mod.state_dict()
            compatible = {
                k: v.clone()
                for k, v in ref_sd.items()
                if k in cand_sd and cand_sd[k].shape == v.shape
            }
            if compatible:
                cand_mod.load_state_dict(compatible, strict=False)
        except Exception:
            pass
        return cand_mod
    if hasattr(cmod, "run_kernel"):
        return getattr(cmod, "run_kernel")
    raise AttributeError("Candidate module must expose `build_optimized(ref_model)`, `ModelNew`, or `run_kernel`.")


def _make_unseen_inputs(tmod: Any, shape: dict[str, int], dist: str, seed: int) -> list[Any]:
    import torch

    if shape:
        return _move_to_cuda(list(tmod.get_inputs(**shape, seed=seed, dist=dist)))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    base = _move_to_cuda(list(tmod.get_inputs()))
    if dist == "normal":
        return base
    out = []
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    for t in base:
        if isinstance(t, torch.Tensor) and t.is_floating_point():
            non_neg = bool(t.numel() > 0 and float(t.min().item()) >= 0.0 and float(t.max().item()) > 0.0)
            zero_mask = (t == 0) if t.numel() > 0 else None
            preserve_zeros = bool(zero_mask is not None and float(zero_mask.float().mean().item()) > 0.25)
            if dist == "uniform_shifted":
                if non_neg:
                    cand_t = torch.rand(t.shape, generator=g, device=t.device, dtype=t.dtype) * 2.0 + 1e-3
                else:
                    cand_t = torch.rand(t.shape, generator=g, device=t.device, dtype=t.dtype) * 4.0 - 1.5
            else:
                if non_neg:
                    cand_t = (torch.randn(t.shape, generator=g, device=t.device, dtype=torch.float32).abs() * 4.0 + 1e-3).to(t.dtype)
                else:
                    x = torch.randn(t.shape, generator=g, device=t.device, dtype=torch.float32) * 8.0
                    mask = torch.rand(t.shape, generator=g, device=t.device) < 0.05
                    cand_t = x.masked_fill(mask, 0.0).to(t.dtype)
            if preserve_zeros and zero_mask is not None:
                cand_t = cand_t.masked_fill(zero_mask, 0.0)
            out.append(cand_t)
        else:
            out.append(t)
    return out


def _probe_unseen_worker(target_path: str, hw_path: str) -> dict[str, Any]:
    import torch

    try:
        hw = HardwareProfile.from_dict(json.loads(Path(hw_path).read_text(encoding="utf-8")))
        tmod = _load_python_module(target_path, "exaforge_probe_target")
        model, _ = _instantiate_target_model(tmod)
        bench_shapes = list(tmod.get_benchmark_shapes()) if hasattr(tmod, "get_benchmark_shapes") else [{}]
        inputs = _make_unseen_inputs(tmod, bench_shapes[0], "normal", seed=2000)

        with torch.no_grad():
            ref_out = model(*inputs)
            torch.cuda.synchronize()

        in_specs = [
            f"{tuple(t.shape)}:{str(t.dtype).replace('torch.', '')}"
            if isinstance(t, torch.Tensor)
            else f"{type(t).__name__}={t}"
            for t in inputs
        ]
        out_tensors = _flatten_tensors(ref_out)
        out_specs = [f"{tuple(t.shape)}:{str(t.dtype).replace('torch.', '')}" for t in out_tensors]

        params = list(model.named_parameters())
        buffers = list(model.named_buffers())
        param_specs = [
            f"{n}:{tuple(p.shape)}:{str(p.dtype).replace('torch.', '')}"
            for n, p in (params + buffers)[:12]
        ]
        if len(params) + len(buffers) > 12:
            param_specs.append(f"...(+{len(params) + len(buffers) - 12} more)")

        param_bytes = sum(p.numel() * p.element_size() for _, p in params) + sum(
            b.numel() * b.element_size() for _, b in buffers
        )
        in_bytes = sum(t.numel() * t.element_size() for t in _flatten_tensors(inputs))
        out_bytes = sum(t.numel() * t.element_size() for t in out_tensors)
        total_bytes = in_bytes + out_bytes + param_bytes

        # Quick fair baseline timing (TF32 ON, 64MB L2 flush)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        l2_buf = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device="cuda")

        def _bench(fn, warmup=3, iters=12) -> float:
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

        eager_ms = _bench(model)
        try:
            compiled = torch.compile(model, mode="default")
            compile_ms = _bench(compiled)
        except Exception:
            compile_ms = eager_ms

        compile_bw = round((total_bytes / (max(compile_ms, 1e-9) / 1000.0)) / 1e9, 2)
        compile_rf = round(min(100.0, (compile_bw / max(hw.measured_bw_gb_s, 1e-6)) * 100.0), 2)
        return {
            "ok": True,
            "has_parameters": bool(len(params) + len(buffers) > 0),
            "num_params": len(params) + len(buffers),
            "param_mb": round(param_bytes / (1024 * 1024), 3),
            "total_mb": round(total_bytes / (1024 * 1024), 3),
            "input_specs": in_specs,
            "output_specs": out_specs,
            "param_specs": param_specs,
            "eager_ms": eager_ms,
            "compile_ms": compile_ms,
            "compile_bw_gb_s": compile_bw,
            "compile_roofline_pct": compile_rf,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _probe_unseen_subprocess(target_path: Path, hw_path: Path, timeout_s: int = 180) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "exaforge.core.optimizer",
        "--probe",
        "--target-path",
        str(target_path.resolve()),
        "--hw-path",
        str(hw_path.resolve()),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False, env=env)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"ProbeTimeout({timeout_s}s)"}
    marker = "__EXAFORGE_PROBE_JSON__:"
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            return json.loads(line[len(marker):])
    tail = (proc.stderr or proc.stdout)[-800:].strip()
    return {"ok": False, "error": f"ProbeCrash(exit={proc.returncode}): {tail}"}


def _eval_unseen_worker(
    target_path: str,
    candidate_path: str,
    task_id: str,
    candidate_id: str,
    hw_path: str,
) -> dict[str, Any]:
    import torch

    hw = HardwareProfile.from_dict(json.loads(Path(hw_path).read_text(encoding="utf-8")))
    tmod = _load_python_module(target_path, "exaforge_unseen_target")
    cmod = _load_python_module(candidate_path, "exaforge_unseen_cand")

    model, init_args = _instantiate_target_model(tmod)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters()) + sum(
        b.numel() * b.element_size() for b in model.buffers()
    )

    has_shape_fn = hasattr(tmod, "get_benchmark_shapes")
    bench_shapes = list(tmod.get_benchmark_shapes()) if has_shape_fn else [{}]
    hidden_shapes = list(tmod.get_hidden_shapes()) if hasattr(tmod, "get_hidden_shapes") else []

    # 1. Exact FP32 Oracle Correctness Gate (TF32 OFF!)
    #    Two-phase VRAM-hygienic evaluation: run reference -> offload outputs to CPU ->
    #    free GPU -> instantiate & run candidate -> compare on CPU (halves peak VRAM!).
    all_shapes = bench_shapes + hidden_shapes
    dists = ("normal", "uniform_shifted", "extreme")
    max_abs_overall = 0.0
    max_rel_overall = 0.0
    checks_passed = 0

    ref_records: list[tuple[dict[str, int], str, int, str, list[torch.Tensor], list[torch.dtype]]] = []

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        # Phase 1A: collect exact FP32 reference outputs on CPU
        with torch.no_grad():
            for s_idx, shape in enumerate(all_shapes):
                for d_idx, dist in enumerate(dists):
                    seed = 1000 + s_idx * 17 + d_idx
                    used_dist = dist
                    inputs = _make_unseen_inputs(tmod, shape, used_dist, seed=seed)
                    ref = model(*inputs)
                    ref_tensors = _flatten_tensors(ref)
                    if used_dist != "normal" and not all(torch.isfinite(rt).all() for rt in ref_tensors):
                        del ref, ref_tensors, inputs
                        torch.cuda.empty_cache()
                        seed = 1500 + s_idx * 17 + d_idx
                        used_dist = "normal"
                        inputs = _make_unseen_inputs(tmod, shape, used_dist, seed=seed)
                        ref = model(*inputs)
                        ref_tensors = _flatten_tensors(ref)
                    torch.cuda.synchronize()
                    ref_cpus = [rt.detach().cpu().float() for rt in ref_tensors]
                    ref_dtypes = [rt.dtype for rt in ref_tensors]
                    ref_records.append((shape, dist, seed, used_dist, ref_cpus, ref_dtypes))
                    del ref, ref_tensors, inputs
                    torch.cuda.empty_cache()

        # Offload reference model to CPU before constructing candidate so they never double VRAM
        model.cpu()
        torch.cuda.empty_cache()

        cand_fn = _resolve_candidate_callable(cmod, model, init_args)

        # Phase 1B: run candidate & compare against CPU FP32 oracle
        with torch.no_grad():
            for shape, orig_dist, seed, used_dist, ref_cpus, ref_dtypes in ref_records:
                inputs = _make_unseen_inputs(tmod, shape, used_dist, seed=seed)
                cand = cand_fn(*inputs)
                torch.cuda.synchronize()
                cand_tensors = _flatten_tensors(cand)
                cand_cpus = [ct.detach().cpu().float() for ct in cand_tensors]
                del cand, cand_tensors, inputs
                torch.cuda.empty_cache()

                if len(cand_cpus) != len(ref_cpus) or len(ref_cpus) == 0:
                    return EvalResult(
                        task_id=task_id, candidate_id=candidate_id, passed=False,
                        score=0.0, primary_metric=float("inf"),
                        baseline_eager_ms=0.0, baseline_compile_ms=0.0,
                        speedup_vs_eager=0.0, speedup_vs_compile=0.0,
                        roofline_pct=0.0, effective_bw_gb_s=0.0, effective_tflops=0.0,
                        max_abs_err=float("inf"), max_rel_err=float("inf"),
                        niche_key="failed", bottleneck="failed",
                        diagnostics=f"Output arity mismatch on shape={shape}, dist={orig_dist}: got {len(cand_cpus)} tensors vs {len(ref_cpus)}",
                        error="OutputArityMismatch",
                    ).to_dict()

                for rt_cpu, r_dtype, ct_cpu in zip(ref_cpus, ref_dtypes, cand_cpus):
                    if ct_cpu.shape != rt_cpu.shape or not torch.isfinite(ct_cpu).all():
                        return EvalResult(
                            task_id=task_id, candidate_id=candidate_id, passed=False,
                            score=0.0, primary_metric=float("inf"),
                            baseline_eager_ms=0.0, baseline_compile_ms=0.0,
                            speedup_vs_eager=0.0, speedup_vs_compile=0.0,
                            roofline_pct=0.0, effective_bw_gb_s=0.0, effective_tflops=0.0,
                            max_abs_err=float("inf"), max_rel_err=float("inf"),
                            niche_key="failed", bottleneck="failed",
                            diagnostics=f"Shape/NaN failure on shape={shape}, dist={orig_dist}: cand={tuple(ct_cpu.shape)} vs ref={tuple(rt_cpu.shape)}",
                            error="ShapeOrNaNFailure",
                        ).to_dict()
                    diff = (ct_cpu - rt_cpu).abs()
                    ma = float(diff.max().item())
                    mr = float((diff / (rt_cpu.abs() + 1e-5)).max().item())
                    max_abs_overall = max(max_abs_overall, ma)
                    max_rel_overall = max(max_rel_overall, mr)
                    is_low_prec = r_dtype in (torch.float16, torch.bfloat16)
                    atol, rtol = (5e-2, 2e-2) if (is_low_prec or used_dist == "extreme") else (1e-2, 1e-2)
                    if not torch.allclose(ct_cpu, rt_cpu, atol=atol, rtol=rtol):
                        return EvalResult(
                            task_id=task_id, candidate_id=candidate_id, passed=False,
                            score=0.0, primary_metric=float("inf"),
                            baseline_eager_ms=0.0, baseline_compile_ms=0.0,
                            speedup_vs_eager=0.0, speedup_vs_compile=0.0,
                            roofline_pct=0.0, effective_bw_gb_s=0.0, effective_tflops=0.0,
                            max_abs_err=ma, max_rel_err=mr,
                            niche_key="failed", bottleneck="failed",
                            diagnostics=f"Accuracy failed on shape={shape}, dist={orig_dist}: max_abs={ma:.3g}, max_rel={mr:.3g} (atol={atol}, rtol={rtol})",
                            error=f"AccuracyFail(max_abs={ma:.3g})",
                        ).to_dict()
                checks_passed += 1
        del ref_records
    finally:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.empty_cache()

    # 2. L2-Flushed (64 MB) Timing with TF32 ON (strictly serialized: candidate first, then reference)
    l2_buf = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device="cuda")

    def _bench(fn, inputs, warmup=5, iters=20) -> float:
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

    # Time candidate while reference model is still offloaded on CPU
    cand_timings: list[float] = []
    for s_idx, shape in enumerate(bench_shapes):
        inputs = _make_unseen_inputs(tmod, shape, "normal", seed=2000 + s_idx)
        cand_timings.append(_bench(cand_fn, inputs))
        del inputs
        torch.cuda.empty_cache()

    # Release candidate VRAM before moving reference model & torch.compile onto CUDA
    del cand_fn
    torch.cuda.empty_cache()
    model.cuda().eval()
    try:
        compiled_model = torch.compile(model, mode="default")
    except Exception:
        compiled_model = model

    shape_results: list[dict[str, Any]] = []
    for s_idx, shape in enumerate(bench_shapes):
        inputs = _make_unseen_inputs(tmod, shape, "normal", seed=2000 + s_idx)
        with torch.no_grad():
            ref_sample = model(*inputs)
        in_bytes = sum(t.numel() * t.element_size() for t in _flatten_tensors(inputs))
        out_bytes = sum(t.numel() * t.element_size() for t in _flatten_tensors(ref_sample))
        del ref_sample
        total_bytes = in_bytes + out_bytes + param_bytes

        t_eager = _bench(model, inputs)
        try:
            t_compile = _bench(compiled_model, inputs)
        except Exception:
            t_compile = t_eager
        t_cand = cand_timings[s_idx]
        del inputs
        torch.cuda.empty_cache()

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
            f"Verified across {checks_passed} OOD checks: "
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
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False, env=env)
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
            diagnostics=f"Subprocess timed out after {timeout_s}s",
            error=f"SubprocessTimeout({timeout_s}s)",
        )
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
    distill_primitives: bool = True,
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
                "Requested `--backend llm`, but none of GEMINI_API_KEY, GOOGLE_API_KEY, OPENAI_API_KEY, "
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

    # Probe exact live shapes, parameters, and baseline latencies before Gen 1
    baseline_probe = _probe_unseen_subprocess(target_abs, hw_path=hw_path)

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
    if baseline_probe.get("ok"):
        print(
            f"Baseline Probe: Eager={baseline_probe['eager_ms']:.4f}ms | compile={baseline_probe['compile_ms']:.4f}ms | "
            f"DRAM={baseline_probe['total_mb']:.1f}MB ({baseline_probe['compile_roofline_pct']:.1f}% RF) | "
            f"Params={baseline_probe['num_params']} ({baseline_probe['param_mb']:.1f}MB)"
        )
    else:
        print(f"Baseline Probe FAILED: {baseline_probe.get('error')}")
    print("=" * 94)

    if not baseline_probe.get("ok"):
        err_msg = str(baseline_probe.get("error", "ProbeFailed"))
        status = "oom_on_gpu" if "OutOfMemoryError" in err_msg or "out of memory" in err_msg.lower() else "probe_failed"
        report = {
            "schema_version": "exaforge_general_optimize_v3",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "task_id": tid,
            "status": status,
            "backend": resolved_backend,
            "llm_provider": provider if resolved_backend == "llm" else None,
            "target_file": str(target_abs),
            "device_name": hw.device_name,
            "analysis": analysis,
            "baseline_probe": baseline_probe,
            "retrieved_primitives": [p.name for p in relevant_prims],
            "generations_run": 0,
            "best_candidate_id": None,
            "dropin_module_path": None,
            "next_physics_prompt_path": None,
            "transcripts": [],
            "token_usage": {"prompt_tokens": 0, "output_tokens": 0, "thought_tokens": 0, "total_tokens": 0},
            "best_result": None,
            "history": [],
        }
        report_path = data_dir / f"optimize_{tid}_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    existing = ledger.load_candidates(tid)
    gen_offset = max((c.generation for c in existing), default=0)
    archive = IslandArchive.from_candidates(existing, num_islands=4)

    evaluated: list[Candidate] = []
    history_entries: list[dict[str, Any]] = []
    transcript_paths: list[str] = []
    total_usage = {"prompt_tokens": 0, "output_tokens": 0, "thought_tokens": 0, "total_tokens": 0}

    if resolved_backend == "local":
        local_plans = _build_general_local_candidates(target_abs)[:generations]
        for idx, plan in enumerate(local_plans, start=1):
            gen_num = gen_offset + idx
            island_id = int(plan["island_id"])
            cid = f"{tid}_g{gen_num:03d}_i{island_id}"
            code_file = gen_dir / f"{cid}.py"
            code_file.write_text(plan["code"], encoding="utf-8")
            parent_best = archive.best_overall()
            code_audit = inspect_candidate_code(plan["code"])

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
            history_entries.append(
                {
                    "candidate_id": cand.candidate_id,
                    "island_id": cand.island_id,
                    "generation": cand.generation,
                    "hypothesis": cand.hypothesis,
                    "passed": ev.passed,
                    "error": ev.error,
                    "speedup_vs_compile": ev.speedup_vs_compile,
                    "speedup_vs_eager": ev.speedup_vs_eager,
                    "effective_bw_gb_s": ev.effective_bw_gb_s,
                    "roofline_pct": ev.roofline_pct,
                    "code_audit": code_audit,
                }
            )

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
                baseline_probe=baseline_probe,
            )
            print(f"[Gen {gen_num:02d} | Island {island_id} | LLM:{provider}] Synthesizing {cid}...", flush=True)
            t0 = time.perf_counter()
            try:
                model_used, raw_resp, usage = call_llm_api_with_usage(
                    provider, api_key, prompt, model_override=model_override
                )
            except Exception as llm_exc:
                llm_elapsed = round(time.perf_counter() - t0, 2)
                print(f"   -> LLM ERROR ({llm_elapsed}s): {llm_exc}", flush=True)
                ev = EvalResult(
                    task_id=tid, candidate_id=cid, passed=False, score=0.0, primary_metric=float("inf"),
                    baseline_eager_ms=0.0, baseline_compile_ms=0.0, speedup_vs_eager=0.0, speedup_vs_compile=0.0,
                    roofline_pct=0.0, effective_bw_gb_s=0.0, effective_tflops=0.0,
                    max_abs_err=float("inf"), max_rel_err=float("inf"),
                    niche_key="failed", bottleneck="failed",
                    diagnostics=f"LLM API Error: {llm_exc}", error="LLMApiError",
                )
                history_entries.append(
                    {
                        "candidate_id": cid,
                        "island_id": island_id,
                        "generation": gen_num,
                        "hypothesis": f"LLM API failure: {type(llm_exc).__name__}",
                        "passed": False,
                        "error": "LLMApiError",
                        "speedup_vs_compile": 0.0,
                        "speedup_vs_eager": 0.0,
                        "effective_bw_gb_s": 0.0,
                        "roofline_pct": 0.0,
                        "llm_latency_s": llm_elapsed,
                        "code_audit": {"is_custom_kernel": False},
                    }
                )
                continue

            llm_elapsed = round(time.perf_counter() - t0, 2)
            for uk in total_usage:
                total_usage[uk] += int(usage.get(uk, 0))

            code = _extract_python_code(raw_resp)
            code_audit = inspect_candidate_code(code)
            code_file = gen_dir / f"{cid}.py"
            code_file.write_text(code, encoding="utf-8")

            ev = _invoke_unseen_subprocess(
                target_path=target_abs,
                candidate_path=code_file,
                task_id=tid,
                candidate_id=cid,
                hw_path=hw_path,
            )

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
            history_entries.append(
                {
                    "candidate_id": cand.candidate_id,
                    "island_id": cand.island_id,
                    "generation": cand.generation,
                    "hypothesis": cand.hypothesis,
                    "passed": ev.passed,
                    "error": ev.error,
                    "speedup_vs_compile": ev.speedup_vs_compile,
                    "speedup_vs_eager": ev.speedup_vs_eager,
                    "effective_bw_gb_s": ev.effective_bw_gb_s,
                    "roofline_pct": ev.roofline_pct,
                    "llm_latency_s": llm_elapsed,
                    "usage": usage,
                    "code_audit": code_audit,
                }
            )

            # Persist exact unedited audit transcript (prompt + raw LLM output + hermetic verdict)
            t_path = transcript_dir / f"{cid}.json"
            t_path.write_text(
                json.dumps(
                    {
                        "candidate_id": cid,
                        "provider": provider,
                        "model": model_used,
                        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                        "llm_latency_s": llm_elapsed,
                        "usage": usage,
                        "code_audit": code_audit,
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
                tag = "CUSTOM" if code_audit["is_custom_kernel"] else "NON-CUSTOM"
                print(
                    f"   -> PASS [{tag}] | {ev.primary_metric:.4f}ms | {ev.speedup_vs_compile:.3f}x compile / "
                    f"{ev.speedup_vs_eager:.3f}x eager | {ev.effective_bw_gb_s:.1f} GB/s ({ev.roofline_pct:.1f}% RF) "
                    f"| llm={llm_elapsed}s",
                    flush=True,
                )
            else:
                print(f"   -> FAIL ({ev.error}): {ev.diagnostics[-260:]}", flush=True)

    # Self-growing primitive distillation when a verified custom kernel beats torch.compile by >= 1.10x
    best = archive.best_overall()
    distilled_primitive: str | None = None
    if (
        distill_primitives
        and resolved_backend == "llm"
        and best is not None
        and best.eval_result is not None
        and best.eval_result.passed
        and best.eval_result.speedup_vs_compile >= 1.10
    ):
        best_src = Path(best.code_path).read_text(encoding="utf-8") if Path(best.code_path).exists() else ""
        if inspect_candidate_code(best_src).get("is_custom_kernel"):
            prim_name = f"auto_{tid}_{best.candidate_id}"
            existing_names = {p.name for p in ledger.load_primitives()}
            if prim_name not in existing_names:
                gain_pct = round((best.eval_result.speedup_vs_compile - 1.0) * 100.0, 1)
                new_prim = Primitive(
                    name=prim_name,
                    domain="gpu_kernels",
                    description=f"Auto-distilled on {tid}: {best.hypothesis} ({best.eval_result.speedup_vs_compile:.2f}x compile, {best.eval_result.roofline_pct:.1f}% RF)",
                    observed_gain_pct=gain_pct,
                    source_candidate_id=best.candidate_id,
                    tags=list(dict.fromkeys(analysis.get("detected_ops", [])[:6] + ["auto_distilled", "fusion"])),
                )
                ledger.register_primitive(new_prim)
                distilled_primitive = prim_name

    # Always emit the exact next-generation silicon-physics prompt for external agents / API continuation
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
        baseline_probe=baseline_probe,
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
            + "\n"
        )
        dropin_path.write_text(dropin_code, encoding="utf-8")

    best_audit = (
        inspect_candidate_code(Path(best.code_path).read_text(encoding="utf-8"))
        if (best and Path(best.code_path).exists())
        else None
    )

    report = {
        "schema_version": "exaforge_general_optimize_v3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task_id": tid,
        "status": "completed",
        "backend": resolved_backend,
        "llm_provider": provider if resolved_backend == "llm" else None,
        "target_file": str(target_abs),
        "device_name": hw.device_name,
        "analysis": analysis,
        "baseline_probe": baseline_probe,
        "retrieved_primitives": [p.name for p in relevant_prims],
        "distilled_primitive": distilled_primitive,
        "generations_run": len(evaluated),
        "best_candidate_id": best.candidate_id if best else None,
        "best_code_audit": best_audit,
        "dropin_module_path": str(dropin_path) if best else None,
        "next_physics_prompt_path": str(next_prompt_path),
        "transcripts": transcript_paths,
        "token_usage": total_usage,
        "best_result": best.eval_result.to_dict() if (best and best.eval_result) else None,
        "history": history_entries,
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
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--target-path", type=str)
    parser.add_argument("--candidate-path", type=str)
    parser.add_argument("--task-id", type=str)
    parser.add_argument("--candidate-id", type=str)
    parser.add_argument("--hw-path", type=str)
    args = parser.parse_args()

    if args.probe:
        res = _probe_unseen_worker(target_path=args.target_path, hw_path=args.hw_path)
        print("__EXAFORGE_PROBE_JSON__:" + json.dumps(res))
        return 0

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
