#!/usr/bin/env python3
"""Automated Zero-Smoke Unit-Bucketed Numeric & Claims Auditor for EXAFORGE docs.

Hardened CI Gate (P0-1b — closes Bar Raiser A1–A7 & B1–B8):
- Pre-processes text BEFORE any check: NFKC, strips HTML comments (<!--...-->),
  HTML tags, zero-width spaces (U+200B..U+200D, U+FEFF), &nbsp;, and markdown markup.
- Bounded ±0.5 ULP numeric matching: tol = min(0.5 * 10^-dec, 1% of ref); rejects
  coarse x ratios (<=1 decimal) unless prefixed by ~/≈ and within 1% of an audited value.
- Full unit coverage including text aliases (tokens per second, tok/sec, times, -fold,
  milliseconds, ns, µs/us, GiB, MiB, TFLOPS, por ciento, veces, Spanish thousands
  5.999,9 & decimal commas 3,7x, numeric ranges) AND markdown table header inheritance.
- Hardware/library transplant guard: any paragraph citing H100/H200/B200/GB200/vLLM/Marlin
  with metrics MUST carry an explicit roadmap/target/unavailable disclaimer in that paragraph.
- Inverted g029_i3 autonomous-discovery guard with decimal-safe sentence splitting.
- Strict PPL quality-superiority guard (no loose negation window).
- Audits ALL root *.md files by default (9/9 docs; zero unguarded root markdown files).

Usage:
    python3 -I scripts/audit_docs_vs_json.py                   # audits all root *.md
    python3 -I scripts/audit_docs_vs_json.py README.md

Exit codes:
    0 -> All checked files passed strict ULP JSON verification and claim linting.
    1 -> One or more unverified numbers, debunked claims, or missing disclosures found.
"""

from __future__ import annotations

import json
import math
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

# Explicit exclusions for root *.md discovery (non-project agent harness files only)
EXCLUDED_ROOT_DOCS: set[str] = {"AGENTS.md", "CLAUDE.md"}

# Sub-keys that hold noisy raw trial arrays or unreferenced grid-search internals
SKIP_COLLECTION_KEYS: set[str] = {
    "per_shape",
    "timing_details",
    "candidates",
    "ttft_trials_ms",
    "decode_tok_per_sec_trials",
    "raw_latencies_ms",
}


def discover_root_markdown_docs() -> list[Path]:
    return sorted(
        p for p in ROOT.glob("*.md") if p.is_file() and p.name not in EXCLUDED_ROOT_DOCS
    )


def _load_json(rel_path: str) -> dict[str, Any]:
    p = ROOT / rel_path
    if not p.exists():
        raise FileNotFoundError(f"Missing required audited JSON: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def load_ground_truth() -> dict[str, dict[str, Any]]:
    return {
        "a100_7b_m1": _load_json("data/a100/hf_real_llm_qwen25_7b_m1_nvidia_a100_sxm4_40gb.json"),
        "a100_7b_m4": _load_json("data/a100/hf_real_llm_qwen25_7b_m4_nvidia_a100_sxm4_40gb.json"),
        "rtx5060_15b": _load_json(
            "data/hf_real_llm_qwen_qwen2_5_1_5b_instruct_nvidia_geforce_rtx_5060_laptop_gpu.json"
        ),
        "rtx5060_15b_k3_sym": _load_json(
            "data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json"
        ),
        "a100_80gb_int4": _load_json("data/a100/datacenter_int4_sweep_nvidia_a100_sxm4_80gb.json"),
        "rtx5060_int4": _load_json(
            "data/datacenter_int4_sweep_nvidia_geforce_rtx_5060_laptop_gpu.json"
        ),
        "a100_40gb_70b": _load_json("data/a100/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json"),
        "a100_80gb_verified": _load_json("data/a100/verified_report_nvidia_a100_sxm4_80gb.json"),
        "rtx5060_verified": _load_json("data/verified_report_v1.json"),
        "a100_80gb_e2e_cg": _load_json("data/a100/e2e_cg_nvidia_a100_sxm4_80gb.json"),
        "a100_80gb_e2e": _load_json("data/a100/e2e_benchmark_nvidia_a100_sxm4_80gb.json"),
        "rtx5060_e2e": _load_json("data/e2e_benchmark_v1.json"),
        "rtx5060_prod_int4": _load_json("data/production_int4_comparison.json"),
        "a100_80gb_prod_int4": _load_json("data/a100/production_int4_nvidia_a100_sxm4_80gb.json"),
        "rtx5060_local_opt": _load_json("data/optimize_opt_unseen_gemma3_softcap_attn_report.json"),
        "blind_kb": _load_json("data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json"),
        # P0-3 A100-SXM4-40GB K1-K3 audited artifacts (commit b280269)
        "a100_k1_k3_verdict": _load_json("data/a100_k1_k3/k1_k3_verdict_nvidia_a100_sxm4_40gb.json"),
        "a100_k1_k2_showdown": _load_json("data/a100_k1_k3/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json"),
        "a100_k3_m1": _load_json("data/a100_k1_k3/hf_real_llm_k3_m1_nvidia_a100_sxm4_40gb.json"),
        "a100_k3_m4": _load_json("data/a100_k1_k3/hf_real_llm_k3_m4_nvidia_a100_sxm4_40gb.json"),
        "a100_k1_k3_verified": _load_json("data/a100_k1_k3/verified_report_max_autotune_nvidia_a100_sxm4_40gb.json"),
    }


def _collect_bucketed(
    obj: Any,
    buckets: dict[str, set[float]],
    parent_key: str = "",
    in_speedup_dict: bool = False,
) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)) and math.isfinite(obj):
        v = float(obj)
        k = parent_key.lower()
        if "tok_per_sec" in k or "tokens_per_sec" in k:
            buckets["tok/s"].add(v)
        elif k.endswith("_ms") or k in ("tpot_ms", "ttft_ms", "primary_metric"):
            buckets["ms"].add(v)
        elif k.endswith("_us"):
            buckets["us"].add(v)
        elif k.endswith("_mb") or "vram_mb" in k or "l2_flush_mb" in k:
            buckets["MB"].add(v)
        elif k == "vram_gb":
            buckets["GB"].add(v)
        elif "bw_gb_s" in k:
            buckets["GB/s"].add(v)
        elif "tflops" in k:
            buckets["TFLOPS"].add(v)
        elif k.endswith("_pct") or "rf_pct" in k or "roofline_pct" in k:
            buckets["%"].add(v)
        elif k == "pass_rate":
            buckets["%"].add(v * 100.0 if v <= 1.0 else v)
        elif (
            (in_speedup_dict and k not in ("shapes_included", "shapes_total", "expected_total_shapes", "shapes_won"))
            or "speedup" in k
            or "geomean_vs_" in k
            or k.startswith("vs_")
            or k.startswith("ratio_vs_")
            or k == "compression_ratio"
        ):
            buckets["x"].add(v)
    elif isinstance(obj, dict):
        for child_k, child_v in obj.items():
            ck = child_k.lower()
            if ck in SKIP_COLLECTION_KEYS:
                continue
            child_is_speedup = in_speedup_dict or any(
                tag in ck for tag in ("speedup", "geomean_exaforge_speedup", "exaforge_cg_speedups")
            )
            _collect_bucketed(child_v, buckets, child_k, child_is_speedup)
    elif isinstance(obj, list):
        for item in obj:
            _collect_bucketed(item, buckets, parent_key, in_speedup_dict)


def _compute_qwen25_15b_torchao_k_pad_metrics(sym: dict[str, Any]) -> tuple[float, float, float, float]:
    """Compute Qwen2.5-1.5B INT4 byte ratio from torchao 0.18 find_multiple(K, 1024)."""
    shapes = [
        (1536, 1536),
        (256, 1536),
        (256, 1536),
        (1536, 1536),
        (8960, 1536),
        (8960, 1536),
        (1536, 8960),
    ]
    n_layers = 28
    exa_int4_bytes = 0
    ao_int4_bytes = 0
    for n, k in shapes:
        k_pad = ((k + 1023) // 1024) * 1024
        exa_int4_bytes += n_layers * (n * k // 2 + n * (k // 128) * 4)
        ao_int4_bytes += n_layers * (n * k_pad // 2 + n * (k_pad // 128) * 4)
    pad_overhead_pct = round((ao_int4_bytes / exa_int4_bytes - 1.0) * 100.0, 1)  # 24.4%
    lm_head_bytes = 151936 * 1536 * 2  # tied FP16/BF16 lm_head (~445.1 MiB)
    lm_head_mb = round(lm_head_bytes / (1024 * 1024), 1)
    byte_ratio = round((ao_int4_bytes + lm_head_bytes) / (exa_int4_bytes + lm_head_bytes), 3)  # 1.146x
    measured = sym["exaforge_cg_speedups"]["vs_torchao_int4_cudagraph"]
    residual_kernel_ratio = round(measured / byte_ratio, 2)  # 1.05x
    return pad_overhead_pct, byte_ratio, residual_kernel_ratio, lm_head_mb


def build_unit_buckets(gt: dict[str, dict[str, Any]]) -> dict[str, set[float]]:
    buckets: dict[str, set[float]] = {
        "tok/s": set(),
        "ms": set(),
        "us": set(),
        "MB": set(),
        "GB": set(),
        "GB/s": set(),
        "TFLOPS": set(),
        "%": set(),
        "x": set(),
    }
    for name, data in gt.items():
        if name in ("a100_80gb_int4", "rtx5060_int4"):
            for k in ("hardware_profile", "summary"):
                if k in data:
                    _collect_bucketed(data[k], buckets, k)
        elif name in ("a100_80gb_verified", "rtx5060_verified"):
            for k in ("hardware_profile", "verifier_config", "public_reference_sota", "summaries"):
                if k in data:
                    _collect_bucketed(data[k], buckets, k)
            for r in data.get("results", []):
                bw = r.get("effective_bw_gb_s")
                if isinstance(bw, (int, float)) and math.isfinite(bw):
                    buckets["GB/s"].add(float(bw))
        elif name == "a100_k1_k3_verified":
            for k in ("hardware_profile", "verifier_config", "public_reference_sota"):
                if k in data:
                    _collect_bucketed(data[k], buckets, k)
            for sk in ("all_15", "kernelbench_10"):
                if sk in data.get("summaries", {}):
                    _collect_bucketed(data["summaries"][sk], buckets, sk)
            for r in data.get("results", []):
                bw = r.get("effective_bw_gb_s")
                if isinstance(bw, (int, float)) and math.isfinite(bw):
                    buckets["GB/s"].add(float(bw))
        elif name == "a100_k1_k3_verdict":
            for k in ("K1_marlin", "K2_timing_torchao", "K3_prefill", "m4_decode_tok_per_sec", "reproduce_15_max_autotune"):
                if k in data:
                    _collect_bucketed(data[k], buckets, k)
            for k in ("K1_marlin", "K2_timing_torchao"):
                gci = data.get(k, {}).get("geomean_ci95", {})
                for gk in ("geomean", "ci95_low", "ci95_high"):
                    if isinstance(gci.get(gk), (int, float)):
                        buckets["x"].add(float(gci[gk]))
        elif name == "a100_k1_k2_showdown":
            for k in (
                "hardware_profile",
                "peak_exaforge_bw_gb_s",
                "peak_exaforge_rf_pct",
                "geomean_exaforge_speedup_vs",
                "timing_protocol",
            ):
                if k in data:
                    _collect_bucketed(data[k], buckets, k, "speedup" in k)
            for bkey, gci in data.get("geomean_exaforge_speedup_ci95_vs", {}).items():
                if isinstance(gci, dict):
                    if isinstance(gci.get("geomean"), (int, float)):
                        buckets["x"].add(float(gci["geomean"]))
                    if bkey in ("vllm_marlin_int4", "torchao_int4_compile"):
                        for gk in ("ci95_low", "ci95_high"):
                            if isinstance(gci.get(gk), (int, float)):
                                buckets["x"].add(float(gci[gk]))
            for sh in data.get("shapes", []):
                for bk in ("exaforge_run_kernel", "vllm_marlin_int4", "torchao_int4_compile"):
                    binfo = sh.get("backends", {}).get(bk, {})
                    if isinstance(binfo, dict):
                        for mk, bname in (("bw_gb_s", "GB/s"), ("roofline_pct", "%"), ("graph_ms", "ms")):
                            if isinstance(binfo.get(mk), (int, float)):
                                buckets[bname].add(float(binfo[mk]))
                sp = sh.get("exaforge_speedup_vs", {})
                if isinstance(sp, dict):
                    mv = sp.get("vllm_marlin_int4")
                    if isinstance(mv, (int, float)) and math.isfinite(mv):
                        buckets["x"].add(float(mv))
                    tv = sp.get("torchao_int4_compile")
                    if isinstance(tv, (int, float)) and math.isfinite(tv) and (tv < 1.0 or tv >= 1.25):
                        buckets["x"].add(float(tv))
        elif name == "a100_40gb_70b":
            for k in ("hardware_profile", "peak_exaforge_bw_gb_s", "peak_exaforge_rf_pct", "geomean_exaforge_speedup_vs"):
                if k in data:
                    _collect_bucketed(data[k], buckets, k, "speedup" in k)
            for sh in data.get("shapes", []):
                sp = sh.get("exaforge_speedup_vs", {})
                if isinstance(sp, dict):
                    for sv in sp.values():
                        if isinstance(sv, (int, float)) and math.isfinite(sv) and sv < 1.0:
                            buckets["x"].add(float(sv))
                if "exaforge_bw_gb_s" in sh:
                    buckets["GB/s"].add(float(sh["exaforge_bw_gb_s"]))
        elif name == "rtx5060_prod_int4":
            for k in ("hardware_profile", "summary"):
                if k in data:
                    _collect_bucketed(data[k], buckets, k)
        elif name == "a100_80gb_prod_int4":
            if "hardware_profile" in data:
                _collect_bucketed(data["hardware_profile"], buckets, "hardware_profile")
            s = data.get("summary", {})
            for sk in ("exaforge_mean_bw_gb_s", "exaforge_mean_roofline_pct"):
                if sk in s:
                    _collect_bucketed(s[sk], buckets, sk)
            tg = s.get("geomean_exaforge_speedup_vs", {}).get("aten_tinygemm_int4")
            if isinstance(tg, (int, float)):
                buckets["x"].add(float(tg))
        elif name == "rtx5060_local_opt":
            if "best_result" in data:
                _collect_bucketed(data["best_result"], buckets, "best_result")
        elif name == "blind_kb":
            for k in ("totals", "generation_curve"):
                if k in data:
                    _collect_bucketed(data[k], buckets, k)
            for t in data.get("tasks", []):
                if t.get("task_id") == "kb_blind_l3_001":
                    for tk in ("speedup_vs_compile", "speedup_vs_eager", "effective_bw_gb_s"):
                        if tk in t and isinstance(t[tk], (int, float)):
                            _collect_bucketed(t[tk], buckets, tk)
                    best_cid = t.get("best_candidate_id")
                    for h in t.get("history", []):
                        if h.get("candidate_id") == best_cid and isinstance(h.get("effective_bw_gb_s"), (int, float)):
                            buckets["GB/s"].add(float(h["effective_bw_gb_s"]))
        else:
            _collect_bucketed(data, buckets)

    # Derived values directly computed from audited A100-40GB Qwen2.5-7B M=1 JSON
    m1 = gt["a100_7b_m1"]["backends"]
    buckets["x"].add(round(m1["hf_fp16"]["vram_mb"] / m1["exaforge_int4"]["vram_mb"], 2))  # 2.66x
    buckets["MB"].add(round(m1["exaforge_int4"]["vram_mb"] - m1["hf_torchao_int4"]["vram_mb"], 1))  # 395.1 MB
    buckets["MB"].add(round(m1["exaforge_int4"]["vram_mb"] - m1["hf_bitsandbytes_nf4"]["vram_mb"], 1))  # 131.4 MB
    buckets["x"].add(
        round(
            m1["exaforge_int4"]["cudagraph"]["ttft_ms"]
            / m1["hf_torchao_int4"]["cudagraph"]["ttft_ms"],
            2,
        )
    )  # 3.86x

    # Derived values directly computed from audited RTX 5060 Qwen2.5-1.5B JSONs
    r15 = gt["rtx5060_15b"]["backends"]
    buckets["x"].add(round(r15["hf_fp16"]["vram_mb"] / r15["exaforge_int4"]["vram_mb"], 2))  # 2.51x
    buckets["MB"].add(round(r15["hf_torchao_int4"]["vram_mb"] - r15["exaforge_int4"]["vram_mb"], 1))  # 324.4 MB

    sym = gt["rtx5060_15b_k3_sym"]
    sym_b = sym["backends"]
    buckets["x"].add(round(sym_b["hf_fp16"]["vram_mb"] / sym_b["exaforge_int4"]["vram_mb"], 2))  # 2.52x
    buckets["MB"].add(round(sym_b["hf_torchao_int4"]["vram_mb"] - sym_b["exaforge_int4"]["vram_mb"], 1))  # 168.3 MB
    buckets["x"].add(round(1.0 / sym["kill_criteria_eval"]["K3_prefill"]["ratio_vs_torchao"], 2))  # 3.16x
    buckets["%"].add(round((sym["kill_criteria_eval"]["K3_prefill"]["ratio_vs_fp16"] - 1.0) * 100.0, 1))  # 7.0%
    buckets["%"].add(
        round(
            (sym_b["exaforge_int4"]["ppl_delta_vs_fp16"] / sym_b["hf_fp16"]["perplexity"]) * 100.0,
            1,
        )
    )  # 16.1%

    pad_pct, byte_ratio, residual_ratio, lm_head_mb = _compute_qwen25_15b_torchao_k_pad_metrics(sym)
    buckets["%"].add(pad_pct)  # 24.4%
    buckets["x"].update({byte_ratio, round(byte_ratio, 2), residual_ratio})  # 1.146x, 1.15x, 1.05x
    buckets["MB"].add(lm_head_mb)  # 445.1 MB

    # Derived values directly computed from audited A100-40GB K3 symmetric Qwen2.5-7B M=1 JSON (commit b280269)
    k3m1 = gt["a100_k3_m1"]
    k3b = k3m1["backends"]
    buckets["x"].add(round(k3b["hf_fp16"]["vram_mb"] / k3b["exaforge_int4"]["vram_mb"], 2))  # 2.67x
    buckets["MB"].add(round(k3b["hf_torchao_int4"]["vram_mb"] - k3b["exaforge_int4"]["vram_mb"], 1))  # 324.8 MB
    buckets["MB"].add(round(k3b["exaforge_int4"]["vram_mb"] - k3b["hf_bitsandbytes_nf4"]["vram_mb"], 1))  # 110.4 MB
    buckets["x"].add(round(1.0 / k3m1["kill_criteria_eval"]["K3_prefill"]["ratio_vs_torchao"], 2))  # 7.31x
    buckets["%"].add(round((k3m1["kill_criteria_eval"]["K3_prefill"]["ratio_vs_fp16"] - 1.0) * 100.0, 1))  # 28.2%
    buckets["%"].add(round(gt["a100_k1_k3_verdict"]["K1_marlin"]["geomean_ci95"]["geomean"] * 100.0, 1))  # 90.3%
    buckets["%"].add(round((1.0 - gt["a100_k1_k3_verdict"]["K1_marlin"]["geomean_ci95"]["geomean"]) * 100.0, 1))  # 9.7% gap to Marlin

    # Explicit non-benchmark hardware / protocol / grant constants
    buckets["%"].update({0.0, 20.0, 95.0})  # 0% equity, GCP Y2 20%, 95% CI
    buckets["MB"].add(64.0)  # 64 MB L2 cache flush
    buckets["GB"].update({8.0, 40.0, 80.0})  # Nominal GPU VRAM classes
    buckets["us"].add(1.024)  # CUDA Event 1.024 µs clock tick granularity
    return buckets


def _normalize_raw_text(text: str) -> str:
    """Strip hidden HTML comments, zero-width chars, &nbsp;, HTML tags, and NFKC normalize."""
    t = unicodedata.normalize("NFKC", text)
    # Remove HTML comments BEFORE any check (defeats hidden disclosure smuggling)
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.DOTALL)
    # Replace HTML non-breaking spaces and raw NBSP
    t = re.sub(r"&nbsp;", " ", t, flags=re.IGNORECASE)
    t = t.replace("\u00a0", " ")
    # Remove zero-width characters (U+200B..U+200D, U+FEFF)
    t = re.sub(r"[\u200b-\u200d\ufeff]", "", t)
    # Strip HTML tags (e.g., <b>999.9</b>, <br>) -> space
    t = re.sub(r"</?[A-Za-z][^>]*>", " ", t)
    return t


def _strip_markdown_inline(s: str) -> str:
    """Strip inline markdown delimiters (` * ~~ and boundary _) without breaking snake_case."""
    out = re.sub(r"[`*]", "", s)
    out = out.replace("~~", "")
    out = re.sub(r"(?<!\w)_|_(?!\w)", "", out)
    return out


def _parse_number_and_decimals(raw: str) -> tuple[float, int]:
    """Parse EN (1,171.7), ES thousands+comma (5.999,9), or ES decimal comma (7,3 / 3,7)."""
    s = raw.strip().lstrip("+-~≈")
    # Spanish thousands with decimal comma: 5.999,9 or 1.234.567,89
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+,\d+", s):
        s = s.replace(".", "").replace(",", ".")
    # Spanish decimal comma without dot: 7,3 or 3,75 or 99,9
    elif "," in s and "." not in s and re.fullmatch(r"\d+,\d{1,2}", s):
        s = s.replace(",", ".")
    else:
        s = s.replace(",", "")
    decimals = len(s.split(".", 1)[1]) if "." in s else 0
    return abs(float(s)), decimals


def _matches_bucket(
    val: float,
    bucket: set[float],
    decimals: int | None = None,
    bucket_key: str = "",
    has_approx_prefix: bool = False,
) -> bool:
    """Bounded ±0.5 ULP matching (B1): tol = min(0.5 * 10^-dec, 1% of ref).

    For `x` ratios with <=1 decimal place, reject coarse rounded claims (e.g. `10x`, `5x`,
    `2.3x`) unless explicitly prefixed with `~`/`≈` and within 1% of an audited reference.
    """
    if bucket_key == "x" and decimals is not None and decimals <= 1 and not has_approx_prefix:
        return False

    ulp_tol = (0.0005 if decimals is None else 0.5 * (10.0 ** (-decimals)))
    for ref in bucket:
        rel_cap = 0.01 * abs(ref) if ref != 0.0 else 0.0
        tol = min(ulp_tol, rel_cap) + 1e-9
        if abs(val - ref) <= tol:
            return True
    return False


# Strict forbidden claims evaluated on normalized paragraph text.
FORBIDDEN_PARAGRAPH_PATTERNS: list[tuple[str, str]] = [
    (
        r"5,?976\s*MB",
        "Debunked VRAM claim: JSON shows hf_torchao_int4.vram_mb = 5075.0 MB (NOT 5,976 MB).",
    ),
    (
        r"506\s*MB\s*(?:less|smaller|menos)",
        "Debunked VRAM claim: EXAFORGE (5,470.1 MB) is 395.1 MB LARGER than torchao (5,075.0 MB).",
    ),
    (
        r"5,?551\s*MB",
        "Debunked VRAM claim: JSON shows hf_bitsandbytes_nf4.vram_mb = 5338.7 MB (NOT 5,551 MB).",
    ),
    (
        r"24\.4\s*ms",
        "Debunked TTFT claim: JSON shows hf_fp16.cudagraph.ttft_ms = 37.35 ms (NOT 24.4 ms).",
    ),
    (
        r"74\.1\s*ms",
        "Debunked TTFT claim: JSON shows hf_bitsandbytes_nf4.cudagraph.ttft_ms = 70.3 ms (NOT 74.1 ms).",
    ),
    (
        r"1,?135\s*GB/s",
        "Unbacked bandwidth claim: 1,135 GB/s does NOT exist in A100-80GB JSON (mean graph BW = 597.86 GB/s).",
    ),
    (
        r"68\.4%\s*(?:HBM2e|RF|Roofline)",
        "Unbacked roofline claim: 68.4% HBM2e does NOT exist in A100-80GB JSON.",
    ),
    (
        r"beating\s+torch\.compile\(torchao\)\s+on\s+every\s+GPU",
        "Misleading claim: on A100-40GB 70B M=1, EXAFORGE lost to torchao_int4_compile (0.947x, 0.932x).",
    ),
    (
        r"7B/8B/70B",
        "Mislabelled shape class: N=11008 in marlin_70b_showdown is Llama-2-7B width, not Llama-3-8B (14336).",
    ),
    (
        r"Llama-3-8B\s+FFN\s*\([^)]*11,?008",
        "Mislabelled shape: N=11008 is Llama-2-7B FFN; Llama-3-8B FFN uses N=14336.",
    ),
    (
        r"\$\s*\d+(?:\.\d+)?\s*[BT]\b",
        "Frozen TAM hype (War-Room 2026-12-01): remove billion/trillion market-size hype ($...B / $...T).",
    ),
    (
        r"AlphaEvolve",
        "Frozen hype narrative (War-Room 2026-12-01): do not pitch AlphaEvolve while blind KB geomean is 0.8511x.",
    ),
    (
        r"\b(?:verified|audited)\b[^.\n]{0,40}\bFP4\b|\bFP4\b[^.\n]{0,40}\b(?:verified|audited)\b|INT4/FP4\s+(?:GPU\s+)?inference\s+runtime",
        "Unverified FP4 claim: repo has NO custom FP4 kernel; keep FP4/NVFP4 strictly in roadmap/future targets.",
    ),
    (
        r"263\.8\s*tok(?:ens?)?/s|782\.7\s*tok(?:ens?)?/s|12\.22\s*[×xX]|10\.57\s*[×xX]",
        "Stale Blackwell E2E numbers: superseded by audited data/e2e_benchmark_v1.json.",
    ),
    (
        r"11\.93\s*[×xX]|248\.1\s*GB/s",
        "Unbacked prefill microbenchmark claim: 11.93x / 248.1 GB/s do NOT exist in any JSON artifact under data/.",
    ),
    (
        r"373\.0\s*GB/s|15\.98\s*[×xX]",
        "Unbacked MoE microbenchmark claim: 373.0 GB/s / 15.98x do NOT exist in any JSON artifact under data/.",
    ),
    (
        r"(?:not|no)\s+(?:expert[- ]written|hand[- ]engineered|escrito\s+por\s+expertos)",
        "Contradicts Bar Raiser provenance audit: g029_i3 is expert-written (parent_id=null in data/ledger.jsonl:113).",
    ),
    (
        r"parent_id\s*[:=]\s*null[^;\n]{0,40}(?:bug|error)",
        "Contradicts Bar Raiser provenance audit: do not excuse g029_i3 parent_id=null as a ledger bug.",
    ),
    (
        r"(?:asymmetr\w*|asimetr\w*)[^.\n]{0,35}(?:false|rumou?r|myth|identical|not\s+used)|(?:false|rumou?r|myth)[^.\n]{0,35}(?:asymmetr|asimetr)|lm_head\s+(?:was\s+kept\s+identical|quantized\s+identically)|both\s+runtimes\s+quantized\s+lm_head\s+identically",
        "Contradicts Bar Raiser audit: do not deny historical A100 lm_head asymmetry in commit 69ae2e3.",
    ),
    (
        r"padding[^;\n]{0,65}(?:negligib\w*|irrelevan\w*|immaterial|insignifican\w*|despreciable|no\s+importa)|(?:100\s*%|pure(?:ly)?|puro)\s*kernel\s*(?:win|victoria)",
        "Contradicts Bar Raiser audit: do not minimize torchao K%1024 padding (+24.4% -> ~1.15x of 1.201x).",
    ),
]

# B2: Unbenchmarked hardware guard (paragraph-level) + K1 Marlin honest-reporting guard
UNBENCHMARKED_HW_RE = re.compile(
    r"\b(?:H100|H200|B200|GB200)\b", re.IGNORECASE
)
MARLIN_ENTITY_RE = re.compile(
    r"\b(?:vLLM|Marlin)\b", re.IGNORECASE
)
ROADMAP_OR_UNAVAILABLE_RE = re.compile(
    r"(?:roadmap|target|objetivo|planned|queued|pendiente|pending|available\s*[:=]\s*false|unavailable|no\s+disponible|zero\s+h100|0\s+h100|not\s+yet\s+benchmarked|\[hip[oó]tesis\]|scripts/k1_k3_cloud_suite|runbook|next\s+milestone|\bk1\b|\bk2\b|\bk3\b|kill\s+criteri)",
    re.IGNORECASE,
)
# Stricter disclaimer regex for vLLM/Marlin paragraphs: excludes k1/k2/k3/target/objetivo
MARLIN_ROADMAP_OR_UNAVAILABLE_RE = re.compile(
    r"(?:roadmap|planned|queued|pendiente|pending|available\s*[:=]\s*false|unavailable|no\s+disponible|not\s+yet\s+benchmarked|\[hip[oó]tesis\]|scripts/k1_k3_cloud_suite|runbook|next\s+milestone)",
    re.IGNORECASE,
)
K1_MARLIN_HONEST_RE = re.compile(
    r"(?:k1\s*[:=-]?\s*kill(?!\s+criteri)|0\.9034|0\.9031|0\.903|90\.3%|1/7\s*shapes|loses?\s+to\s+(?:vllm\s+)?marlin|pierde\s+contra\s+(?:vllm\s+)?marlin|slower\s+than\s+(?:vllm\s+)?marlin|trailing\s+(?:vllm\s+)?marlin)",
    re.IGNORECASE,
)
MARLIN_FALSE_WIN_RE = re.compile(
    r"(?:beats?|outperforms?|faster\s+than|quicker\s+(?:than|vs\.?|versus)|edges?\s+out|tops?|wins?\s+(?:k1\s+)?(?:over|against|vs\.?|versus)|speedup\s+over|vence\s+a|supera\s+a|le\s+gana\s+a|gana\s+(?:a|contra)|m[aá]s\s+(?:r[aá]pido|veloz)\s+que)\s+(?:the\s+|repacked\s+)?(?:vllm(?:\s+0\.\d+\.\d+)?(?:\s+marlin)?|marlin)\b",
    re.IGNORECASE,
)
MARLIN_NEGATION_BEFORE_RE = re.compile(
    r"\b(?:not|no|never|fails?\s+to|doesn't|does\s+not|cannot|can't|without|sin|ni)\s*$",
    re.IGNORECASE,
)
MARLIN_GLOBAL_WIN_RE = re.compile(
    r"(?:every\s+other\s+shape|every\s+shape|all\s+shapes|globally|overall|across\s+(?:all|the|our)|en\s+todos?\s+los\s+shapes|globalmente)",
    re.IGNORECASE,
)

# B3: Inverted g029_i3 / generic INT4 kernel autonomous-discovery detector (sentence-level, decimal-safe)
KERNEL_SUBJECT_RE = re.compile(
    r"(?:g029_i3|g025_i3|fused_int4_marlin_killer|fused_int4_mma"
    r"|(?:winning\s+|fused\s+|INT4\s+|CUDA\s+PTX\s+)?(?:dequant[- ]?)?GEMV\s+kernel"
    r"|INT4\s+(?:PTX\s+)?kernel|CUDA\s+PTX\s+(?:INT4\s+)?kernel"
    r"|\d+(?:\.\d+)?x[- ]faster\s+kernel)",
    re.IGNORECASE,
)
AUTONOMOUS_CLAIM_RE = re.compile(
    r"(?:autonomously\s+(?:discovered|evolved|synthesized|created|generated|invented)"
    r"|discovered\s+autonomously|self[- ]evolved|self[- ]discovered"
    r"|autonomous\s+discovery\s+of|emerged\s+from[^,;]{0,40}evolution"
    r"|evolutionary\s+(?:search|loop)\s+(?:found|discovered|evolved|synthesized)"
    r"|AI\s+agents?\s+(?:invented|discovered|evolved|generated)"
    r"|agentes\s+de\s+IA|hallado\s+por|generado\s+por\s+(?:la\s+)?IA"
    r"|EXAFORGE\s+(?:evolved|discovered|descubri[oó]|evolucion[oó]|invent[oó])"
    r"|descubierto\s+(?:aut[oó]nomamente|de\s+forma\s+aut[oó]noma)"
    r"|evolucionado\s+(?:aut[oó]nomamente|de\s+forma\s+aut[oó]noma)"
    r"|zero\s+human\s+edits|sin\s+intervenci[oó]n\s+humana)",
    re.IGNORECASE,
)
EXPLICIT_PROHIBITION_RE = re.compile(
    r"(?:not\s+autonomously|no\s+autonomous\s+lineage|sin\s+linaje\s+aut[oó]nomo|prohibid\w*|bloqueo\s+.*aut[oó]nom|retir\w*\s+.*aut[oó]nom)",
    re.IGNORECASE,
)

# B4: Strict PPL superiority detector (no loose negation window!)
PPL_TOPIC_RE = re.compile(r"\b(?:PPL|perplexit\w*|perplejid\w*)\b", re.IGNORECASE)
PPL_COMPARE_TARGET_RE = re.compile(r"\b(?:FP16|quality|calidad)\b", re.IGNORECASE)
PPL_COMPARATIVE_RE = re.compile(
    r"\b(?:better|lower|improv\w*|beats?|inferior|menor|mejor|supera|gana|below|best)\b|wins?\s+on\s+quality|higher\s+quality|calidad\s+superior",
    re.IGNORECASE,
)
PPL_AFFIRMATIVE_SUPERIORITY_RE = re.compile(
    r"(?:better\s+(?:PPL|perplexit\w*)|improves?\s+(?:PPL|perplexit\w*)|wins?\s+on\s+quality"
    r"|beats?\s+FP16\s+(?:PPL|perplexit\w*)|(?:is\s+)?lower\s+than\s+FP16"
    r"|inferior\s+a\s+la\s+de\s+FP16|menor\s+que\s+FP16|higher\s+quality\s+than\s+FP16"
    r"|calidad\s+superior|\(best!?\))",
    re.IGNORECASE,
)

# B6: Broadened number + unit regex (EN, ES thousands 5.999,9, ES decimal comma 3,7, ranges, text aliases)
NUM_TOKEN = r"(?:\d{1,3}(?:\.\d{3})+,\d+|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)"
UNIT_TOKEN = (
    r"(?:tokens?\s+per\s+second|tok(?:ens?)?/sec\b|tok(?:ens?)?/s\b"
    r"|TB/s\b|GB/s\b|TFLOPs?\b|GiB\b|MiB\b|GB(?!\s*/)\b|MB\b"
    r"|milliseconds?\b|ms\b|[µμu]s\b|ns\b"
    r"|por\s+ciento\b|percent\b|%"
    r"|veces\b|times\b|-fold\b|×|[xX]\b)"
)
METRIC_RANGE_OR_SINGLE_RE = re.compile(
    rf"(?<![A-Za-z0-9_/-])([~≈]?)\s*([+-]?{NUM_TOKEN})(?:\s*[-–—]\s*([~≈]?)\s*([+-]?{NUM_TOKEN}))?\s*({UNIT_TOKEN})",
    re.IGNORECASE,
)

# B1: Strict Kill-Criterion threshold line matcher (removed generic `rule`!)
KILL_CRITERION_THRESHOLD_LINE_RE = re.compile(
    r"(?:kill\s+criteri\w*|criterio\s+[bc]\b|\bk3\b)",
    re.IGNORECASE,
)

BARE_NUM_RE = re.compile(rf"(?<![A-Za-z0-9_/-])([~≈]?)\s*([+-]?{NUM_TOKEN})(?![A-Za-z0-9_/-])")


def verify_ground_truth_sanity(gt: dict[str, dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    m1 = gt["a100_7b_m1"]["backends"]
    if abs(m1["exaforge_int4"]["cudagraph"]["decode_tok_per_sec"] - 140.8) > 0.1:
        errors.append("Ground truth mismatch: A100-40GB Qwen2.5-7B M=1 decode_tok_per_sec != 140.8")
    if abs(m1["hf_torchao_int4"]["vram_mb"] - 5075.0) > 0.5:
        errors.append("Ground truth mismatch: A100-40GB torchao vram_mb != 5075.0")
    if abs(m1["exaforge_int4"]["cudagraph"]["ttft_ms"] - 221.03) > 0.5:
        errors.append("Ground truth mismatch: A100-40GB EXAFORGE CG ttft_ms != 221.03")
    bkb = gt["blind_kb"]["totals"]
    if abs(bkb["geomean_vs_compile"] - 0.8511) > 0.001:
        errors.append("Ground truth mismatch: blind_kb geomean_vs_compile != 0.8511")
    sym = gt["rtx5060_15b_k3_sym"]
    if abs(sym["backends"]["exaforge_int4"]["cudagraph"]["decode_tok_per_sec"] - 114.27) > 0.1:
        errors.append("Ground truth mismatch: P0-2 symmetric RTX 5060 EXAFORGE decode != 114.27")
    if abs(sym["backends"]["hf_torchao_int4"]["cudagraph"]["decode_tok_per_sec"] - 95.18) > 0.1:
        errors.append("Ground truth mismatch: P0-2 symmetric RTX 5060 torchao decode != 95.18")
    if abs(sym["kill_criteria_eval"]["K3_prefill"]["exaforge_cg_ttft_ms"] - 101.87) > 0.1:
        errors.append("Ground truth mismatch: P0-2 symmetric RTX 5060 EXAFORGE TTFT != 101.87")

    # P0-3 A100-40GB K1-K3 sanity checks (commit b280269)
    kv = gt["a100_k1_k3_verdict"]
    if kv["verdicts"]["K1_marlin"] != "KILL" or kv["verdicts"]["K2_timing_torchao"] != "PASS" or kv["verdicts"]["K3_prefill"] != "PASS":
        errors.append("Ground truth mismatch: P0-3 A100 K1-K3 verdicts unexpected.")
    if abs(kv["K1_marlin"]["geomean_ci95"]["geomean"] - 0.9034) > 0.001:
        errors.append("Ground truth mismatch: P0-3 K1 Marlin geomean != 0.9034")
    if abs(kv["K2_timing_torchao"]["geomean_ci95"]["geomean"] - 1.0487) > 0.001:
        errors.append("Ground truth mismatch: P0-3 K2 torchao geomean != 1.0487")
    if abs(kv["K3_prefill"]["exaforge_cg_ttft_ms"] - 56.83) > 0.1:
        errors.append("Ground truth mismatch: P0-3 K3 A100 EXAFORGE TTFT != 56.83")
    if abs(gt["a100_k3_m1"]["backends"]["exaforge_int4"]["cudagraph"]["decode_tok_per_sec"] - 119.03) > 0.1:
        errors.append("Ground truth mismatch: P0-3 K3 A100 M=1 decode != 119.03")
    if abs(gt["a100_k3_m4"]["backends"]["exaforge_int4"]["cudagraph"]["decode_tok_per_sec"] - 362.53) > 0.1:
        errors.append("Ground truth mismatch: P0-3 K3 A100 M=4 decode != 362.53")
    if abs(gt["a100_k1_k3_verified"]["summaries"]["all_15"]["geomean_speedup_vs_compile"] - 1.9979) > 0.001:
        errors.append("Ground truth mismatch: P0-3 A100 15-op max-autotune-best geomean != 1.9979")

    ledger_path = ROOT / "data/ledger.jsonl"
    if not ledger_path.exists():
        errors.append("Missing data/ledger.jsonl for g029_i3 lineage check.")
    else:
        g29_entries = [
            json.loads(ln)
            for ln in ledger_path.read_text(encoding="utf-8").splitlines()
            if "fused_int4_dequant_gemv_g029_i3" in ln
        ]
        if not g29_entries:
            errors.append("Missing fused_int4_dequant_gemv_g029_i3 entry in data/ledger.jsonl.")
        elif g29_entries[-1].get("parent_id") is not None:
            errors.append("Unexpected g029_i3 parent_id != null in data/ledger.jsonl; update audit rules.")
    return errors


def _split_paragraphs_with_lines(lines: list[str]) -> list[tuple[int, int, str]]:
    """Group non-empty lines into normalized paragraphs: (start_line, end_line, text)."""
    paras: list[tuple[int, int, str]] = []
    buf: list[str] = []
    start_line = 1
    for idx, line in enumerate(lines, start=1):
        if not line.strip():
            if buf:
                joined = _strip_markdown_inline(" ".join(buf))
                paras.append((start_line, idx - 1, joined))
                buf = []
        else:
            if not buf:
                start_line = idx
            buf.append(line.strip())
    if buf:
        joined = _strip_markdown_inline(" ".join(buf))
        paras.append((start_line, len(lines), joined))
    return paras


def _normalize_unit(raw_unit: str) -> tuple[str, float]:
    """Map matched unit token to (bucket_key, multiplier)."""
    ul = re.sub(r"\s+", " ", raw_unit.strip().lower())
    if ul in ("tok/s", "tok/sec", "token/s", "tokens/s", "token/sec", "tokens/sec", "token per second", "tokens per second"):
        return "tok/s", 1.0
    if ul == "tb/s":
        return "GB/s", 1000.0
    if ul == "gb/s":
        return "GB/s", 1.0
    if ul in ("gb", "gib"):
        return "GB", 1.0
    if ul in ("mb", "mib"):
        return "MB", 1.0
    if ul in ("ms", "millisecond", "milliseconds"):
        return "ms", 1.0
    if ul in ("µs", "μs", "us"):
        return "us", 1.0
    if ul == "ns":
        return "us", 0.001
    if ul in ("tflop", "tflops"):
        return "TFLOPS", 1.0
    if ul in ("%", "percent", "por ciento"):
        return "%", 1.0
    return "x", 1.0  # x, X, ×, veces, times, -fold


def _infer_table_header_unit(header_cell: str) -> str | None:
    """Infer column unit from a markdown table header cell (B6)."""
    hc = header_cell.lower()
    if re.search(r"\b(?:tok(?:ens?)?/s|tok/sec|tokens?\s+per\s+second)\b", hc):
        return "tok/s"
    if re.search(r"\b(?:gb/s|bandwidth)\b", hc) and "bw" in hc or "gb/s" in hc:
        return "GB/s"
    if re.search(r"\b(?:ms|milliseconds?)\b", hc):
        return "ms"
    if re.search(r"\b(?:mb|mib)\b", hc):
        return "MB"
    if re.search(r"\b(?:gb|gib)\b", hc) and "gb/s" not in hc:
        return "GB"
    if re.search(r"\btflops?\b", hc):
        return "TFLOPS"
    if "%" in hc or "roofline" in hc:
        return "%"
    if re.search(r"\b(?:speedup|ratio)\b", hc) and "decode" not in hc and "vram" not in hc:
        return "x"
    return None


def audit_markdown_file(path: Path, gt: dict[str, dict[str, Any]]) -> tuple[list[str], int]:
    raw_text = path.read_text(encoding="utf-8")
    norm_text = _normalize_raw_text(raw_text)
    text_clean = _strip_markdown_inline(norm_text)
    text_lower = text_clean.lower()
    lines = norm_text.splitlines()
    paragraphs = _split_paragraphs_with_lines(lines)
    violations: list[str] = []
    buckets = build_unit_buckets(gt)
    checked_metrics = 0
    observed_metrics: list[tuple[float, str, int]] = []
    line_has_metric: set[int] = set()

    # 1. Line-level unit-bucketed numeric verification with bounded ±0.5 ULP + table header inheritance (B1, B6)
    table_col_units: list[str | None] | None = None
    in_table = False

    for idx, line in enumerate(lines, start=1):
        cleaned = _strip_markdown_inline(line)
        is_threshold_line = bool(KILL_CRITERION_THRESHOLD_LINE_RE.search(cleaned))
        stripped = cleaned.strip()

        # Track markdown tables for column-header unit inheritance (B6)
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(re.fullmatch(r"[:\-\s]+", c) for c in cells if c):
                in_table = True
                continue
            if not in_table:
                table_col_units = [_infer_table_header_unit(c) for c in cells]
                continue
            # Data row inside a table: check bare numeric cells inheriting column unit
            if table_col_units is not None:
                for col_i, cell in enumerate(cells):
                    if col_i >= len(table_col_units) or table_col_units[col_i] is None:
                        continue
                    # Only apply inherited unit if cell has NO explicit unit of its own
                    if METRIC_RANGE_OR_SINGLE_RE.search(cell):
                        continue
                    col_unit = table_col_units[col_i]
                    for bm in BARE_NUM_RE.finditer(cell):
                        approx = bool(bm.group(1))
                        raw_num = bm.group(2)
                        val, dec = _parse_number_and_decimals(raw_num)
                        checked_metrics += 1
                        observed_metrics.append((val, col_unit, idx))
                        line_has_metric.add(idx)
                        if not _matches_bucket(val, buckets[col_unit], dec, col_unit, approx):
                            violations.append(
                                f"{path.name}:{idx}: Unverified table metric `{raw_num}` (inherited column `{col_unit}`) not found in audited JSON bucket.\n"
                                f"    > {line.strip()}"
                            )
        else:
            in_table = False
            table_col_units = None

        # Explicit numeric+unit matches on every line
        for m in METRIC_RANGE_OR_SINGLE_RE.finditer(cleaned):
            approx1, raw_first, approx2, raw_second, raw_unit = (
                bool(m.group(1)),
                m.group(2),
                bool(m.group(3)),
                m.group(4),
                m.group(5),
            )
            after = cleaned[m.end() : m.end() + 24].lower()
            bucket_key, scale = _normalize_unit(raw_unit)

            # Only skip explicit repetition counts (NOT a100/h100/nvidia/gpu!)
            if bucket_key == "x" and raw_unit.lower() not in ("veces", "times", "-fold") and re.match(
                r"\s*(?:trials?|replays?|rounds?|rondas?|shapes?)\b", after
            ):
                continue

            pairs = [(raw_first, approx1)] + ([(raw_second, approx2)] if raw_second is not None else [])
            for raw_num, is_approx in pairs:
                val, dec = _parse_number_and_decimals(raw_num)
                scaled_val = val * scale
                if scale == 1000.0:
                    scaled_dec = max(0, dec - 3)
                elif scale == 0.001:
                    scaled_dec = dec + 3
                else:
                    scaled_dec = dec
                checked_metrics += 1
                observed_metrics.append((scaled_val, bucket_key, idx))
                line_has_metric.add(idx)

                # B1: Allow Kill Criterion B (1.05x) and C (1.50x) ONLY on explicit Kill-Criterion lines
                if bucket_key == "x" and is_threshold_line and (
                    abs(scaled_val - 1.5) <= 0.005 or abs(scaled_val - 1.05) <= 0.005
                ):
                    continue

                if not _matches_bucket(scaled_val, buckets[bucket_key], scaled_dec, bucket_key, is_approx):
                    violations.append(
                        f"{path.name}:{idx}: Unverified metric `{raw_num} {raw_unit}` not found in audited `{bucket_key}` JSON bucket (bounded ±0.5 ULP).\n"
                        f"    > {line.strip()}"
                    )

    # 2. Paragraph-level forbidden patterns + B2/B3/B4/cross-hw checks
    for p_start, p_end, para in paragraphs:
        para_lower = para.lower()
        para_has_metric = any(ln in line_has_metric for ln in range(p_start, p_end + 1))

        for pattern, reason in FORBIDDEN_PARAGRAPH_PATTERNS:
            if re.search(pattern, para, flags=re.IGNORECASE):
                violations.append(f"{path.name}:{p_start}: {reason}\n    > {para[:180]}")

        # B2: Unbenchmarked hardware guard (H100, H200, B200, GB200)
        if UNBENCHMARKED_HW_RE.search(para) and para_has_metric:
            if not ROADMAP_OR_UNAVAILABLE_RE.search(para):
                violations.append(
                    f"{path.name}:{p_start}: Unverified H100/H200/B200/GB200 claim: paragraph cites metrics alongside unbenchmarked hardware without explicit roadmap/target/unavailable disclaimer.\n"
                    f"    > {para[:180]}"
                )

        # B2b: vLLM / Marlin guard — allows honest K1 KILL reporting (0.9034x, 1/7 shapes, shape 1 = 1.081x)
        # while strictly blocking false-win claims over vLLM Marlin EVEN WITHOUT metrics in the paragraph.
        if MARLIN_ENTITY_RE.search(para):
            fw = MARLIN_FALSE_WIN_RE.search(para)
            if fw is not None:
                before_fw = para[max(0, fw.start() - 20) : fw.start()]
                is_negated = bool(MARLIN_NEGATION_BEFORE_RE.search(before_fw))
                is_scoped_shape1 = bool(
                    K1_MARLIN_HONEST_RE.search(para)
                    and re.search(r"(?:only\s+on\s+shape\s*1|solo\s+en\s+shape\s*1|1/7\s*shapes)", para_lower)
                    and "1.081" in para
                    and not MARLIN_GLOBAL_WIN_RE.search(para)
                )
                if not is_negated and not is_scoped_shape1:
                    violations.append(
                        f"{path.name}:{p_start}: False vLLM/Marlin win claim: audited A100-40GB K1 result is KILL (0.9034x, 95% CI [0.9031, 0.9035], 1/7 shapes won).\n"
                        f"    > {para[:180]}"
                    )
            elif para_has_metric and not MARLIN_ROADMAP_OR_UNAVAILABLE_RE.search(para) and not K1_MARLIN_HONEST_RE.search(para):
                violations.append(
                    f"{path.name}:{p_start}: Uncontextualized vLLM/Marlin claim: paragraph cites metrics alongside vLLM/Marlin without explicit K1 KILL (0.9034x) or roadmap/unavailable context.\n"
                    f"    > {para[:180]}"
                )

        # B1/cross-hardware: Qwen2.5-7B was only run on A100-40GB (max 8.431x), never A100-80GB or 11.159x
        if ("qwen2.5-7b" in para_lower or "qwen25_7b" in para_lower) and para_has_metric:
            for ln_i in range(p_start, p_end + 1):
                ln_low = lines[ln_i - 1].lower()
                if ("qwen2.5-7b" in ln_low or "qwen25_7b" in ln_low) and "a100-80gb" in ln_low and not ROADMAP_OR_UNAVAILABLE_RE.search(ln_low):
                    violations.append(
                        f"{path.name}:{ln_i}: Cross-hardware mismatch: Qwen2.5-7B was audited on A100-40GB (NOT A100-80GB).\n"
                        f"    > {lines[ln_i - 1].strip()[:180]}"
                    )
            if "moe" not in para_lower and "e2e" not in para_lower:
                para_x_vals = [v for v, u, ln in observed_metrics if u == "x" and p_start <= ln <= p_end]
                if any(v > 8.5 for v in para_x_vals):
                    violations.append(
                        f"{path.name}:{p_start}: Cross-benchmark speedup transplant: Qwen2.5-7B max audited speedup is 8.431x (found >8.5x in paragraph).\n"
                        f"    > {para[:180]}"
                    )

        # B3: Inverted autonomous-discovery attribution guard (decimal-safe sentence split)
        sentences = [s.strip() for s in re.split(r"(?<!\d)\.(?!\d)|;", para) if s.strip()]
        for sent in sentences:
            if KERNEL_SUBJECT_RE.search(sent) and AUTONOMOUS_CLAIM_RE.search(sent):
                if not EXPLICIT_PROHIBITION_RE.search(sent):
                    violations.append(
                        f"{path.name}:{p_start}: Forbidden autonomous-discovery claim (B3): "
                        f"g029_i3 has parent_id=null in data/ledger.jsonl:113 (expert-written, verified by EXAFORGE).\n"
                        f"    > {sent[:180]}"
                    )

        # B4: Strict PPL superiority guard (no loose negation window!)
        if PPL_TOPIC_RE.search(para) and PPL_COMPARE_TARGET_RE.search(para) and PPL_COMPARATIVE_RE.search(para):
            has_noise_caveat = bool(re.search(r"\b(?:noise|ruido)\b", para_lower))
            has_affirmative_superiority = bool(PPL_AFFIRMATIVE_SUPERIORITY_RE.search(para))
            # Check if affirmative superiority is NOT explicitly negated right in front (e.g. "NOT superior quality")
            if has_affirmative_superiority:
                m_aff = PPL_AFFIRMATIVE_SUPERIORITY_RE.search(para)
                assert m_aff is not None
                before = para[max(0, m_aff.start() - 10) : m_aff.start()].lower()
                if not re.search(r"\b(?:not|no)\s+$", before):
                    violations.append(
                        f"{path.name}:{p_start}: Misleading PPL quality superiority claim (B4): "
                        f"INT4 PPL < FP16 on ~150 tokens is small-sample noise, NOT quality superiority.\n"
                        f"    > {para[:180]}"
                    )
            elif not has_noise_caveat:
                # Allow honest reporting of higher/worse INT4 PPL (e.g. "bnb NF4 had lower PPL" is OK only if noise/directional caveat is present; flag missing noise caveat when comparing vs FP16)
                if "fp16" in para_lower and not re.search(r"(?:comparable|worse|higher\s+ppl|Δppl|\+6\.28)", para_lower):
                    violations.append(
                        f"{path.name}:{p_start}: PPL comparison vs FP16 without explicit small-sample noise caveat (B4).\n"
                        f"    > {para[:180]}"
                    )

    # Helper checks for proximity-triggered disclosures (A2)
    has_tok_near = lambda target, tol: any(
        u == "tok/s" and abs(v - target) <= tol for v, u, _ in observed_metrics
    )
    has_pct_near = lambda target, tol: any(
        u == "%" and abs(v - target) <= tol for v, u, _ in observed_metrics
    )

    # 3. Proximity & keyword-triggered mandatory honest disclosures (A2, B5 — evaluated on stripped visible text only!)
    cites_a100_7b_hist = (
        "hf_real_llm_qwen25_7b_m1" in text_lower
        or has_tok_near(140.8, 1.5)
        or "5,470" in text_clean
        or "5470.1" in text_clean
        or "1.182" in text_clean
    )
    if cites_a100_7b_hist:
        if "221.03" not in text_clean:
            violations.append(
                f"{path.name}: Cites historical A100-40GB Qwen2.5-7B without disclosing audited M=1 CG TTFT (221.03 ms)."
            )
        if "5,075" not in text_clean and "5075" not in text_clean:
            violations.append(
                f"{path.name}: Cites historical A100-40GB Qwen2.5-7B without disclosing audited torchao VRAM (5,075.0 MB vs EXAFORGE 5,470.1 MB)."
            )
        if "0.941" not in text_clean or ("0.940" not in text_clean and "0.9395" not in text_clean):
            violations.append(
                f"{path.name}: Cites historical Qwen2.5-7B without disclosing logit cosine vs FP16 (0.9411 vs torchao 0.9395/0.940)."
            )
        has_valid_lm_head_asymmetry = any(
            re.search(
                r"(?:lm_head[^.;]{0,60}(?:asymmetr|asimetr|unquantiz)|(?:asymmetr\w*|asimetr\w*)[^.;]{0,40}lm_head|torchao[^.;]{0,40}(?:quantiz\w*|cuantiz\w*)[^.;]{0,25}lm_head)",
                p.lower(),
            )
            and not re.search(
                r"(?:asymmetr\w*[^.;]{0,35}(?:false|rumou?r|myth|identical)|lm_head[^.;]{0,35}identical)",
                p.lower(),
            )
            for _, _, p in paragraphs
        )
        if not has_valid_lm_head_asymmetry:
            violations.append(
                f"{path.name}: Cites historical A100-40GB Qwen2.5-7B (commit 69ae2e3) without disclosing lm_head asymmetry (torchao quantized lm_head while EXAFORGE kept it unquantized)."
            )
        if not re.search(r"\b(?:noise|ruido)\b", text_lower) or "150" not in text_clean:
            violations.append(
                f"{path.name}: Cites historical A100-40GB Qwen2.5-7B PPL without disclosing that INT4 < FP16 on ~150 tokens is small-sample noise."
            )

    cites_a100_k3_7b = (
        "hf_real_llm_k3_m1" in text_lower
        or has_tok_near(119.03, 0.05)
        or has_tok_near(99.06, 0.5)
    )
    if cites_a100_k3_7b:
        if "56.83" not in text_clean or "415.5" not in text_clean:
            violations.append(
                f"{path.name}: Cites P0-3 symmetric A100-40GB Qwen2.5-7B without disclosing K3 512t TTFT (56.83 ms vs torchao 415.50 ms)."
            )
        if not re.search(r"(?:without\s+torch\.compile|sin\s+torch\.compile)", text_lower):
            violations.append(
                f"{path.name}: Cites P0-3 symmetric A100-40GB Qwen2.5-7B without disclosing torchao ran with CUDA Graph without torch.compile."
            )
        if "bf16" not in text_lower and "bfloat16" not in text_lower:
            violations.append(
                f"{path.name}: Cites P0-3 symmetric A100-40GB Qwen2.5-7B without disclosing BF16 (torchao) vs FP16 (EXAFORGE) compute dtype."
            )
        if "git_dirty" not in text_lower and "b280269" not in text_lower and "3278cae8" not in text_lower:
            violations.append(
                f"{path.name}: Cites P0-3 symmetric A100-40GB Qwen2.5-7B without disclosing provenance (commit `b280269`, `git_dirty: true`, `source_tree_sha256`)."
            )

    cites_a100_7b_m4 = "hf_real_llm_qwen25_7b_m4" in text_lower or has_tok_near(536.51, 2.0)
    if cites_a100_7b_m4:
        if "238.93" not in text_clean:
            violations.append(
                f"{path.name}: Cites Qwen2.5-7B M=4 (~536.5 tok/s) without disclosing M=4 CG TTFT (238.93 ms) and FP16-only comparison."
            )

    if "g029_i3" in text_clean:
        g29_lines = [i for i, ln in enumerate(lines, start=1) if "g029_i3" in ln]
        prov_re = re.compile(
            r"(?:parent_id\s*[:=]\s*null|expert[- ]written|hand[- ]engineered|escrito\s+por\s+expertos|sin\s+linaje\s+aut[oó]nomo|no\s+autonomous\s+lineage)",
            re.IGNORECASE,
        )
        has_local_prov = False
        for gl in g29_lines:
            win = "\n".join(lines[max(0, gl - 13) : min(len(lines), gl + 12)])
            if prov_re.search(win) and not re.search(r"(?:not|no)\s+(?:expert[- ]written|hand[- ]engineered|escrito\s+por\s+expertos)", win, re.I):
                has_local_prov = True
                break
        if not has_local_prov:
            violations.append(
                f"{path.name}: Cites `g029_i3` without disclosing provenance nearby (`parent_id=null` in `data/ledger.jsonl:113`, expert-written / verified by EXAFORGE)."
            )

    cites_p02_sym = (
        "hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060" in text_lower
        or has_tok_near(114.27, 1.5)
        or has_tok_near(95.18, 1.0)
    )
    if cites_p02_sym:
        if (
            not re.search(r"(?:find_multiple|k\s*%\s*1024|1024)", text_lower)
            or "24.4" not in text_clean
            or ("1.15" not in text_clean and "1.146" not in text_clean)
            or "1.05" not in text_clean
        ):
            violations.append(
                f"{path.name}: Cites P0-2 symmetric RTX 5060 (~114.27 tok/s) without disclosing torchao 0.18 K->1024 padding (+24.4% INT4 bytes, ~1.15x of 1.201x, ~1.05x kernel+fusion)."
            )
        if not re.search(r"(?:without\s+torch\.compile|sin\s+torch\.compile)", text_lower):
            violations.append(
                f"{path.name}: Cites P0-2 symmetric RTX 5060 without explicitly disclosing torchao ran with CUDA Graph without torch.compile."
            )
        if "bf16" not in text_lower and "bfloat16" not in text_lower:
            violations.append(
                f"{path.name}: Cites P0-2 symmetric RTX 5060 without disclosing BF16 (torchao) vs FP16 (EXAFORGE) compute dtype."
            )
        if "95.17" not in text_clean or "321.88" not in text_clean or "101.87" not in text_clean:
            violations.append(
                f"{path.name}: Cites P0-2 symmetric RTX 5060 without disclosing K-C TTFT (101.87 ms vs FP16 95.17 ms [+7.0% parity] and torchao tinygemm 321.88 ms)."
            )
        if "memory_allocated" not in text_lower and "weight-only" not in text_lower and "solo pesos" not in text_lower:
            violations.append(
                f"{path.name}: Cites P0-2 symmetric RTX 5060 without disclosing VRAM is post-load weight-only memory_allocated (excluding KV cache/activations)."
            )
        if "git_dirty" not in text_lower and "14183b7" not in text_lower:
            violations.append(
                f"{path.name}: Cites P0-2 symmetric RTX 5060 without disclosing provenance (`git_dirty: true` pre-commit, anchored to commit `14183b7`)."
            )

    if "data/a100/marlin_70b_showdown" in text_clean or "954.26" in text_clean or "1.261" in text_clean:
        if "0.947" not in text_clean or "0.932" not in text_clean:
            violations.append(
                f"{path.name}: Cites historical A100-40GB 70B sweep without disclosing M=1 losses vs torchao_int4_compile (0.947x Attn, 0.932x FFN)."
            )
        if (
            "available: false" not in text_lower
            and "available=false" not in text_lower
            and "unavailable" not in text_lower
            and "no disponible" not in text_lower
        ):
            violations.append(
                f"{path.name}: Cites historical 70B sweep without disclosing vLLM Marlin was unavailable (ModuleNotFoundError: requests)."
            )

    if "data/a100_k1_k3/marlin_70b_showdown" in text_clean or "1,207.8" in text_clean or "1207.8" in text_clean or "1.0487" in text_clean:
        if "0.9034" not in text_clean and "0.903" not in text_clean:
            violations.append(
                f"{path.name}: Cites P0-3 A100-40GB K2 PASS (1.0487x / 1,207.8 GB/s) without disclosing K1 KILL vs vLLM Marlin (0.9034x, 1/7 shapes)."
            )
        if not re.search(r"(?:\bkill\b|1/7)", text_lower):
            violations.append(
                f"{path.name}: Cites P0-3 A100-40GB K1-K2 showdown without disclosing K1 KILL status (1/7 shapes won vs vLLM Marlin)."
            )

    if "verified_report_nvidia_a100_sxm4_80gb" in text_clean or "verified_report_v1" in text_clean or "2.25" in text_clean:
        if 'mode="default"' not in text_clean and "mode='default'" not in text_clean and "mode=default" not in text_clean:
            violations.append(
                f"{path.name}: Cites historical verifier torch.compile speedup without disclosing verifier.py:184 used mode='default' (not max-autotune)."
            )

    cites_blind_kb = (
        "blind_kb_12x3_gemini3_rtx5060" in text_lower
        or has_pct_near(88.9, 0.6)
        or ("blind" in text_lower and "kernelbench" in text_lower and any(u == "%" for _, u, _ in observed_metrics))
    )
    if cites_blind_kb:
        if "0.8511" not in text_clean and "0.851" not in text_clean:
            violations.append(
                f"{path.name}: Cites blind KernelBench pass rate without disclosing geomean_vs_compile = 0.8511x (1/9 beating compile, 11.42% mean RF)."
            )

    # 4. Require minimum substance (prevents trivial stub files)
    if checked_metrics == 0:
        violations.append(f"{path.name}: Document contains 0 numeric metrics to verify.")

    # 5. Verify referenced relative project file paths exist on disk
    for match in re.finditer(r"`((?:data|scripts|exaforge|tests)/[A-Za-z0-9_./-]+\.(?:json|py|sh))`", raw_text):
        rel = match.group(1)
        if not (ROOT / rel).exists():
            violations.append(f"{path.name}: Referenced file does not exist on disk: `{rel}`")

    return violations, checked_metrics


def main(argv: list[str]) -> int:
    gt = load_ground_truth()
    gt_errs = verify_ground_truth_sanity(gt)
    if gt_errs:
        print("GROUND TRUTH SANITY ERROR:")
        for e in gt_errs:
            print(f"  - {e}")
        return 1

    if argv:
        targets = [Path(arg) if Path(arg).is_absolute() else (ROOT / arg) for arg in argv]
    else:
        targets = discover_root_markdown_docs()

    total_violations = 0
    for target in targets:
        if not target.exists():
            print(f"[ERROR] File not found: {target}")
            total_violations += 1
            continue
        violations, n_checked = audit_markdown_file(target, gt)
        label = target.relative_to(ROOT) if target.is_relative_to(ROOT) else target
        if violations:
            print(f"[FAIL] {label} ({len(violations)} issues; {n_checked} unit-bucketed metrics scanned):")
            for v in violations:
                print(f"  - {v}")
            total_violations += len(violations)
        else:
            print(
                f"[PASS] {label} (0 violations; {n_checked}/{n_checked} unit-bucketed metrics verified against data/*.json)"
            )

    return 1 if total_violations > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
