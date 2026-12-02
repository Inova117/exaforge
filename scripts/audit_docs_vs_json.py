#!/usr/bin/env python3
"""Automated Zero-Smoke Unit-Bucketed Numeric & Claims Auditor for EXAFORGE docs.

Hardened CI Gate (P0-1b — closes Bar Raiser A1–A7):
- Precision-aware ±0.5 ULP numeric matching (determined by displayed decimal places).
- Summary/headline-only JSON bucket extraction (skips raw per-trial arrays, per_shape
  sub-arrays, timing_details, and intermediate candidate grid sweeps).
- Broadened unit coverage: tok/s, tokens/s, ms, µs/us, MB, GB, GB/s, TB/s, %, x/X/×,
  veces, Spanish decimal commas (3,7x / 7,3 veces), and numeric ranges (1.2-4.8x).
- Proximity & keyword-triggered mandatory disclosures (cannot be bypassed by rounding).
- Paragraph-normalized (multiline & markdown-stripped) ES/EN forbidden-claim linting
  for g029_i3 autonomous-discovery attribution, PPL quality claims, and H100/H200/B200/GB200.

Usage:
    python3 -I scripts/audit_docs_vs_json.py                   # audits all 7 flagship docs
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
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

FLAGSHIP_DOCS: list[str] = [
    "GRANTS_SUBMISSION_PACK.md",
    "README.md",
    "INVESTOR_MEMO.md",
    "APPLICATIONS_PACK.md",
    "FUNDING_PLAYBOOK.md",
    "REPORT_V2.md",
    "THESIS.md",
]

# Sub-keys that hold noisy raw trial arrays or unreferenced grid-search internals
SKIP_COLLECTION_KEYS: set[str] = {
    "per_shape",
    "timing_details",
    "candidates",
    "ttft_trials_ms",
    "decode_tok_per_sec_trials",
    "raw_latencies_ms",
}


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
        elif k.endswith("_mb") or "vram_mb" in k or "l2_flush_mb" in k:
            buckets["MB"].add(v)
        elif k == "vram_gb":
            buckets["GB"].add(v)
        elif "bw_gb_s" in k:
            buckets["GB/s"].add(v)
        elif k.endswith("_pct") or "rf_pct" in k or "roofline_pct" in k:
            buckets["%"].add(v)
        elif k == "pass_rate":
            buckets["%"].add(v * 100.0 if v <= 1.0 else v)
        elif (
            in_speedup_dict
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
            # Only treat nested dict entries as speedups when explicitly inside a speedup mapping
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
        # 4-bit weights (0.5 B/elem) + FP16/BF16 scale & zero-point per group_size=128 (4 B / 128 elem)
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
        "%": set(),
        "x": set(),
    }
    for name, data in gt.items():
        # For large datacenter sweeps, collect summary + hardware_profile only (skip per-shape noise)
        if name in ("a100_80gb_int4", "rtx5060_int4"):
            for k in ("hardware_profile", "summary"):
                if k in data:
                    _collect_bucketed(data[k], buckets, k)
        elif name in ("a100_80gb_verified", "rtx5060_verified"):
            for k in ("hardware_profile", "verifier_config", "public_reference_sota", "summaries"):
                if k in data:
                    _collect_bucketed(data[k], buckets, k)
            # Only collect per-task effective bandwidth (GB/s) from results, not 60 unreferenced speedups
            for r in data.get("results", []):
                bw = r.get("effective_bw_gb_s")
                if isinstance(bw, (int, float)) and math.isfinite(bw):
                    buckets["GB/s"].add(float(bw))
        elif name == "a100_40gb_70b":
            # Collect summary + peak BW/RF + documented per-shape losses (< 1.0) vs torchao_int4_compile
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
            # Failure-study JSON (untouched 26-SM g025_i3 on 108-SM A100): collect BW/RF + tinygemm transfer loss only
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

    # Explicit non-benchmark hardware / protocol / grant constants (NO blanket 1.5x wildcard!)
    buckets["%"].update({0.0, 20.0, 95.0})  # 0% equity, GCP Y2 20%, 95% CI
    buckets["MB"].add(64.0)  # 64 MB L2 cache flush
    buckets["GB"].update({8.0, 40.0, 80.0})  # Nominal GPU VRAM classes (RTX 5060 8GB, A100 40GB/80GB)
    buckets["us"].add(1.024)  # CUDA Event 1.024 µs clock tick granularity
    return buckets


def _parse_number_and_decimals(raw: str) -> tuple[float, int]:
    """Parse EN (1,171.7 / 140.8) or ES decimal comma (7,3 / 3,7) and return (abs_val, decimals)."""
    s = raw.strip().lstrip("+-")
    # Spanish decimal comma: digits,1-2 digits with no dot (e.g., 7,3 or 3,75), NOT thousands like 5,470
    if "," in s and "." not in s and re.fullmatch(r"\d+,\d{1,2}", s):
        s = s.replace(",", ".")
    else:
        s = s.replace(",", "")
    if "." in s:
        decimals = len(s.split(".", 1)[1])
    else:
        decimals = 0
    return abs(float(s)), decimals


def _matches_bucket(val: float, bucket: set[float], decimals: int | None = None) -> bool:
    """Precision-aware ±0.5 ULP matching based on the number of displayed decimal places."""
    if decimals is None:
        # Fallback for direct callers without raw decimal count
        tol = 0.0005 + 1e-9
    else:
        tol = 0.5 * (10.0 ** (-decimals)) + 1e-9
    for ref in bucket:
        if abs(val - ref) <= tol:
            return True
    return False


# Strict forbidden claims evaluated on normalized paragraph text (multiline + markdown-stripped).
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
        r"(?:\d+(?:[.,]\d+)?\s*(?:tok(?:ens?)?/s|TB/s|GB/s|ms|[µu]s|%|veces|[×xX])\b[^.\n]{0,45}\b(?:NVIDIA\s+)?(?:H100|H200|B200|GB200)\b|\b(?:H100|H200|B200|GB200)\b[^.\n]{0,35}\b(?:executed|audited|verified|achieves|reaches|hits)\b)",
        "Unverified H100/H200/B200/GB200 claim: zero H100/H200/B200/GB200 benchmark JSONs exist on disk.",
    ),
    (
        r"\d+(?:[.,]\d+)?\s*(?:[×xX]|veces)\s*(?:faster\s+than\s+|over\s+|vs\.?\s+|m[aá]s\s+r[aá]pido\s+que\s+)(?:vLLM(?:\s+Marlin)?|Marlin)\b",
        "Unverified vLLM/Marlin claim: zero vLLM/Marlin benchmarks exist on disk (vllm_marlin_int4 was available=false).",
    ),
    (
        r"263\.8\s*tok(?:ens?)?/s|782\.7\s*tok(?:ens?)?/s|12\.22\s*[×xX]|10\.57\s*[×xX]",
        "Stale Blackwell E2E numbers: superseded by audited data/e2e_benchmark_v1.json (M=1 CG 259.23 tok/s = 11.159x; M=4 eager 738.98 tok/s = 9.621x, CG 387.94 tok/s = 4.727x).",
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
        r"padding\s+irrelevant|pure\s+kernel\s+win|lm_head\s+was\s+kept\s+identical",
        "Contradicts Bar Raiser audit: do not minimize torchao K%1024 padding (+24.4%) or misstate historical A100 lm_head asymmetry.",
    ),
]

# Broad ES/EN autonomous-discovery attribution detector (paragraph-level, negation-aware)
KERNEL_SUBJECT_RE = (
    r"(?:g029_i3|g025_i3|fused_int4_marlin_killer|fused_int4_mma"
    r"|fused\s+INT4\s+dequant[- ]?GEMV(?:\s+kernel)?"
    r"|INT4\s+(?:PTX\s+)?(?:dequant[- ]?)?(?:GEMV\s+)?kernel"
    r"|CUDA\s+PTX\s+(?:INT4\s+)?kernel)"
)
AUTONOMOUS_VERB_RE = (
    r"(?:autonomously\s+(?:discovered|evolved|synthesized|created|generated|invented)"
    r"|discovered\s+autonomously"
    r"|self[- ]evolved|self[- ]discovered"
    r"|autonomous\s+discovery\s+of"
    r"|evolutionary\s+(?:search|loop)\s+(?:found|discovered|evolved|synthesized)"
    r"|AI\s+agents?\s+(?:invented|discovered|evolved|generated)"
    r"|EXAFORGE\s+(?:evolved|discovered|descubri[oó]|evolucion[oó]|invent[oó])"
    r"|descubierto\s+(?:aut[oó]nomamente|de\s+forma\s+aut[oó]noma)"
    r"|evolucionado\s+(?:aut[oó]nomamente|de\s+forma\s+aut[oó]noma)"
    r"|generado\s+por\s+(?:la\s+)?IA"
    r"|sin\s+intervenci[oó]n\s+humana)"
)
AUTO_ATTR_FWD = re.compile(
    rf"({AUTONOMOUS_VERB_RE})[^.;]{{0,100}}({KERNEL_SUBJECT_RE})", re.IGNORECASE
)
AUTO_ATTR_REV = re.compile(
    rf"({KERNEL_SUBJECT_RE})[^.;]{{0,100}}({AUTONOMOUS_VERB_RE})", re.IGNORECASE
)
NEGATION_PREFIX_RE = re.compile(
    r"\b(?:not|no|never|sin|ni|prohibid\w*|bloque\w*|retir\w*|forbid\w*|never\s+claim)\b\s*$",
    re.IGNORECASE,
)

# Broad ES/EN PPL superiority detector (A4)
PPL_SUPERIOR_RE = re.compile(
    r"(?:"
    r"(?:better|lower|superior|beats?|mejor|menor|supera|best!?)[^.;]{0,25}(?:perplexit\w*|perplejid\w*|PPL)"
    r"|(?:PPL|perplexit\w*|perplejid\w*)[^.;]{0,55}(?:is\s+lower\s+than\s+FP16|es\s+menor\s+que\s+FP16|menor\s+que\s+FP16|better\s+than\s+FP16|higher\s+quality|calidad\s+superior|\(best!?\)|PPL\s+better)"
    r"|(?:higher\s+quality\s+than\s+FP16|calidad\s+superior)"
    r")",
    re.IGNORECASE,
)
PPL_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|nunca|not\s+superior|not\s+quality)\b", re.IGNORECASE
)

# Matches single values AND ranges (e.g. "1.2-4.8x", "0.932–0.947×", "7,3 veces", "912 tokens/s", "1.9 TB/s", "3.1 GB", "12.4 µs")
NUM_TOKEN = r"[+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)"
UNIT_TOKEN = r"(?:tok(?:ens?)?/s|TB/s|GB/s|GB(?!\s*/)\b|MB\b|ms\b|[µu]s\b|%|veces\b|×|[xX]\b)"
METRIC_RANGE_OR_SINGLE_RE = re.compile(
    rf"(?<![A-Za-z0-9_/-])({NUM_TOKEN})(?:\s*[-–—]\s*({NUM_TOKEN}))?\s*({UNIT_TOKEN})"
)

KILL_CRITERION_THRESHOLD_LINE_RE = re.compile(
    r"(?:kill\s+criterion|criterio\s+[bc]|k3|threshold|umbral|rule\b|<=?\s*1\.50|>\s*1\.05)",
    re.IGNORECASE,
)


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


def _split_paragraphs_with_lines(lines: list[str]) -> list[tuple[int, str]]:
    """Group non-empty lines into markdown-stripped, single-line normalized paragraphs."""
    paras: list[tuple[int, str]] = []
    buf: list[str] = []
    start_line = 1
    for idx, line in enumerate(lines, start=1):
        if not line.strip():
            if buf:
                joined = " ".join(buf)
                cleaned = re.sub(r"[`*]", "", joined)
                paras.append((start_line, cleaned))
                buf = []
        else:
            if not buf:
                start_line = idx
            buf.append(line.strip())
    if buf:
        joined = " ".join(buf)
        cleaned = re.sub(r"[`*]", "", joined)
        paras.append((start_line, cleaned))
    return paras


def _normalize_unit(raw_unit: str) -> tuple[str, float]:
    """Map matched unit token to (bucket_key, multiplier)."""
    u = raw_unit.strip()
    ul = u.lower()
    if ul in ("tok/s", "token/s", "tokens/s"):
        return "tok/s", 1.0
    if ul == "tb/s":
        return "GB/s", 1000.0
    if ul == "gb/s":
        return "GB/s", 1.0
    if ul == "gb":
        return "GB", 1.0
    if ul == "mb":
        return "MB", 1.0
    if ul == "ms":
        return "ms", 1.0
    if ul in ("µs", "us"):
        return "us", 1.0
    if ul == "%":
        return "%", 1.0
    return "x", 1.0  # x, X, ×, veces


def audit_markdown_file(path: Path, gt: dict[str, dict[str, Any]]) -> tuple[list[str], int]:
    text = path.read_text(encoding="utf-8")
    text_clean = re.sub(r"[`*]", "", text)
    text_lower = text_clean.lower()
    lines = text.splitlines()
    paragraphs = _split_paragraphs_with_lines(lines)
    violations: list[str] = []
    buckets = build_unit_buckets(gt)
    checked_metrics = 0
    observed_metrics: list[tuple[float, str, int]] = []

    # 1. Paragraph-level forbidden patterns + ES/EN autonomous attribution + PPL superiority (A3, A4, A6)
    for p_line, para in paragraphs:
        for pattern, reason in FORBIDDEN_PARAGRAPH_PATTERNS:
            if re.search(pattern, para, flags=re.IGNORECASE):
                violations.append(f"{path.name}:{p_line}: {reason}\n    > {para[:180]}")

        for auto_re in (AUTO_ATTR_FWD, AUTO_ATTR_REV):
            for m in auto_re.finditer(para):
                prefix = para[max(0, m.start() - 35) : m.start()]
                if NEGATION_PREFIX_RE.search(prefix):
                    continue
                violations.append(
                    f"{path.name}:{p_line}: Forbidden autonomous-discovery claim (War-Room 2026-12-02): "
                    f"g029_i3 has parent_id=null and 0 transcripts in data/ledger.jsonl:113; describe as expert-written/verified by EXAFORGE.\n"
                    f"    > {m.group(0)[:160]}"
                )

        for m in PPL_SUPERIOR_RE.finditer(para):
            ctx = para[max(0, m.start() - 25) : min(len(para), m.end() + 25)]
            if PPL_NEGATION_RE.search(ctx):
                continue
            violations.append(
                f"{path.name}:{p_line}: Misleading PPL quality claim (War-Room 2026-12-02): "
                f"INT4 PPL < FP16 on a ~150-token passage is small-sample noise, NOT superior quality.\n"
                f"    > {m.group(0)[:160]}"
            )

    # 2. Line-level unit-bucketed numeric verification with ±0.5 ULP precision (A1, A5)
    for idx, line in enumerate(lines, start=1):
        cleaned = re.sub(r"[`*]", "", line)
        is_threshold_line = bool(KILL_CRITERION_THRESHOLD_LINE_RE.search(cleaned))

        for m in METRIC_RANGE_OR_SINGLE_RE.finditer(cleaned):
            raw_first, raw_second, raw_unit = m.group(1), m.group(2), m.group(3)
            after = cleaned[m.end() : m.end() + 24].lower()
            bucket_key, scale = _normalize_unit(raw_unit)

            # Only skip explicit repetition counts (NOT a100/h100/nvidia/gpu!)
            if bucket_key == "x" and raw_unit.lower() != "veces" and re.match(
                r"\s*(?:trials?|replays?|rounds?|rondas?|shapes?)\b", after
            ):
                continue

            nums_to_check = [raw_first] + ([raw_second] if raw_second is not None else [])
            for raw_num in nums_to_check:
                val, dec = _parse_number_and_decimals(raw_num)
                scaled_val = val * scale
                # Adjust decimal precision when scaling TB/s -> GB/s
                scaled_dec = max(0, dec - 3) if scale == 1000.0 else dec
                checked_metrics += 1
                observed_metrics.append((scaled_val, bucket_key, idx))

                # Allow Kill Criterion C (1.50x) and B (1.05x) ONLY on lines explicitly defining the threshold
                if bucket_key == "x" and is_threshold_line and (
                    abs(scaled_val - 1.5) <= 0.005 or abs(scaled_val - 1.05) <= 0.005
                ):
                    continue

                if not _matches_bucket(scaled_val, buckets[bucket_key], scaled_dec):
                    violations.append(
                        f"{path.name}:{idx}: Unverified metric `{raw_num} {raw_unit}` not found in audited `{bucket_key}` JSON bucket (±0.5 ULP).\n"
                        f"    > {line.strip()}"
                    )

    # Helper checks for proximity-triggered disclosures (A2)
    has_tok_near = lambda target, tol: any(
        u == "tok/s" and abs(v - target) <= tol for v, u, _ in observed_metrics
    )
    has_pct_near = lambda target, tol: any(
        u == "%" and abs(v - target) <= tol for v, u, _ in observed_metrics
    )

    # 3. Proximity & keyword-triggered mandatory honest disclosures (A2, A3)
    cites_a100_7b_in_para = any(
        ("qwen2.5-7b" in p.lower() or "qwen25_7b" in p.lower())
        and "a100" in p.lower()
        and (
            "tok/s" in p.lower()
            or "tokens/s" in p.lower()
            or "1.18" in p
            or "26.75" in p
            or "26.749" in p
            or "5,470" in p
        )
        for _, p in paragraphs
    )
    cites_a100_7b = (
        "hf_real_llm_qwen25_7b_m1" in text_lower
        or has_tok_near(140.8, 1.5)
        or has_tok_near(119.1, 1.0)
        or cites_a100_7b_in_para
    )
    if cites_a100_7b:
        if "221.03" not in text_clean:
            violations.append(
                f"{path.name}: Cites A100-40GB Qwen2.5-7B without disclosing audited M=1 CG TTFT (221.03 ms)."
            )
        if "5,075" not in text_clean and "5075" not in text_clean:
            violations.append(
                f"{path.name}: Cites A100-40GB Qwen2.5-7B without disclosing audited torchao VRAM (5,075.0 MB vs EXAFORGE 5,470.1 MB)."
            )
        if "0.941" not in text_clean or ("0.940" not in text_clean and "0.9395" not in text_clean):
            violations.append(
                f"{path.name}: Cites Qwen2.5-7B without disclosing logit cosine vs FP16 (0.9411 vs torchao 0.9395/0.940)."
            )
        # Tight non-negated lm_head asymmetry check (defeats "lm_head was kept identical. Asymmetric quantization is not used.")
        has_valid_lm_head_asymmetry = any(
            re.search(
                r"(?:lm_head[^.;]{0,60}(?:asymmetr|asimetr|unquantiz)|(?:asymmetr\w*|asimetr\w*)[^.;]{0,40}lm_head|torchao[^.;]{0,40}(?:quantiz\w*|cuantiz\w*)[^.;]{0,25}lm_head)",
                p.lower(),
            )
            and not re.search(r"lm_head\s+was\s+kept\s+identical", p.lower())
            for _, p in paragraphs
        )
        if not has_valid_lm_head_asymmetry:
            violations.append(
                f"{path.name}: Cites historical A100-40GB Qwen2.5-7B (commit 69ae2e3) without disclosing lm_head asymmetry (torchao quantized lm_head while EXAFORGE kept it unquantized)."
            )
        if not re.search(r"(?:noise|ruido)", text_lower) or "150" not in text_clean:
            violations.append(
                f"{path.name}: Cites historical A100-40GB Qwen2.5-7B PPL without disclosing that INT4 < FP16 on ~150 tokens is small-sample noise."
            )

    cites_a100_7b_m4 = "hf_real_llm_qwen25_7b_m4" in text_lower or has_tok_near(536.51, 2.0)
    if cites_a100_7b_m4:
        if "238.93" not in text_clean:
            violations.append(
                f"{path.name}: Cites Qwen2.5-7B M=4 (~536.5 tok/s) without disclosing M=4 CG TTFT (238.93 ms) and FP16-only comparison."
            )

    if "g029_i3" in text_clean:
        # Require provenance disclosure directly referencing g029_i3 or within ±12 lines of a g029_i3 mention
        g29_lines = [i for i, ln in enumerate(lines, start=1) if "g029_i3" in ln]
        prov_re = re.compile(
            r"(?:parent_id\s*[:=]\s*null|expert[- ]written|hand[- ]engineered|escrito\s+por\s+expertos|sin\s+linaje\s+aut[oó]nomo|no\s+autonomous\s+lineage)",
            re.IGNORECASE,
        )
        has_local_prov = False
        for gl in g29_lines:
            win = "\n".join(lines[max(0, gl - 13) : min(len(lines), gl + 12)])
            if prov_re.search(win):
                has_local_prov = True
                break
        if not has_local_prov:
            violations.append(
                f"{path.name}: Cites `g029_i3` without disclosing provenance nearby (`parent_id=null` in `data/ledger.jsonl:113`, expert-written / verified by EXAFORGE, NOT autonomously discovered)."
            )

    cites_p02_sym = (
        "hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060" in text_lower
        or has_tok_near(114.27, 1.5)
        or has_tok_near(95.18, 1.0)
    )
    if cites_p02_sym:
        if not re.search(r"(?:find_multiple|k\s*%\s*1024|1024)", text_lower) or "24.4" not in text_clean or (
            "1.15" not in text_clean and "1.146" not in text_clean
        ) or "1.05" not in text_clean:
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

    if "marlin_70b_showdown" in text_clean or "954.26" in text_clean or "1.261" in text_clean:
        if "0.947" not in text_clean or "0.932" not in text_clean:
            violations.append(
                f"{path.name}: Cites A100-40GB 70B sweep without disclosing M=1 losses vs torchao_int4_compile (0.947x Attn, 0.932x FFN)."
            )
        if (
            "available: false" not in text_lower
            and "available=false" not in text_lower
            and "unavailable" not in text_lower
            and "no disponible" not in text_lower
        ):
            violations.append(
                f"{path.name}: Cites 70B sweep without disclosing vLLM Marlin was unavailable (ModuleNotFoundError: requests)."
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
    for match in re.finditer(r"`((?:data|scripts|exaforge|tests)/[A-Za-z0-9_./-]+\.(?:json|py|sh))`", text):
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
        targets = [ROOT / doc for doc in FLAGSHIP_DOCS]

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
