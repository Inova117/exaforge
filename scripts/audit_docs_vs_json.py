#!/usr/bin/env python3
"""Automated Zero-Smoke Unit-Bucketed Numeric & Claims Auditor for EXAFORGE docs.

Verifies EVERY numeric metric with units (tok/s, ms, MB, GB/s, %, x/×) against
the exact unit-matched fields in audited JSON artifacts under data/ and data/a100/,
blocks debunked/unverified claims, and enforces mandatory honest disclosures.

Usage:
    python3 scripts/audit_docs_vs_json.py GRANTS_SUBMISSION_PACK.md

Exit codes:
    0 -> All checked files passed unit-bucketed JSON verification and claim linting.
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
        "a100_80gb_int4": _load_json("data/a100/datacenter_int4_sweep_nvidia_a100_sxm4_80gb.json"),
        "rtx5060_int4": _load_json(
            "data/datacenter_int4_sweep_nvidia_geforce_rtx_5060_laptop_gpu.json"
        ),
        "a100_40gb_70b": _load_json("data/a100/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json"),
        "a100_80gb_verified": _load_json("data/a100/verified_report_nvidia_a100_sxm4_80gb.json"),
        "blind_kb": _load_json("data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json"),
    }


def _collect_bucketed(obj: Any, buckets: dict[str, set[float]], parent_key: str = "") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)) and math.isfinite(obj):
        v = float(obj)
        k = parent_key.lower()
        if "tok_per_sec" in k or "tokens_per_sec" in k:
            buckets["tok/s"].add(v)
        elif k.endswith("_ms") or k == "tpot_ms" or k == "ttft_ms":
            buckets["ms"].add(v)
        elif k.endswith("_mb") or "vram_mb" in k or "l2_flush_mb" in k:
            buckets["MB"].add(v)
        elif "bw_gb_s" in k:
            buckets["GB/s"].add(v)
        elif k.endswith("_pct") or "rf_pct" in k or "roofline_pct" in k:
            buckets["%"].add(v)
        elif k == "pass_rate":
            buckets["%"].add(v * 100.0 if v <= 1.0 else v)
        elif (
            "speedup" in k
            or k.startswith("vs_")
            or "tinygemm" in k
            or "torchao" in k
            or "bitsandbytes" in k
            or "cublas" in k
            or "compression_ratio" in k
        ):
            buckets["x"].add(v)
    elif isinstance(obj, dict):
        for child_k, child_v in obj.items():
            # Inherit parent speedup context for nested speedup dicts (e.g. geomean_speedup_graph_vs)
            pk = child_k
            if any(tag in parent_key.lower() for tag in ("speedup", "geomean_exaforge_speedup")):
                pk = f"speedup_{child_k}"
            _collect_bucketed(child_v, buckets, pk)
    elif isinstance(obj, list):
        for item in obj:
            _collect_bucketed(item, buckets, parent_key)


def build_unit_buckets(gt: dict[str, dict[str, Any]]) -> dict[str, set[float]]:
    buckets: dict[str, set[float]] = {
        "tok/s": set(),
        "ms": set(),
        "MB": set(),
        "GB/s": set(),
        "%": set(),
        "x": set(),
    }
    for data in gt.values():
        _collect_bucketed(data, buckets)

    # Explicitly computed derived values directly from audited JSON fields
    m1 = gt["a100_7b_m1"]["backends"]
    buckets["x"].add(round(m1["hf_fp16"]["vram_mb"] / m1["exaforge_int4"]["vram_mb"], 2))  # 2.66x
    buckets["MB"].add(round(m1["exaforge_int4"]["vram_mb"] - m1["hf_torchao_int4"]["vram_mb"], 1))  # 395.1 MB
    buckets["MB"].add(round(m1["exaforge_int4"]["vram_mb"] - m1["hf_bitsandbytes_nf4"]["vram_mb"], 1))  # 131.4 MB

    # Explicit non-benchmark protocol / grant program constants
    buckets["%"].update({0.0, 20.0, 95.0})  # 0% equity, GCP Y2 20%, 95% CI
    buckets["MB"].add(64.0)  # 64 MB L2 cache flush
    return buckets


def _matches_bucket(val: float, bucket: set[float]) -> bool:
    for ref in bucket:
        tol = max(0.015, 0.002 * abs(ref))
        if abs(val - ref) <= tol:
            return True
    return False


# Strict forbidden claims (NO bypass comments allowed).
FORBIDDEN_PATTERNS: list[tuple[str, str]] = [
    (
        r"5,?976\s*MB",
        "Debunked VRAM claim: JSON shows hf_torchao_int4.vram_mb = 5075.0 MB (NOT 5,976 MB).",
    ),
    (
        r"506\s*MB\s*(less|smaller|menos)",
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
        r"68\.4%\s*(HBM2e|RF|Roofline)",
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
        r"\b(verified|audited)\b[^.\n]{0,40}\bFP4\b|\bFP4\b[^.\n]{0,40}\b(verified|audited)\b|INT4/FP4\s+(GPU\s+)?inference\s+runtime",
        "Unverified FP4 claim: repo has NO custom FP4 kernel; keep FP4/NVFP4 strictly in roadmap/future targets.",
    ),
    (
        r"(?:\d+(?:\.\d+)?\s*(?:tok/s|GB/s|ms|%|×|x)\s*(?:on|for|in)?\s*(?:NVIDIA\s+)?(?:H100|B200)|(?:H100|B200)[^.\n]{0,35}(?:executed|audited|verified|achieves|reaches)\b)",
        "Unverified H100/B200 claim: zero H100/B200 benchmark JSONs exist on disk.",
    ),
    (
        r"\d+(?:\.\d+)?\s*[×x]\s*(?:faster\s+than\s+|over\s+|vs\.?\s+)(?:vLLM\s+)?Marlin",
        "Unverified Marlin claim: vllm_marlin_int4 was available=false (ModuleNotFoundError: requests).",
    ),
]

METRIC_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9_/-])([+-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[+-]?\d+(?:\.\d+)?)\s*(tok/s|GB/s|ms|MB|%|×|x\b)"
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
    return errors


def audit_markdown_file(path: Path, gt: dict[str, dict[str, Any]]) -> tuple[list[str], int]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    violations: list[str] = []
    buckets = build_unit_buckets(gt)
    checked_metrics = 0

    for idx, line in enumerate(lines, start=1):
        cleaned = re.sub(r"[`*]", "", line)

        # 1. Forbidden patterns (NO bypass tag allowed)
        for pattern, reason in FORBIDDEN_PATTERNS:
            if re.search(pattern, cleaned, flags=re.IGNORECASE):
                violations.append(f"{path.name}:{idx}: {reason}\n    > {line.strip()}")

        # 2. Unit-bucketed numeric verification against audited JSON ground truth
        for m in METRIC_UNIT_RE.finditer(cleaned):
            raw_num, unit = m.group(1), m.group(2)
            after = cleaned[m.end() : m.end() + 20].lower()
            if unit in ("x", "×") and re.match(r"\s*(nvidia|gpu|h100|a100|b200|g5|g6)", after):
                continue
            bucket_key = "x" if unit in ("×", "x") else unit
            val = abs(float(raw_num.replace(",", "")))
            checked_metrics += 1
            if not _matches_bucket(val, buckets[bucket_key]):
                violations.append(
                    f"{path.name}:{idx}: Unverified metric `{raw_num} {unit}` not found in audited `{bucket_key}` JSON bucket.\n"
                    f"    > {line.strip()}"
                )

    # 3. Required honest disclosures whenever key benchmarks are cited
    if "140.8" in text:
        if "221.03" not in text:
            violations.append(
                f"{path.name}: Cites A100-40GB Qwen2.5-7B 140.8 tok/s without disclosing audited M=1 CG TTFT (221.03 ms)."
            )
        if "5,075" not in text and "5075" not in text:
            violations.append(
                f"{path.name}: Cites A100-40GB Qwen2.5-7B without disclosing audited torchao VRAM (5,075.0 MB vs EXAFORGE 5,470.1 MB)."
            )
        if "0.941" not in text:
            violations.append(
                f"{path.name}: Cites Qwen2.5-7B perplexity without disclosing logit cosine vs FP16 (0.941) and ~150-token internal corpus caveat."
            )

    if "536.5" in text:
        if "238.93" not in text:
            violations.append(
                f"{path.name}: Cites Qwen2.5-7B M=4 (536.5 tok/s) without disclosing M=4 CG TTFT (238.93 ms) and FP16-only comparison."
            )

    if "marlin_70b_showdown" in text or "954.26" in text or "1.261" in text:
        if "0.947" not in text or "0.932" not in text:
            violations.append(
                f"{path.name}: Cites A100-40GB 70B sweep without disclosing M=1 losses vs torchao_int4_compile (0.947x Attn, 0.932x FFN)."
            )
        if "available: false" not in text.lower() and "available=false" not in text.lower() and "unavailable" not in text.lower():
            violations.append(
                f"{path.name}: Cites 70B sweep without disclosing vLLM Marlin was unavailable (ModuleNotFoundError: requests)."
            )

    if "verified_report_nvidia_a100_sxm4_80gb" in text or "2.25" in text:
        if 'mode="default"' not in text and "mode='default'" not in text and "mode=default" not in text:
            violations.append(
                f"{path.name}: Cites verifier torch.compile speedup without disclosing verifier.py:184 used mode='default' (not max-autotune)."
            )

    if "blind_kb_12x3_gemini3_rtx5060" in text or "88.9%" in text:
        if "0.8511" not in text and "0.851" not in text:
            violations.append(
                f"{path.name}: Cites blind KernelBench pass rate without disclosing geomean_vs_compile = 0.8511x (1/9 beating compile, 11.42% mean RF)."
            )

    # 4. Require minimum substance (prevents trivial stub files)
    if checked_metrics == 0:
        violations.append(f"{path.name}: Document contains 0 numeric metrics to verify.")

    # 5. Verify referenced relative project file paths exist on disk
    for match in re.finditer(r"`((?:data|scripts|exaforge)/[A-Za-z0-9_./-]+\.(?:json|py|sh))`", text):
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

    targets = [Path(arg) if Path(arg).is_absolute() else (ROOT / arg) for arg in argv]
    if not targets:
        targets = [ROOT / "GRANTS_SUBMISSION_PACK.md"]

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
