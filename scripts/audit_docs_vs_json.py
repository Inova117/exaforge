#!/usr/bin/env python3
"""Automated Zero-Smoke Unit-Bucketed Numeric & Claims Auditor for EXAFORGE docs.

Verifies EVERY numeric metric with units (tok/s, ms, MB, GB/s, %, x/×) against
the exact unit-matched fields in audited JSON artifacts under data/ and data/a100/,
blocks debunked/unverified claims (including false autonomous-discovery attribution
for g029_i3 and small-sample PPL quality claims), and enforces mandatory honest
disclosures (A100 lm_head asymmetry, ~150t PPL noise, P0-2 torchao K%1024 padding).

Usage:
    python3 scripts/audit_docs_vs_json.py                      # audits all 6 flagship docs
    python3 scripts/audit_docs_vs_json.py README.md REPORT_V2.md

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

FLAGSHIP_DOCS: list[str] = [
    "GRANTS_SUBMISSION_PACK.md",
    "README.md",
    "INVESTOR_MEMO.md",
    "APPLICATIONS_PACK.md",
    "FUNDING_PLAYBOOK.md",
    "REPORT_V2.md",
]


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


def _collect_bucketed(obj: Any, buckets: dict[str, set[float]], parent_key: str = "") -> None:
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
        elif "bw_gb_s" in k:
            buckets["GB/s"].add(v)
        elif k.endswith("_pct") or "rf_pct" in k or "roofline_pct" in k:
            buckets["%"].add(v)
        elif k == "pass_rate":
            buckets["%"].add(v * 100.0 if v <= 1.0 else v)
        elif (
            "speedup" in k
            or k.startswith("vs_")
            or k.startswith("ratio_vs_")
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


def _compute_qwen25_15b_torchao_k_pad_metrics(sym: dict[str, Any]) -> tuple[float, float, float, float]:
    """Compute Qwen2.5-1.5B INT4 byte ratio from torchao 0.18 find_multiple(K, 1024).

    Qwen2.5-1.5B has 28 decoder layers with linear shapes (N, K):
      q_proj (1536, 1536), k_proj (256, 1536), v_proj (256, 1536), o_proj (1536, 1536),
      gate_proj (8960, 1536), up_proj (8960, 1536), down_proj (1536, 8960).
    torchao 0.18 pads K -> find_multiple(K, 1024): 1536 -> 2048, 8960 -> 9216.
    """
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
        # 4-bit weights (0.5 B/elem) + FP16/BF16 scales per group_size=128 (2 B / 128 elem)
        exa_int4_bytes += n_layers * (n * k // 2 + n * (k // 128) * 2)
        ao_int4_bytes += n_layers * (n * k_pad // 2 + n * (k_pad // 128) * 2)
    pad_overhead_pct = round((ao_int4_bytes / exa_int4_bytes - 1.0) * 100.0, 1)  # 24.4%
    lm_head_bytes = 151936 * 1536 * 2  # tied FP16/BF16 lm_head (~445.1 MiB)
    lm_head_mb = round(lm_head_bytes / (1024 * 1024), 1)
    byte_ratio = round((ao_int4_bytes + lm_head_bytes) / (exa_int4_bytes + lm_head_bytes), 3)  # 1.146x
    measured = sym["exaforge_cg_speedups"]["vs_torchao_int4_cudagraph"]
    residual_kernel_ratio = round(measured / byte_ratio, 2)  # ~1.05x
    return pad_overhead_pct, byte_ratio, residual_kernel_ratio, lm_head_mb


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
    )  # 3.86x slower TTFT on historical A100-40GB

    # Derived values directly computed from audited RTX 5060 Qwen2.5-1.5B (28-tok & 512-tok symmetric) JSONs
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

    # Explicit non-benchmark protocol / Kill-Criteria / grant constants (NO benchmark numbers here)
    buckets["%"].update({0.0, 20.0, 95.0})  # 0% equity, GCP Y2 20%, 95% CI
    buckets["x"].update({1.05, 1.5})  # Kill Criterion B (1.05x) and Kill Criterion C/K3 (1.50x) thresholds
    buckets["MB"].add(64.0)  # 64 MB L2 cache flush
    return buckets


def _matches_bucket(val: float, bucket: set[float]) -> bool:
    for ref in bucket:
        tol = max(0.015, 0.002 * abs(ref))
        if abs(val - ref) <= tol:
            return True
    return False


# Strict forbidden claims (NO bypass comments or [HIPÓTESIS] loopholes allowed).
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
    # --- Bar Raiser 2026-12-02 New Hard Locks ---
    (
        r"(?:autonomously\s+(?:discovered|evolved|synthesized)|descubierto\s+aut[oó]nomamente|evolucion[oó]\s+aut[oó]nomamente|EXAFORGE\s+evolved)[^.\n]{0,90}(?:g029_i3|g025_i3|fused_int4_marlin_killer|fused_int4_mma|CUDA\s+PTX\s+kernel|INT4\s+(?:PTX\s+)?kernel)",
        "Forbidden autonomous-discovery claim (War-Room 2026-12-02): g029_i3 has parent_id=null and 0 transcripts in data/ledger.jsonl:113; describe as expert-written/hand-engineered and verified by EXAFORGE.",
    ),
    (
        r"(?:g029_i3|g025_i3|fused_int4_marlin_killer|fused_int4_mma)[^.\n]{0,90}(?:autonomously\s+(?:discovered|evolved|synthesized)|descubierto\s+aut[oó]nomamente|self-discovered|discovered\s+by\s+EXAFORGE|evolved\s+by\s+EXAFORGE)",
        "Forbidden autonomous-discovery claim (War-Room 2026-12-02): g029_i3 has parent_id=null and 0 transcripts in data/ledger.jsonl:113; describe as expert-written/hand-engineered and verified by EXAFORGE.",
    ),
    (
        r"(?:better\s+perplexity|mejor\s+perplejidad|better\s+PPL|PPL\s+better|PPL\s*=?\s*26\.75[^.\n]{0,25}(?:best|better\s+than\s+FP16)|26\.75[^.\n]{0,20}\(best!?\))",
        "Misleading PPL quality claim (War-Room 2026-12-02): INT4 PPL (26.75) < FP16 (27.39) on a single ~150-token passage is small-sample noise (logit cosine 0.9411 vs torchao 0.9395), NOT superior quality.",
    ),
    (
        r"263\.8\s*tok/s|782\.7\s*tok/s|12\.22\s*[×x]|10\.57\s*[×x]",
        "Stale Blackwell E2E numbers: superseded by audited data/e2e_benchmark_v1.json (M=1 CG 259.23 tok/s = 11.159x; M=4 eager 738.98 tok/s = 9.621x, CG 387.94 tok/s = 4.727x).",
    ),
    (
        r"11\.93\s*[×x]|248\.1\s*GB/s",
        "Unbacked prefill microbenchmark claim: 11.93x / 248.1 GB/s do NOT exist in any JSON artifact under data/.",
    ),
    (
        r"373\.0\s*GB/s|15\.98\s*[×x]",
        "Unbacked MoE microbenchmark claim: 373.0 GB/s / 15.98x do NOT exist in any JSON artifact under data/.",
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
    sym = gt["rtx5060_15b_k3_sym"]
    if abs(sym["backends"]["exaforge_int4"]["cudagraph"]["decode_tok_per_sec"] - 114.27) > 0.1:
        errors.append("Ground truth mismatch: P0-2 symmetric RTX 5060 EXAFORGE decode != 114.27")
    if abs(sym["backends"]["hf_torchao_int4"]["cudagraph"]["decode_tok_per_sec"] - 95.18) > 0.1:
        errors.append("Ground truth mismatch: P0-2 symmetric RTX 5060 torchao decode != 95.18")
    if abs(sym["kill_criteria_eval"]["K3_prefill"]["exaforge_cg_ttft_ms"] - 101.87) > 0.1:
        errors.append("Ground truth mismatch: P0-2 symmetric RTX 5060 EXAFORGE TTFT != 101.87")

    # Verify g029_i3 ledger provenance (must remain anchored to parent_id=null check)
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


def audit_markdown_file(path: Path, gt: dict[str, dict[str, Any]]) -> tuple[list[str], int]:
    text = path.read_text(encoding="utf-8")
    text_lower = text.lower()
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
            after = cleaned[m.end() : m.end() + 24].lower()
            if unit in ("x", "×") and re.match(
                r"\s*(nvidia|gpu|h100|a100|b200|g5|g6|trials?|replays?|rounds?|rondas?)", after
            ):
                continue
            bucket_key = "x" if unit in ("×", "x") else unit
            val = abs(float(raw_num.replace(",", "")))
            checked_metrics += 1
            if not _matches_bucket(val, buckets[bucket_key]):
                violations.append(
                    f"{path.name}:{idx}: Unverified metric `{raw_num} {unit}` not found in audited `{bucket_key}` JSON bucket.\n"
                    f"    > {line.strip()}"
                )

    # 3. Required honest disclosures whenever key benchmarks or kernels are cited
    if "140.8" in text or "hf_real_llm_qwen25_7b_m1" in text:
        if "221.03" not in text:
            violations.append(
                f"{path.name}: Cites A100-40GB Qwen2.5-7B 140.8 tok/s without disclosing audited M=1 CG TTFT (221.03 ms)."
            )
        if "5,075" not in text and "5075" not in text:
            violations.append(
                f"{path.name}: Cites A100-40GB Qwen2.5-7B without disclosing audited torchao VRAM (5,075.0 MB vs EXAFORGE 5,470.1 MB)."
            )
        if "0.941" not in text or ("0.940" not in text and "0.9395" not in text):
            violations.append(
                f"{path.name}: Cites Qwen2.5-7B perplexity without disclosing logit cosine vs FP16 (0.9411 vs torchao 0.9395/0.940)."
            )
        if not re.search(r"lm_head", text_lower) or not re.search(
            r"(asymmetr|asimetr|quantiz[^.\n]{0,30}lm_head|cuantiz[^.\n]{0,30}lm_head|lm_head[^.\n]{0,40}(?:quantiz|cuantiz))",
            text_lower,
        ):
            violations.append(
                f"{path.name}: Cites historical A100-40GB Qwen2.5-7B (commit 69ae2e3) without disclosing lm_head asymmetry (torchao quantized lm_head while EXAFORGE kept it unquantized)."
            )
        if not re.search(r"(noise|ruido)", text_lower) or "150" not in text:
            violations.append(
                f"{path.name}: Cites historical A100-40GB Qwen2.5-7B PPL without disclosing that INT4 < FP16 on ~150 tokens is small-sample noise."
            )

    if "536.5" in text:
        if "238.93" not in text:
            violations.append(
                f"{path.name}: Cites Qwen2.5-7B M=4 (536.5 tok/s) without disclosing M=4 CG TTFT (238.93 ms) and FP16-only comparison."
            )

    if "g029_i3" in text:
        if not re.search(
            r"(parent_id\s*[:=]\s*null|expert-written|hand-engineered|hand-crafted|escrito\s+por\s+expertos|sin\s+linaje\s+aut[oó]nomo|no\s+autonomous\s+lineage)",
            text_lower,
        ):
            violations.append(
                f"{path.name}: Cites `g029_i3` without disclosing provenance (`parent_id=null` in `data/ledger.jsonl:113`, expert-written / verified by EXAFORGE, NOT autonomously discovered)."
            )

    if "114.27" in text or "hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060" in text:
        if not re.search(r"(find_multiple|k\s*%\s*1024|1024)", text_lower) or "24.4" not in text:
            violations.append(
                f"{path.name}: Cites P0-2 symmetric RTX 5060 (114.27 tok/s) without disclosing torchao 0.18 K->1024 padding (+24.4% INT4 bytes, ~1.15x of 1.201x, ~1.05x kernel+fusion)."
            )
        if not re.search(r"(without\s+`?torch\.compile`?|sin\s+`?torch\.compile`?|no\s+`?torch\.compile`?)", text_lower):
            violations.append(
                f"{path.name}: Cites P0-2 symmetric RTX 5060 without disclosing torchao ran with CUDA Graph without torch.compile."
            )
        if "bf16" not in text_lower and "bfloat16" not in text_lower:
            violations.append(
                f"{path.name}: Cites P0-2 symmetric RTX 5060 without disclosing BF16 (torchao) vs FP16 (EXAFORGE) compute dtype."
            )
        if "95.17" not in text or "321.88" not in text or "101.87" not in text:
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

    if "marlin_70b_showdown" in text or "954.26" in text or "1.261" in text:
        if "0.947" not in text or "0.932" not in text:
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

    if "verified_report_nvidia_a100_sxm4_80gb" in text or "verified_report_v1" in text or "2.25" in text:
        if 'mode="default"' not in text and "mode='default'" not in text and "mode=default" not in text:
            violations.append(
                f"{path.name}: Cites historical verifier torch.compile speedup without disclosing verifier.py:184 used mode='default' (not max-autotune)."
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
