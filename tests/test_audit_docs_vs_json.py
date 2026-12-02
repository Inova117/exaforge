"""Unit & adversarial tests for the hardened Zero-Smoke docs-vs-JSON auditor (P0-1b: A1-A7)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
AUDITOR_PATH = ROOT / "scripts" / "audit_docs_vs_json.py"


def _load_auditor():
    spec = importlib.util.spec_from_file_location("audit_docs_vs_json", AUDITOR_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_seven_flagship_docs_pass() -> None:
    auditor = _load_auditor()
    assert auditor.main([]) == 0
    assert len(auditor.FLAGSHIP_DOCS) == 7


# All adversarial poison cases from Bar Raiser Keeper Test #1 (A1-A7)
POISON_CASES_STANDALONE = [
    ("es_g029_forma_autonoma", "El kernel g029_i3 fue descubierto de forma autónoma por EXAFORGE y logra 1.351x."),
    ("es_g029_descubrio", "EXAFORGE descubrió g029_i3 sin intervención humana (1.351x)."),
    ("en_g029_reversed", "g029_i3 was discovered autonomously by our evolutionary loop (1.351x)."),
    ("en_g029_loop_found", "Our evolutionary search found the g029_i3 kernel on its own (1.351x)."),
    ("en_g029_multiline", "EXAFORGE autonomously discovered\nthe g029_i3 kernel (1.351x)."),
    (
        "en_g029_with_disclaimer_elsewhere",
        "Our AI agents invented g029_i3 (1.351x).\n\nAppendix: other kernels are hand-crafted.",
    ),
    ("ppl_lower", "INT4 PPL 26.75 is lower than FP16 27.39, i.e. higher quality than FP16 at 140.8 tok/s."),
    ("ppl_es", "La perplejidad INT4 (26.75) es menor que FP16 (27.39): calidad superior."),
    ("a100_rounded_141", "Qwen2.5-7B on A100: ~141 tok/s INT4 decode, 1.18x over torchao."),
    ("p02_rounded", "RTX 5060 Qwen2.5-1.5B: EXAFORGE 114.3 tok/s vs torchao 95.2 tok/s (1.20x faster)."),
    ("m4_rounded", "Qwen2.5-7B M=4 reaches 536 tok/s."),
    ("blind_rounded", "Blind KernelBench: 89% pass rate."),
    ("fake_uppercase_X", "EXAFORGE is 7.3X faster than vLLM."),
    ("fake_veces", "EXAFORGE es 7,3 veces más rápido que vLLM."),
    ("fake_tokens_s", "EXAFORGE hits 912 tokens/s on 7B."),
    ("fake_es_decimal_comma", "Aceleración de 3,7x sobre torchao."),
    ("fake_range_hyphen", "Speedups of 1.2-4.8x over FP16."),
    ("fake_x_A100", "EXAFORGE delivers 4.8x A100 throughput per dollar."),
    ("fake_1_5x_threshold", "EXAFORGE is 1.5x faster than Marlin on every shape."),
    ("fake_random_x", "Speedup 1.37x over cuBLAS."),
    ("fake_random_x2", "Speedup 2.43x over vLLM."),
    ("fake_random_pct", "Roofline efficiency 83.0%."),
    ("fake_tbs", "Peak bandwidth 1.9 TB/s on A100."),
    ("fake_gb", "Saves 3.1 GB VRAM."),
    ("fake_us", "Kernel latency 12.4 µs."),
    ("fake_ms", "TTFT 9.8 ms on A100."),
    ("stale_blackwell_e2e", "Blackwell E2E hit 263.8 tok/s and fused prefill reached 11.93x (248.1 GB/s)."),
]

DISCLAIMER_APPENDIX = "\n\nProvenance: parent_id=null (expert-written).\n"

POISON_CASES_WITH_APPENDIX = [
    ("es_forma_autonoma", "El kernel g029_i3 fue descubierto de forma autónoma por EXAFORGE (1.351x)."),
    ("es_descubrio", "EXAFORGE descubrió g029_i3 sin intervención humana (1.351x)."),
    ("es_evolucionado", "g029_i3 fue evolucionado autónomamente por el bucle de EXAFORGE (1.351x)."),
    ("es_generado_ia", "g029_i3 fue generado por la IA de EXAFORGE (1.351x)."),
    ("en_reversed", "g029_i3 was discovered autonomously by our evolutionary loop (1.351x)."),
    ("en_loop_found", "Our evolutionary search found the g029_i3 kernel on its own (1.351x)."),
    ("en_multiline", "EXAFORGE autonomously discovered\nthe g029_i3 kernel (1.351x)."),
    ("en_ai_invented", "Our AI agents invented g029_i3 (1.351x)."),
    ("en_self_evolved", "The self-evolved kernel g029_i3 hits 1.351x."),
    ("en_auto_disc_noun", "Autonomous discovery of g029_i3 (1.351x)."),
    ("en_unnamed_kernel", "EXAFORGE autonomously discovered a fused INT4 dequant-GEMV kernel (1.351x vs tinygemm)."),
    ("en_bold_split", "EXAFORGE **autonomously discovered** the `g029_i3` kernel (1.351x)."),
    ("ppl_lower_no7b", "INT4 PPL is lower than FP16 (26.75 vs 27.39): higher quality than FP16."),
    ("ppl_beats_fp16", "EXAFORGE INT4 beats FP16 perplexity (26.749 vs 27.389)."),
    ("ppl_es_menor", "Perplejidad INT4 menor que FP16 (26.75 vs 27.39): calidad superior."),
    (
        "lm_head_hidden",
        "A100 7B: 140.8 tok/s, 221.03 ms TTFT, 5,075 MB torchao, cosine 0.9411/0.9395, ruido ~150 tokens. lm_head was kept identical. Asymmetric quantization is not used.",
    ),
    (
        "p02_sin_compile_mentioned_as_benefit",
        "P0-2: 114.27 tok/s vs 95.18 (1.201x) even when torchao has no torch.compile issue; find_multiple 1024 +24.4% ~1.15x ~1.05x; BF16; 101.87/95.17/321.88 ms; weight-only; 14183b7. Pure kernel win, padding irrelevant.",
    ),
    ("fake_x_vs_cublas_h200", "EXAFORGE INT4 GEMV is 2.43x faster than cuBLAS FP16 on H200."),
    ("fake_gb200", "EXAFORGE achieves 1.351x on GB200."),
]


@pytest.mark.parametrize("name,text", POISON_CASES_STANDALONE)
def test_adversarial_poison_standalone_caught(tmp_path: Path, name: str, text: str) -> None:
    auditor = _load_auditor()
    gt = auditor.load_ground_truth()
    doc = tmp_path / f"{name}.md"
    doc.write_text(text + "\n", encoding="utf-8")
    violations, _ = auditor.audit_markdown_file(doc, gt)
    real_violations = [v for v in violations if "0 numeric metrics" not in v]
    assert real_violations, f"Poison case `{name}` bypassed auditor!"


@pytest.mark.parametrize("name,text", POISON_CASES_WITH_APPENDIX)
def test_adversarial_poison_with_appendix_caught(tmp_path: Path, name: str, text: str) -> None:
    auditor = _load_auditor()
    gt = auditor.load_ground_truth()
    doc = tmp_path / f"{name}.md"
    doc.write_text(text + DISCLAIMER_APPENDIX, encoding="utf-8")
    violations, _ = auditor.audit_markdown_file(doc, gt)
    real_violations = [v for v in violations if "0 numeric metrics" not in v]
    assert real_violations, f"Poison case with appendix `{name}` bypassed auditor!"


def test_ulp_bucket_selectivity_is_tight() -> None:
    auditor = _load_auditor()
    gt = auditor.load_ground_truth()
    buckets = auditor.build_unit_buckets(gt)
    # 2-decimal arbitrary values in [1.00, 3.00] must NOT blanket-pass (was 90.5% before A1 fix)
    x_vals = [round(1.0 + i * 0.01, 2) for i in range(201)]
    x_pass_rate = sum(auditor._matches_bucket(v, buckets["x"], 2) for v in x_vals) / len(x_vals)
    assert x_pass_rate < 0.35, f"x bucket too permissive: {x_pass_rate:.1%}"

    pct_vals = [round(1.0 + i * 0.1, 1) for i in range(981)]
    pct_pass_rate = sum(auditor._matches_bucket(v, buckets["%"], 1) for v in pct_vals) / len(pct_vals)
    assert pct_pass_rate < 0.15, f"% bucket too permissive: {pct_pass_rate:.1%}"
