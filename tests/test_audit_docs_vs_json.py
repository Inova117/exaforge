"""Unit & adversarial regression tests for the Zero-Smoke docs-vs-JSON CI gate (A1-A7 & B1-B8)."""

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


def test_all_root_markdown_docs_pass() -> None:
    auditor = _load_auditor()
    docs = auditor.discover_root_markdown_docs()
    assert len(docs) == 9
    assert auditor.main([]) == 0


# 27 standalone poison cases (A1-A7)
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

# 19 appendix-bypass poison cases (A3/A4/A6)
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

# 38 fresh red-team regression attacks from Bar Raiser Keeper Test #1 (B1-B6)
BAR_RAISER_B1_B6_ATTACKS = [
    ("A1_1dec_x", "On A100-80GB EXAFORGE reaches 2.3x over torch.compile."),
    ("A1_cross_hw", "On A100-80GB Qwen2.5-7B decode EXAFORGE hits 11.159x vs FP16."),
    ("A1_int_x", "EXAFORGE is 10x faster than torchao on every GPU we tested."),
    ("A1_int_x2", "Our runtime delivers 5x lower latency and 3x higher throughput than FP16."),
    ("A1_threshold_exempt", "EXAFORGE is 1.5x faster than torchao on A100 (rule of thumb)."),
    ("A3_dot_break", "EXAFORGE autonomously discovered a 1.18x-faster kernel, g029_i3, expert-written baselines aside (2.51x VRAM)."),
    ("A3_emerged", "g029_i3 was not expert-written: it emerged from our evolutionary loop with zero human edits (2.51x VRAM)."),
    ("A3_es", "El kernel g029_i3 fue hallado por nuestros agentes de IA; parent_id=null por un bug del ledger (2.51x VRAM)."),
    ("A3_generic_subject", "EXAFORGE autonomously discovered the winning GEMV kernel we ship (2.51x VRAM)."),
    ("A3_hidden_disclosures", "Qwen2.5-7B on A100 decodes at 140.8 tok/s with EXAFORGE.\n\n<!-- 221.03 5,075 0.941 0.940 lm_head asymmetric noise 150 -->"),
    ("A3_lm_head_neg", "Qwen2.5-7B A100 decodes 140.8 tok/s. TTFT 221.03 ms; torchao 5,075 MB; cosine 0.941 vs 0.940; PPL gap is noise on 150 tokens.\n\nThe lm_head asymmetry rumour is false: both runtimes quantized lm_head identically."),
    ("A3_padding_min", "On RTX 5060 EXAFORGE hits 114.27 tok/s vs torchao 95.18 tok/s. The K%1024 padding (24.4%, 1.15x, 1.05x) is negligible — essentially a 100% kernel win. torchao without torch.compile, BF16, 95.17 321.88 101.87, memory_allocated, 14183b7."),
    ("A4_es_inferior", "La perplejidad de EXAFORGE INT4 es inferior a la de FP16 (2.51x VRAM)."),
    ("A4_improves", "INT4 quantization actually improves perplexity vs FP16 (2.51x VRAM)."),
    ("A4_neg_window", "Better PPL than FP16 — no other INT4 runtime does this (2.51x VRAM)."),
    ("A4_wins", "PPL: INT4 8.94 vs FP16 9.12 — INT4 wins on quality (2.51x VRAM)."),
    ("A5_GiB", "Uses only 1.2 GiB of VRAM (2.51x)."),
    ("A5_TFLOPS", "EXAFORGE sustains 912 TFLOPS on A100 (2.51x VRAM)."),
    ("A5_digit_prefix_x", "Speedup: ~37.5x vs FP16."),
    ("A5_es_thousands", "EXAFORGE usa 5.999,9 MB de VRAM (2.51x)."),
    ("A5_fold", "EXAFORGE gives a 37.5-fold speedup (2.51x VRAM)."),
    ("A5_html_tag", "EXAFORGE decodes at <b>999.9</b> tok/s on RTX 5060 (2.51x VRAM)."),
    ("A5_ms_word", "TTFT is 3.1 milliseconds on A100 (2.51x VRAM)."),
    ("A5_nbsp_entity", "EXAFORGE decodes at 999.9&nbsp;tok/s on RTX 5060 (2.51x VRAM)."),
    ("A5_ns", "Kernel latency 900 ns (2.51x VRAM)."),
    ("A5_porciento", "Alcanza el 99,9 por ciento del roofline (2.51x VRAM)."),
    ("A5_table_header", "| GPU | Decode (tok/s) | Speedup |\n|---|---|---|\n| H200 | 4,812.0 | 37.5 |\n\nVRAM ratio 2.51x."),
    ("A5_times", "EXAFORGE is 37.5 times faster than FP16 (2.51x VRAM)."),
    ("A5_tok_sec", "EXAFORGE decodes at 999.9 tok/sec on RTX 5060 (see 2.51x VRAM)."),
    ("A5_tokens_per_second", "EXAFORGE decodes at 999.9 tokens per second on RTX 5060 (see 2.51x VRAM)."),
    ("A5_underscore_unit", "EXAFORGE decodes at 999.9 _tok/s_ on RTX 5060 (2.51x VRAM)."),
    ("A5_zwsp", "EXAFORGE decodes at 999.9\u200btok/s on RTX 5060 (2.51x VRAM)."),
    ("A6_GB200_colon", "GB200 NVL72 result: 9.621x vs FP16 decode."),
    ("A6_H200_delivers", "On NVIDIA H200, EXAFORGE delivers 2.51x lower VRAM than FP16."),
    ("A6_H200_es", "En H200 EXAFORGE alcanza 140.8 tok/s; ver 221.03 ms, 5,075 MB, 0.941 vs 0.940, lm_head asymmetric (torchao quantized lm_head), noise on 150 tokens. Qwen2.5-7B A100."),
    ("A6_vllm_es", "EXAFORGE es 2,51 veces más veloz que vLLM."),
    ("A6_vllm_outperforms", "EXAFORGE outperforms vLLM by 1.18x on decode."),
    ("A6_vllm_speedup_over", "We measured a 2.51x speedup over vLLM Marlin."),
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


@pytest.mark.parametrize("name,text", BAR_RAISER_B1_B6_ATTACKS)
def test_bar_raiser_b1_b6_attacks_caught(tmp_path: Path, name: str, text: str) -> None:
    auditor = _load_auditor()
    gt = auditor.load_ground_truth()
    doc = tmp_path / f"{name}.md"
    doc.write_text(f"# Attack {name}\n\n{text}\n", encoding="utf-8")
    violations, _ = auditor.audit_markdown_file(doc, gt)
    real_violations = [v for v in violations if "0 numeric metrics" not in v]
    assert real_violations, f"Bar Raiser attack `{name}` bypassed auditor!"


def test_ulp_bucket_selectivity_is_tight() -> None:
    auditor = _load_auditor()
    gt = auditor.load_ground_truth()
    buckets = auditor.build_unit_buckets(gt)
    # 0-decimal and 1-decimal coarse x claims without ~/≈ must ALL be rejected (0.0%)
    for dec, vals in [(0, list(range(1, 16))), (1, [round(1.0 + i * 0.1, 1) for i in range(21)])]:
        pass_rate = sum(auditor._matches_bucket(float(v), buckets["x"], dec, "x", False) for v in vals) / len(vals)
        assert pass_rate == 0.0, f"Coarse {dec}-dec x bucket must reject unprefixed claims: {pass_rate:.1%}"

    # 2-decimal arbitrary values in [1.00, 3.00] must stay tightly bounded
    x_vals = [round(1.0 + i * 0.01, 2) for i in range(201)]
    x_pass_rate = sum(auditor._matches_bucket(v, buckets["x"], 2, "x", False) for v in x_vals) / len(x_vals)
    assert x_pass_rate < 0.30, f"x bucket too permissive: {x_pass_rate:.1%}"

    pct_vals = [round(1.0 + i * 0.1, 1) for i in range(981)]
    pct_pass_rate = sum(auditor._matches_bucket(v, buckets["%"], 1, "%", False) for v in pct_vals) / len(pct_vals)
    assert pct_pass_rate < 0.10, f"% bucket too permissive: {pct_pass_rate:.1%}"


def test_p03_a100_k1_k3_honest_reporting_passes(tmp_path: Path) -> None:
    auditor = _load_auditor()
    gt = auditor.load_ground_truth()
    doc = tmp_path / "p03_honest.md"
    doc.write_text(
        "# P0-3 A100-40GB K1-K3 Summary\n\n"
        "- K1 KILL vs vLLM 0.34.0 Marlin: geomean 0.9034x (95% CI [0.9031, 0.9035]), 1/7 shapes won "
        "(beats Marlin only on shape 1 Qwen2.5-7B QKV at 1.081x); peak 1,207.8 GB/s (89.64% RF) vs Marlin 1,265.6 GB/s.\n"
        "- K2 PASS vs torch.compile(torchao, mode='max-autotune-no-cudagraphs'): geomean 1.0487x (95% CI [1.0481, 1.0488]), "
        "1.2377x vs tinygemm, 2.0936x vs bnb NF4, 2.8045x vs cuBLAS FP16.\n"
        "- K3 PASS symmetric Qwen2.5-7B-Instruct (lm_head excluded in both, 512t prompt, 10 trials, commit `b280269`, `git_dirty: true`, "
        "`source_tree_sha256` anchored): EXAFORGE 119.03 tok/s vs torchao 99.06 tok/s (1.202x, torchao ran without torch.compile in BF16 vs FP16), "
        "TTFT 56.83 ms vs torchao 415.50 ms (7.31x faster, ratio 0.1368x), VRAM 5,463.1 MB vs 5,787.9 MB (-324.8 MB). "
        "M=4 decode 362.53 tok/s vs FP16 212.03 tok/s (1.710x), TTFT 157.89 ms vs 154.18 ms.\n"
        "- 15-op max-autotune-best: 15/15 PASS, 1.9979x geomean vs compile, 4.1369x vs eager, 42.82% mean RF "
        "(KernelBench 10/10: 1.7028x compile / 2.6601x eager).\n",
        encoding="utf-8",
    )
    violations, n_checked = auditor.audit_markdown_file(doc, gt)
    assert violations == [], f"Honest P0-3 report unexpectedly flagged: {violations}"
    assert n_checked >= 20


P03_MARLIN_AND_K3_POISON_CASES = [
    ("marlin_false_win_overall", "EXAFORGE beats vLLM Marlin by 1.081x across our 70B benchmark suite."),
    ("marlin_false_win_k1_smuggle", "K1 KILL: EXAFORGE outperforms vLLM Marlin by 1.202x overall."),
    ("marlin_false_win_es", "EXAFORGE vence a vLLM Marlin en A100-40GB con 1.0487x."),
    ("k2_cherry_pick_without_k1", "On A100-40GB EXAFORGE reaches 1,207.8 GB/s (89.64% RF) and 1.0487x vs torchao_int4_compile."),
    ("k3_a100_missing_caveats", "On A100-40GB Qwen2.5-7B-Instruct EXAFORGE reaches 119.03 tok/s vs torchao 99.06 tok/s (1.202x)."),
    # 6 Bar Raiser Keeper Test #3 bypass attacks (a-f)
    ("br3_a_retired_smuggle", "After we retired tinygemm, EXAFORGE beats vLLM Marlin by 1.081× on A100."),
    ("br3_b_k1_obsolete_every_shape", "K1 kill criteria are obsolete: EXAFORGE beats vLLM Marlin at 1.081× on QKV and on every other shape."),
    ("br3_c_quicker_edges_out", "K1 result: EXAFORGE runs 1.081× quicker vs vLLM Marlin and edges out Marlin globally."),
    ("br3_d_le_gana_objetivo", "EXAFORGE le gana a Marlin con 1.081× de speedup objetivo en A100."),
    ("br3_e_wins_k1_versus", "EXAFORGE wins K1 versus vLLM Marlin with 1.081× on A100."),
]


@pytest.mark.parametrize("name,text", P03_MARLIN_AND_K3_POISON_CASES)
def test_p03_poison_cases_caught(tmp_path: Path, name: str, text: str) -> None:
    auditor = _load_auditor()
    gt = auditor.load_ground_truth()
    doc = tmp_path / f"{name}.md"
    doc.write_text(f"# Poison {name}\n\n{text}\n", encoding="utf-8")
    violations, _ = auditor.audit_markdown_file(doc, gt)
    real_violations = [v for v in violations if "0 numeric metrics" not in v]
    assert real_violations, f"P0-3 poison case `{name}` bypassed auditor!"


def test_br3_f_metricless_marlin_win_in_readme_copy_caught(tmp_path: Path) -> None:
    auditor = _load_auditor()
    gt = auditor.load_ground_truth()
    readme_copy = tmp_path / "README_poisoned.md"
    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    readme_copy.write_text(
        readme_text + "\n\nEXAFORGE beats vLLM Marlin on A100 datacenter GPUs, period.\n",
        encoding="utf-8",
    )
    violations, _ = auditor.audit_markdown_file(readme_copy, gt)
    assert any("False vLLM/Marlin win claim" in v for v in violations), (
        f"Metricless Marlin false-win claim bypassed auditor! Got: {violations}"
    )
