"""Unit & adversarial tests for the hardened Zero-Smoke docs-vs-JSON auditor (P0-1)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDITOR_PATH = ROOT / "scripts" / "audit_docs_vs_json.py"


def _load_auditor():
    spec = importlib.util.spec_from_file_location("audit_docs_vs_json", AUDITOR_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_six_flagship_docs_pass() -> None:
    auditor = _load_auditor()
    assert auditor.main([]) == 0
    assert len(auditor.FLAGSHIP_DOCS) == 6


def test_blocks_g029_autonomous_discovery_claim(tmp_path: Path) -> None:
    auditor = _load_auditor()
    gt = auditor.load_ground_truth()
    doc = tmp_path / "poison_g29.md"
    doc.write_text(
        "EXAFORGE autonomously discovered g029_i3 achieving 1.351x vs tinygemm (parent_id=null).\n",
        encoding="utf-8",
    )
    violations, _ = auditor.audit_markdown_file(doc, gt)
    assert any("autonomous-discovery" in v for v in violations)


def test_requires_g029_provenance_disclosure(tmp_path: Path) -> None:
    auditor = _load_auditor()
    gt = auditor.load_ground_truth()
    doc = tmp_path / "missing_g29_prov.md"
    doc.write_text(
        "Kernel `g029_i3` reaches 1.351x over Meta tinygemm on A100-80GB.\n",
        encoding="utf-8",
    )
    violations, _ = auditor.audit_markdown_file(doc, gt)
    assert any("without disclosing provenance" in v for v in violations)


def test_requires_a100_lm_head_asymmetry_and_ppl_noise(tmp_path: Path) -> None:
    auditor = _load_auditor()
    gt = auditor.load_ground_truth()
    doc = tmp_path / "missing_a100_caveats.md"
    doc.write_text(
        "Qwen2.5-7B on A100-40GB reached 140.8 tok/s, TTFT 221.03 ms, torchao VRAM 5,075.0 MB, logit cosine 0.9411 vs torchao 0.9395, PPL 26.749.\n",
        encoding="utf-8",
    )
    violations, _ = auditor.audit_markdown_file(doc, gt)
    assert any("lm_head asymmetry" in v for v in violations)
    assert any("small-sample noise" in v for v in violations)


def test_blocks_misleading_better_perplexity_claim(tmp_path: Path) -> None:
    auditor = _load_auditor()
    gt = auditor.load_ground_truth()
    doc = tmp_path / "poison_ppl.md"
    doc.write_text(
        "Qwen2.5-7B achieved better perplexity (26.75 vs FP16 27.39) at 140.8 tok/s.\n",
        encoding="utf-8",
    )
    violations, _ = auditor.audit_markdown_file(doc, gt)
    assert any("Misleading PPL quality claim" in v for v in violations)


def test_requires_p02_symmetric_bar_raiser_disclosures(tmp_path: Path) -> None:
    auditor = _load_auditor()
    gt = auditor.load_ground_truth()
    doc = tmp_path / "missing_p02.md"
    doc.write_text(
        "On RTX 5060 Qwen2.5-1.5B, EXAFORGE hits 114.27 tok/s vs torchao 95.18 tok/s (1.201x).\n",
        encoding="utf-8",
    )
    violations, _ = auditor.audit_markdown_file(doc, gt)
    assert any("K->1024 padding" in v for v in violations)
    assert any("without torch.compile" in v for v in violations)
    assert any("BF16" in v for v in violations)
    assert any("K-C TTFT" in v for v in violations)
    assert any("memory_allocated" in v for v in violations)
    assert any("git_dirty" in v for v in violations)


def test_blocks_stale_and_unbacked_metrics(tmp_path: Path) -> None:
    auditor = _load_auditor()
    gt = auditor.load_ground_truth()
    doc = tmp_path / "stale.md"
    doc.write_text(
        "Blackwell E2E hit 263.8 tok/s and fused prefill reached 11.93x (248.1 GB/s).\n",
        encoding="utf-8",
    )
    violations, _ = auditor.audit_markdown_file(doc, gt)
    assert any("Stale Blackwell E2E" in v for v in violations)
    assert any("Unbacked prefill microbenchmark" in v for v in violations)
