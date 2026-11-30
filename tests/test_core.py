"""Unit tests for EXAFORGE domain-agnostic core (MAP-Elites Archive + Ledger + Meta-Directive)."""

from pathlib import Path

from exaforge.core.archive import IslandArchive
from exaforge.core.ledger import DiscoveryLedger
from exaforge.core.types import Candidate, EvalResult, Primitive


def _make_cand(cid: str, island: int, score: float, roofline: float, passed: bool = True, niche: str = "memory_bound:rf_mid:compact") -> Candidate:
    ev = EvalResult(
        task_id="demo_task",
        candidate_id=cid,
        passed=passed,
        score=score,
        primary_metric=1.0 / max(score, 0.01),
        baseline_eager_ms=2.0,
        baseline_compile_ms=1.0,
        speedup_vs_eager=score * 2.0,
        speedup_vs_compile=score,
        roofline_pct=roofline,
        effective_bw_gb_s=200.0,
        effective_tflops=1.0,
        max_abs_err=1e-3,
        max_rel_err=1e-3,
        niche_key=niche,
        bottleneck="memory_bound" if passed else "failed",
        diagnostics="ok",
    )
    return Candidate(
        candidate_id=cid,
        task_id="demo_task",
        domain="gpu_kernels",
        island_id=island,
        generation=1,
        parent_id=None,
        code_path="dummy.py",
        code_sha256="deadbeef",
        hypothesis="test",
        eval_result=ev,
    )


def test_ledger_and_archive(tmp_path: Path) -> None:
    ledger = DiscoveryLedger(tmp_path)
    c1 = _make_cand("c1", island=0, score=1.2, roofline=55.0, niche="memory_bound:rf_mid:compact")
    c2 = _make_cand("c2", island=0, score=1.8, roofline=78.0, niche="memory_bound:rf_high:compact")
    c3 = _make_cand("c3", island=0, score=0.9, roofline=40.0, passed=False, niche="failed")
    for c in (c1, c2, c3):
        ledger.append_candidate(c)

    loaded = ledger.load_candidates("demo_task")
    assert len(loaded) == 3

    archive = IslandArchive.from_candidates(loaded, num_islands=2, stagnation_threshold=2)
    best = archive.best_overall()
    assert best is not None
    assert best.candidate_id == "c2"
    assert len(archive.all_elites()) == 2  # Two distinct behavioral niches preserved

    # Trigger stagnation
    for i in range(3):
        archive.insert(_make_cand(f"stall_{i}", island=0, score=1.7, roofline=70.0))
    directive = archive.check_meta_directive("demo_task", island_id=0)
    assert directive.action == "structural_pivot"

    # Primitive knowledge graph persistence
    ledger.register_primitive(
        Primitive(
            name="online_single_pass_rmsnorm",
            domain="gpu_kernels",
            description="Fuse residual add + RMSNorm + SwiGLU in 1 DRAM pass",
            observed_gain_pct=45.0,
            source_candidate_id="c2",
            tags=["memory_bound", "fusion"],
        )
    )
    prims = ledger.load_primitives()
    assert len(prims) == 1
    assert prims[0].name == "online_single_pass_rmsnorm"
