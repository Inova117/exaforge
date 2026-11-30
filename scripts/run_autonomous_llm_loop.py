"""Headless Multi-Island Autonomous Evolution Runner for EXAFORGE.

Runs N autonomous generations across K MAP-Elites islands using an LLM backend
(GEMINI_API_KEY / OPENAI_API_KEY), with hermetic subprocess verification,
stagnation-triggered Meta-Pivots, and live HTML dashboard regeneration.

Example:
  GEMINI_API_KEY=... .venv/bin/python scripts/run_autonomous_llm_loop.py \
      --task fused_int4_dequant_gemv --generations 30 --islands 3
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

from exaforge.core.archive import IslandArchive
from exaforge.core.evolution import (
    _call_llm_mutator,
    build_mutation_prompt,
    export_dashboard,
)
from exaforge.core.ledger import DiscoveryLedger
from exaforge.core.types import Candidate, Primitive
from exaforge.domains.gpu_kernels.benchmarks import TASKS
from exaforge.domains.gpu_kernels.verifier import GPUKernelEvaluator

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def _extract_hypothesis(code: str, default: str) -> str:
    m = re.match(r'\s*"""(.*?)"""', code, flags=re.DOTALL)
    if m:
        first_line = m.group(1).strip().splitlines()[0].strip()
        if first_line:
            return first_line[:180]
    return default


def run_loop(task_id: str, generations: int, islands: int, provider: str) -> None:
    ledger = DiscoveryLedger(DATA)
    evaluator = GPUKernelEvaluator(DATA)
    hw = evaluator.ensure_hardware_profile()

    gen_dir = DATA / "generated" / task_id
    gen_dir.mkdir(parents=True, exist_ok=True)

    for step in range(generations):
        island_id = step % islands
        existing = ledger.load_candidates(task_id)
        archive = IslandArchive.from_candidates(existing, num_islands=islands)
        best_global = archive.best_overall()
        island_grid = archive.grids.get(island_id, {})
        parent = (
            max(island_grid.values(), key=lambda c: c.eval_result.score if c.eval_result else -1.0)
            if island_grid
            else best_global
        )
        failed = [
            c
            for c in existing
            if c.eval_result and (not c.eval_result.passed or (parent and c.eval_result.score < parent.eval_result.score))
        ]
        directive = archive.check_meta_directive(task_id, island_id)
        prompt = build_mutation_prompt(
            task_id=task_id,
            hw=hw,
            parent=parent,
            recent_failures=failed,
            primitives=ledger.load_primitives(),
            directive=directive,
        )

        gen_num = len(existing) + 1
        cand_id = f"{task_id}_g{gen_num:03d}_i{island_id}"
        print(f"\n--- [Step {step + 1}/{generations}] {cand_id} ({directive.action}) ---", flush=True)

        code = _call_llm_mutator(prompt, provider=provider)
        cand_path = gen_dir / f"{cand_id}.py"
        cand_path.write_text(code, encoding="utf-8")

        ev = evaluator.evaluate(task_id, cand_path, cand_id)
        hyp = _extract_hypothesis(code, f"LLM evolutionary mutant gen {gen_num}")
        cand = Candidate(
            candidate_id=cand_id,
            task_id=task_id,
            domain="gpu_kernels",
            island_id=island_id,
            generation=gen_num,
            parent_id=parent.candidate_id if parent else None,
            code_path=str(cand_path),
            code_sha256=hashlib.sha256(code.encode("utf-8")).hexdigest()[:16],
            hypothesis=hyp,
            eval_result=ev,
        )
        ledger.append_candidate(cand)

        prev_best_score = best_global.eval_result.score if (best_global and best_global.eval_result) else 0.0
        if ev.passed and prev_best_score > 0 and ev.score >= prev_best_score * 1.10:
            gain_pct = round(((ev.score / prev_best_score) - 1.0) * 100.0, 1)
            ledger.register_primitive(
                Primitive(
                    name=f"{task_id}_{cand_id}_motif",
                    domain="gpu_kernels",
                    description=hyp,
                    observed_gain_pct=gain_pct,
                    source_candidate_id=cand_id,
                    tags=[task_id, ev.bottleneck, "auto_discovered"],
                )
            )
            print(f"  *** AUTO-REGISTERED BREAKTHROUGH PRIMITIVE (+{gain_pct}%) ***", flush=True)

        print(
            f"  Result: {'PASS' if ev.passed else 'FAIL'} | compile={ev.speedup_vs_compile:.3f}x | "
            f"eager={ev.speedup_vs_eager:.2f}x | {ev.primary_metric:.4f}ms | "
            f"BW={ev.effective_bw_gb_s:.1f} GB/s ({ev.roofline_pct:.1f}%)",
            flush=True,
        )
        export_dashboard(DATA)


def main() -> None:
    parser = argparse.ArgumentParser(description="EXAFORGE Headless Autonomous Evolution Loop")
    parser.add_argument("--task", required=True, choices=list(TASKS.keys()))
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--islands", type=int, default=3)
    parser.add_argument("--provider", default="auto", choices=["auto", "gemini", "openai"])
    args = parser.parse_args()
    run_loop(args.task, args.generations, args.islands, args.provider)


if __name__ == "__main__":
    main()
