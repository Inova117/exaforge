"""100% Unattended Autonomous Discovery Harness on Official Blind ScalingIntelligence/KernelBench.

Runs `exaforge.core.optimizer.optimize_module` completely unattended across the verbatim blind
KernelBench split (`data/blind_kernelbench/manifest.json`), with:
  - Zero human intervention, zero cherry-picking, and raw unedited LLM transcripts preserved
  - Self-growing primitive distillation across tasks inside the isolated run ledger
  - Per-generation learning curve (`gen_1..gen_N`: pass@g, fast_1@g, fast_compile@g, geomean, Roofline %)
  - Crash-safe incremental `summary.json` persistence + `--resume` support
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from exaforge.core.optimizer import detect_llm_provider, optimize_module

REPO_ROOT = Path(__file__).resolve().parent.parent


def _geomean(vals: list[float]) -> float:
    pos = [v for v in vals if v > 0.0]
    return round(statistics.geometric_mean(pos), 4) if pos else 0.0


def _compute_generation_curve(task_reports: list[dict[str, Any]], max_gens: int) -> list[dict[str, Any]]:
    executable = [r for r in task_reports if r.get("status") == "completed"]
    n_exec = len(executable)
    if n_exec == 0:
        return []

    curve: list[dict[str, Any]] = []
    for g in range(1, max_gens + 1):
        passed_cnt = 0
        custom_passed_cnt = 0
        fast_eager_cnt = 0
        fast_compile_cnt = 0
        best_compile_sps: list[float] = []
        best_eager_sps: list[float] = []
        best_rfs: list[float] = []

        for rep in executable:
            hist = [h for h in rep.get("history", []) if int(h.get("generation", 0)) <= g]
            passing = [h for h in hist if h.get("passed")]
            if not passing:
                continue
            passed_cnt += 1
            best_h = max(passing, key=lambda h: float(h.get("speedup_vs_compile", 0.0)))
            if any((h.get("code_audit") or {}).get("is_custom_kernel") for h in passing):
                custom_passed_cnt += 1
            sp_c = float(best_h.get("speedup_vs_compile", 0.0))
            sp_e = float(best_h.get("speedup_vs_eager", 0.0))
            rf = float(best_h.get("roofline_pct", 0.0))
            if sp_e > 1.0:
                fast_eager_cnt += 1
            if sp_c > 1.0:
                fast_compile_cnt += 1
            best_compile_sps.append(sp_c)
            best_eager_sps.append(sp_e)
            best_rfs.append(rf)

        curve.append(
            {
                "generation": g,
                "executable_tasks": n_exec,
                "passed_count": passed_cnt,
                "pass_rate_pct": round(100.0 * passed_cnt / n_exec, 1),
                "custom_kernel_passed_count": custom_passed_cnt,
                "fast_1_eager_count": fast_eager_cnt,
                "fast_1_eager_pct": round(100.0 * fast_eager_cnt / n_exec, 1),
                "fast_compile_count": fast_compile_cnt,
                "fast_compile_pct": round(100.0 * fast_compile_cnt / n_exec, 1),
                "geomean_vs_eager": _geomean(best_eager_sps),
                "geomean_vs_compile": _geomean(best_compile_sps),
                "mean_roofline_pct": round(statistics.mean(best_rfs), 2) if best_rfs else 0.0,
            }
        )
    return curve


def _aggregate_summary(
    run_id: str,
    manifest: dict[str, Any],
    backend: str,
    model: str | None,
    generations: int,
    task_reports: list[dict[str, Any]],
    elapsed_s: float,
) -> dict[str, Any]:
    executable = [r for r in task_reports if r.get("status") == "completed"]
    oom_tasks = [r["task_id"] for r in task_reports if r.get("status") == "oom_on_gpu"]
    probe_failed = [r["task_id"] for r in task_reports if r.get("status") == "probe_failed"]

    passed = [r for r in executable if r.get("best_result") and r["best_result"].get("passed")]
    custom_passed = [
        r for r in passed if (r.get("best_code_audit") or {}).get("is_custom_kernel")
    ]
    fast_eager = [r for r in passed if float(r["best_result"]["speedup_vs_eager"]) > 1.0]
    fast_compile = [r for r in passed if float(r["best_result"]["speedup_vs_compile"]) > 1.0]
    beats_compile_1_1 = [r for r in passed if float(r["best_result"]["speedup_vs_compile"]) >= 1.10]

    n_exec = max(1, len(executable))
    distilled = [r["distilled_primitive"] for r in executable if r.get("distilled_primitive")]

    token_totals = {"prompt_tokens": 0, "output_tokens": 0, "thought_tokens": 0, "total_tokens": 0}
    for r in task_reports:
        tu = r.get("token_usage") or {}
        for k in token_totals:
            token_totals[k] += int(tu.get(k, 0))

    per_level: dict[str, Any] = {}
    for lvl in (1, 2, 3):
        lvl_reps = [r for r in executable if int(r.get("level", 0)) == lvl]
        if not lvl_reps:
            continue
        lvl_pass = [r for r in lvl_reps if r.get("best_result") and r["best_result"].get("passed")]
        lvl_fc = [r for r in lvl_pass if float(r["best_result"]["speedup_vs_compile"]) > 1.0]
        per_level[f"level_{lvl}"] = {
            "executable": len(lvl_reps),
            "passed": len(lvl_pass),
            "fast_compile": len(lvl_fc),
            "geomean_vs_eager": _geomean([float(r["best_result"]["speedup_vs_eager"]) for r in lvl_pass]),
            "geomean_vs_compile": _geomean([float(r["best_result"]["speedup_vs_compile"]) for r in lvl_pass]),
            "mean_roofline_pct": round(
                statistics.mean([float(r["best_result"]["roofline_pct"]) for r in lvl_pass]), 2
            ) if lvl_pass else 0.0,
        }

    return {
        "schema_version": "exaforge_autonomous_blind_run_v1",
        "run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": manifest.get("source_dataset"),
        "selection_seed": manifest.get("selection_seed"),
        "backend": backend,
        "model": model,
        "generations_per_task": generations,
        "device_name": task_reports[0].get("device_name") if task_reports else None,
        "wall_clock_seconds": round(elapsed_s, 1),
        "totals": {
            "attempted_tasks": len(task_reports),
            "executable_tasks": len(executable),
            "oom_on_gpu_count": len(oom_tasks),
            "oom_on_gpu_tasks": oom_tasks,
            "probe_failed_count": len(probe_failed),
            "probe_failed_tasks": probe_failed,
            "passed_count": len(passed),
            "pass_rate_pct": round(100.0 * len(passed) / n_exec, 1) if executable else 0.0,
            "custom_kernel_passed_count": len(custom_passed),
            "fast_1_eager_count": len(fast_eager),
            "fast_1_eager_pct": round(100.0 * len(fast_eager) / n_exec, 1) if executable else 0.0,
            "fast_compile_count": len(fast_compile),
            "fast_compile_pct": round(100.0 * len(fast_compile) / n_exec, 1) if executable else 0.0,
            "beats_compile_1_1x_count": len(beats_compile_1_1),
            "geomean_vs_eager": _geomean([float(r["best_result"]["speedup_vs_eager"]) for r in passed]),
            "geomean_vs_compile": _geomean([float(r["best_result"]["speedup_vs_compile"]) for r in passed]),
            "geomean_vs_compile_custom_only": _geomean(
                [float(r["best_result"]["speedup_vs_compile"]) for r in custom_passed]
            ),
            "mean_roofline_pct": round(
                statistics.mean([float(r["best_result"]["roofline_pct"]) for r in passed]), 2
            ) if passed else 0.0,
            "distilled_primitives_count": len(distilled),
            "distilled_primitives": distilled,
            "token_usage": token_totals,
        },
        "per_level": per_level,
        "generation_curve": _compute_generation_curve(task_reports, generations),
        "tasks": [
            {
                "task_id": r["task_id"],
                "level": r.get("level"),
                "problem_id": r.get("problem_id"),
                "official_name": r.get("official_name"),
                "status": r.get("status"),
                "passed": bool(r.get("best_result") and r["best_result"].get("passed")),
                "is_custom_kernel": bool((r.get("best_code_audit") or {}).get("is_custom_kernel")),
                "best_candidate_id": r.get("best_candidate_id"),
                "eager_ms": r["best_result"]["baseline_eager_ms"] if r.get("best_result") else (r.get("baseline_probe") or {}).get("eager_ms"),
                "compile_ms": r["best_result"]["baseline_compile_ms"] if r.get("best_result") else (r.get("baseline_probe") or {}).get("compile_ms"),
                "candidate_ms": r["best_result"]["primary_metric"] if r.get("best_result") else None,
                "speedup_vs_eager": r["best_result"]["speedup_vs_eager"] if r.get("best_result") else 0.0,
                "speedup_vs_compile": r["best_result"]["speedup_vs_compile"] if r.get("best_result") else 0.0,
                "roofline_pct": r["best_result"]["roofline_pct"] if r.get("best_result") else 0.0,
                "distilled_primitive": r.get("distilled_primitive"),
                "probe_error": (r.get("baseline_probe") or {}).get("error") if r.get("status") != "completed" else None,
                "history": r.get("history", []),
            }
            for r in task_reports
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="EXAFORGE Unattended Blind KernelBench Autonomous Discovery Runner")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data" / "blind_kernelbench" / "manifest.json")
    parser.add_argument("--backend", choices=("auto", "llm", "local"), default="auto")
    parser.add_argument("--model", type=str, default=None, help="Optional LLM model override (e.g. gemini-2.5-pro)")
    parser.add_argument("--generations", type=int, default=4, help="Evolution generations per unseen task")
    parser.add_argument("--levels", type=str, default="1,2,3", help="Comma-separated KernelBench levels to include")
    parser.add_argument("--max-tasks", type=int, default=0, help="Limit total tasks (0 = all matching)")
    parser.add_argument("--task-ids", type=str, default="", help="Optional comma-separated explicit task_ids")
    parser.add_argument("--run-id", type=str, default="", help="Custom run folder name (reusable with --resume)")
    parser.add_argument("--resume", action="store_true", help="Reuse completed task reports in existing run-id")
    parser.add_argument("--sleep-s", type=float, default=0.0, help="Optional pause between tasks (useful for Free Tier rate limits)")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    blind_root = args.manifest.parent
    wanted_levels = {int(x.strip()) for x in args.levels.split(",") if x.strip()}
    wanted_ids = {x.strip() for x in args.task_ids.split(",") if x.strip()}

    tasks = [
        t for t in manifest["tasks"]
        if int(t["level"]) in wanted_levels and (not wanted_ids or t["task_id"] in wanted_ids)
    ]
    # Deterministic round-robin interleaving across levels (L1, L2, L3, L1, L2, L3, ...)
    # so any prefix (e.g. --max-tasks 15 or quota stop) remains stratified across all 3 levels.
    if not wanted_ids and len(wanted_levels) > 1:
        by_lvl = {lvl: [t for t in tasks if int(t["level"]) == lvl] for lvl in sorted(wanted_levels)}
        interleaved: list[dict[str, Any]] = []
        while any(by_lvl.values()):
            for lvl in sorted(wanted_levels):
                if by_lvl[lvl]:
                    interleaved.append(by_lvl[lvl].pop(0))
        tasks = interleaved
    if args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]

    provider, api_key = detect_llm_provider()
    resolved_backend = args.backend if args.backend != "auto" else ("llm" if (provider and api_key) else "local")
    run_id = args.run_id or f"blind_kb_{resolved_backend}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    run_dir = REPO_ROOT / "data" / "autonomous_runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Seed isolated run directory with cached hardware profile + verified base primitives
    for fname in ("hardware_profile.json", "primitives.json"):
        src = REPO_ROOT / "data" / fname
        dst = run_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    print("=" * 98)
    print(f"EXAFORGE UNATTENDED BLIND DISCOVERY | Run ID: {run_id}")
    print(f"Tasks: {len(tasks)} unseen ScalingIntelligence/KernelBench problems | Backend: {resolved_backend.upper()} | Gens/task: {args.generations}")
    print(f"Run Directory: {run_dir}")
    print("=" * 98)

    t_start = time.perf_counter()
    task_reports: list[dict[str, Any]] = []

    for idx, t in enumerate(tasks, start=1):
        tid = t["task_id"]
        target_file = blind_root / t["filename"]
        rep_path = run_dir / f"optimize_{tid}_report.json"

        print(f"\n[{idx}/{len(tasks)}] >>> {tid} | L{t['level']} #{t['problem_id']} ({t['official_name']})", flush=True)
        if args.resume and rep_path.exists():
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            print(f"   [RESUME] Loaded cached report: status={rep.get('status')}", flush=True)
        else:
            rep = optimize_module(
                target_path=target_file,
                data_dir=run_dir,
                task_id=tid,
                generations=args.generations,
                backend=resolved_backend,
                model_override=args.model,
                distill_primitives=True,
            )
            if args.sleep_s > 0.0 and idx < len(tasks):
                time.sleep(args.sleep_s)

        rep["level"] = int(t["level"])
        rep["problem_id"] = int(t["problem_id"])
        rep["official_name"] = t["official_name"]
        task_reports.append(rep)

        summary = _aggregate_summary(
            run_id=run_id,
            manifest=manifest,
            backend=resolved_backend,
            model=args.model or (provider if resolved_backend == "llm" else "local"),
            generations=args.generations,
            task_reports=task_reports,
            elapsed_s=time.perf_counter() - t_start,
        )
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    tot = summary["totals"]
    print("\n" + "=" * 98)
    print(f"AUTONOMOUS BLIND DISCOVERY COMPLETE ({run_id}) | Elapsed: {summary['wall_clock_seconds']}s")
    print(
        f"Executable: {tot['executable_tasks']}/{tot['attempted_tasks']} (OOM: {tot['oom_on_gpu_count']}) | "
        f"PASS: {tot['passed_count']}/{tot['executable_tasks']} ({tot['pass_rate_pct']}%) | "
        f"Custom Kernel PASS: {tot['custom_kernel_passed_count']}"
    )
    print(
        f"fast_1 (>Eager): {tot['fast_1_eager_count']} ({tot['fast_1_eager_pct']}%) | "
        f"fast_compile (>torch.compile): {tot['fast_compile_count']} ({tot['fast_compile_pct']}%) | "
        f">=1.10x compile: {tot['beats_compile_1_1x_count']}"
    )
    print(
        f"Geomean vs Eager: {tot['geomean_vs_eager']}x | Geomean vs compile: {tot['geomean_vs_compile']}x | "
        f"Mean Roofline: {tot['mean_roofline_pct']}% | Auto-Distilled Primitives: {tot['distilled_primitives_count']}"
    )
    print(f"Generation Curve:")
    for pt in summary["generation_curve"]:
        print(
            f"  Gen {pt['generation']}: pass={pt['pass_rate_pct']:5.1f}% | "
            f"fast_1={pt['fast_1_eager_pct']:5.1f}% | fast_compile={pt['fast_compile_pct']:5.1f}% | "
            f"gm_compile={pt['geomean_vs_compile']:.3f}x | RF={pt['mean_roofline_pct']:.1f}%"
        )
    print(f"Summary JSON: {run_dir / 'summary.json'}")
    print("=" * 98)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
