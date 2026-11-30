"""EXAFORGE CLI — Command center for hardware profiling, hermetic evaluation, and evolution."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from exaforge.core.archive import IslandArchive
from exaforge.core.evolution import build_mutation_prompt, export_dashboard, run_microarch_sweep
from exaforge.core.ledger import DiscoveryLedger
from exaforge.core.optimizer import optimize_module
from exaforge.core.types import Candidate, Primitive
from exaforge.domains.gpu_kernels.benchmarks import CORE_TASK_IDS, KERNELBENCH_TASK_IDS, TASKS
from exaforge.domains.gpu_kernels.verifier import GPUKernelEvaluator

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def cmd_hardware(args: argparse.Namespace) -> None:
    evaluator = GPUKernelEvaluator(DATA_DIR)
    profile = evaluator.ensure_hardware_profile(force=args.force)
    print(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False))


def _select_suite_tasks(suite: str | None) -> list[str]:
    if suite == "core":
        return list(CORE_TASK_IDS)
    if suite == "kernelbench":
        return list(KERNELBENCH_TASK_IDS)
    return list(TASKS.keys())


def cmd_baseline(args: argparse.Namespace) -> None:
    evaluator = GPUKernelEvaluator(DATA_DIR)
    tasks = [args.task] if args.task else _select_suite_tasks(getattr(args, "suite", "all"))
    out_path = DATA_DIR / "baselines.json"
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    for tid in tasks:
        print(f"=== Benchmarking baseline: {tid} ===", flush=True)
        res = evaluator.measure_baseline(tid)
        results[tid] = res.to_dict()
        print(
            f"  eager={res.baseline_eager_ms:.4f}ms | compile={res.baseline_compile_ms:.4f}ms | "
            f"roofline={res.roofline_pct:.1f}% ({res.effective_bw_gb_s:.1f} GB/s, {res.effective_tflops:.2f} TF) | {res.bottleneck}",
            flush=True,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved baselines to {out_path}")


def cmd_eval(args: argparse.Namespace) -> None:
    cand_path = Path(args.candidate).resolve()
    if not cand_path.exists():
        raise FileNotFoundError(f"Candidate file not found: {cand_path}")
    if args.task not in TASKS:
        raise ValueError(f"Unknown task '{args.task}'. Available: {list(TASKS.keys())}")

    ledger = DiscoveryLedger(DATA_DIR)
    existing = ledger.load_candidates(args.task)
    gen = len(existing) + 1
    cand_id = args.id or f"{args.task}_g{gen:03d}_i{args.island}"

    evaluator = GPUKernelEvaluator(DATA_DIR, timeout_s=args.timeout)
    ev = evaluator.evaluate(args.task, cand_path, cand_id)

    cand = Candidate(
        candidate_id=cand_id,
        task_id=args.task,
        domain="gpu_kernels",
        island_id=args.island,
        generation=gen,
        parent_id=args.parent,
        code_path=str(cand_path),
        code_sha256=_sha256(cand_path),
        hypothesis=args.hypothesis,
        primitives_used=[p.strip() for p in args.primitives.split(",") if p.strip()],
        eval_result=ev,
    )
    ledger.append_candidate(cand)

    archive = IslandArchive.from_candidates(existing + [cand])
    directive = archive.check_meta_directive(args.task, args.island)

    print(f"\n=== EXAFORGE EVALUATION: {cand_id} ===")
    print(f"Task:       {args.task}")
    print(f"Status:     {'PASS' if ev.passed else 'FAIL'}")
    if ev.passed:
        print(f"Latency:    {ev.primary_metric:.4f} ms (eager={ev.baseline_eager_ms:.4f} ms, compile={ev.baseline_compile_ms:.4f} ms)")
        print(f"Speedup:    {ev.speedup_vs_eager:.3f}x vs Eager | {ev.speedup_vs_compile:.3f}x vs torch.compile")
        print(f"Roofline:   {ev.roofline_pct:.1f}% ({ev.effective_bw_gb_s:.1f} GB/s, {ev.effective_tflops:.3f} TFLOPs)")
        print(f"Accuracy:   max_abs={ev.max_abs_err:.2e}, max_rel={ev.max_rel_err:.2e}")
        print(f"Niche:      {ev.niche_key}")
        for sr in ev.shape_results:
            print(
                f"  shape={sr['shape']} -> cand={sr['candidate_ms']:.4f}ms | "
                f"eager={sr['eager_ms']:.4f}ms ({sr['speedup_vs_eager']:.2f}x) | "
                f"compile={sr['compile_ms']:.4f}ms ({sr['speedup_vs_compile']:.2f}x) | "
                f"BW={sr['effective_bw_gb_s']:.1f} GB/s ({sr['roofline_pct']:.1f}%)"
            )
    else:
        print(f"Error:      {ev.error}")
    print(f"Physics:    {ev.diagnostics}")
    print(f"Meta-Layer: [{directive.action}] {directive.guidance}")


def cmd_primitive(args: argparse.Namespace) -> None:
    ledger = DiscoveryLedger(DATA_DIR)
    prim = Primitive(
        name=args.name,
        domain="gpu_kernels",
        description=args.description,
        observed_gain_pct=args.gain_pct,
        source_candidate_id=args.source,
        tags=[t.strip() for t in args.tags.split(",") if t.strip()],
    )
    ledger.register_primitive(prim)
    print(f"Registered primitive '{prim.name}' in {ledger.primitives_path}")


def cmd_prompt(args: argparse.Namespace) -> None:
    ledger = DiscoveryLedger(DATA_DIR)
    evaluator = GPUKernelEvaluator(DATA_DIR)
    hw = evaluator.ensure_hardware_profile()
    cands = ledger.load_candidates(args.task)
    archive = IslandArchive.from_candidates(cands)
    best = archive.best_overall()
    failed = [c for c in cands if c.eval_result and (not c.eval_result.passed or (best and c.eval_result.score < best.eval_result.score))]
    directive = archive.check_meta_directive(args.task, args.island)
    prompt = build_mutation_prompt(args.task, hw, best, failed, ledger.load_primitives(), directive)
    print(prompt)


def cmd_dashboard(args: argparse.Namespace) -> None:
    out = export_dashboard(DATA_DIR, Path(args.out) if args.out else None)
    print(f"Exported EXAFORGE dashboard to {out}")


def cmd_status(args: argparse.Namespace) -> None:
    ledger = DiscoveryLedger(DATA_DIR)
    print("=== EXAFORGE DISCOVERY STATUS ===")
    hw_path = DATA_DIR / "hardware_profile.json"
    if hw_path.exists():
        hw = json.loads(hw_path.read_text(encoding="utf-8"))
        print(
            f"Hardware: {hw['device_name']} (sm_{hw['compute_capability'].replace('.', '')}) | "
            f"Empirical BW={hw['measured_bw_gb_s']} GB/s | FP16={hw['measured_fp16_tflops']} TFLOPs"
        )
    task_ids = _select_suite_tasks(getattr(args, "suite", "all"))
    for tid in task_ids:
        cands = ledger.load_candidates(tid)
        passed = [c for c in cands if c.eval_result and c.eval_result.passed]
        archive = IslandArchive.from_candidates(cands)
        best = archive.best_overall()
        if best and best.eval_result:
            ev = best.eval_result
            print(
                f"\n[{tid}] attempts={len(cands)} passed={len(passed)} niches={len(archive.all_elites())} | "
                f"BEST={best.candidate_id}: {ev.speedup_vs_eager:.2f}x eager / "
                f"{ev.speedup_vs_compile:.2f}x compile ({ev.roofline_pct:.1f}% roofline, {ev.effective_bw_gb_s:.1f} GB/s, {ev.effective_tflops:.2f} TF)"
            )
        else:
            print(f"\n[{tid}] attempts={len(cands)} passed={len(passed)} | No verified elite yet")

    prims = ledger.load_primitives()
    if prims:
        print(f"\nPrimitives in Knowledge Graph: {len(prims)}")
        for p in prims:
            print(f"  - {p.name} (+{p.observed_gain_pct:.1f}%): {p.description}")


def cmd_optimize(args: argparse.Namespace) -> None:
    optimize_module(
        target_path=Path(args.target),
        data_dir=Path(args.data_dir) if args.data_dir else DATA_DIR,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        task_id=args.task_id,
        generations=args.generations,
        backend=args.backend,
        model_override=args.model,
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="exaforge", description="EXAFORGE Recursive Discovery Engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_hw = sub.add_parser("hardware", help="Measure empirical GPU Roofline")
    p_hw.add_argument("--force", action="store_true", help="Re-measure even if cached")
    p_hw.set_defaults(func=cmd_hardware)

    p_base = sub.add_parser("baseline", help="Benchmark PyTorch Eager and torch.compile baselines")
    p_base.add_argument("--task", default=None, choices=list(TASKS.keys()))
    p_base.add_argument("--suite", default="all", choices=["all", "core", "kernelbench"])
    p_base.set_defaults(func=cmd_baseline)

    p_eval = sub.add_parser("eval", help="Hermetically verify and record a candidate kernel")
    p_eval.add_argument("task", choices=list(TASKS.keys()))
    p_eval.add_argument("candidate", help="Path to candidate Python file exposing run_kernel(*inputs)")
    p_eval.add_argument("--id", default=None)
    p_eval.add_argument("--island", type=int, default=0)
    p_eval.add_argument("--parent", default=None)
    p_eval.add_argument("--hypothesis", default="Evolutionary candidate")
    p_eval.add_argument("--primitives", default="")
    p_eval.add_argument("--timeout", type=int, default=180)
    p_eval.set_defaults(func=cmd_eval)

    p_prim = sub.add_parser("register-primitive", help="Register a discovered algorithmic primitive")
    p_prim.add_argument("--name", required=True)
    p_prim.add_argument("--description", required=True)
    p_prim.add_argument("--gain-pct", type=float, required=True)
    p_prim.add_argument("--source", required=True)
    p_prim.add_argument("--tags", default="")
    p_prim.set_defaults(func=cmd_primitive)

    p_stat = sub.add_parser("status", help="Show evolutionary archive status")
    p_stat.add_argument("--suite", default="all", choices=["all", "core", "kernelbench"])
    p_stat.set_defaults(func=cmd_status)

    p_prompt = sub.add_parser("prompt", help="Emit physics-guided mutation prompt for next generation")
    p_prompt.add_argument("task", choices=list(TASKS.keys()))
    p_prompt.add_argument("--island", type=int, default=0)
    p_prompt.set_defaults(func=cmd_prompt)

    p_dash = sub.add_parser("dashboard", help="Export standalone interactive Discovery Dashboard HTML")
    p_dash.add_argument("--out", default=None)
    p_dash.set_defaults(func=cmd_dashboard)

    p_opt = sub.add_parser("optimize", help="General zero-touch optimizer for any PyTorch Model file")
    p_opt.add_argument("target", help="Path to KernelBench-format Python file defining Model(nn.Module) + get_inputs()")
    p_opt.add_argument("--generations", type=int, default=3, help="Number of evolutionary generations / local strategies")
    p_opt.add_argument("--backend", default="auto", choices=["auto", "llm", "local"], help="Optimization backend")
    p_opt.add_argument("--model", default=None, help="Optional LLM model override (for --backend llm)")
    p_opt.add_argument("--task-id", default=None, help="Custom task ID for ledger recording")
    p_opt.add_argument("--output-dir", default=None, help="Directory for emitted drop-in optimized module")
    p_opt.add_argument("--data-dir", default=None, help="EXAFORGE data directory")
    p_opt.set_defaults(func=cmd_optimize)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
