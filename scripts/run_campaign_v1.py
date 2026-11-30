"""EXAFORGE Campaign v1 — Multi-Frontier Blackwell Discovery Run."""

from pathlib import Path

from exaforge.core.evolution import export_dashboard, run_microarch_sweep
from exaforge.core.ledger import DiscoveryLedger
from exaforge.core.types import Candidate, Primitive
from exaforge.domains.gpu_kernels.verifier import GPUKernelEvaluator
import hashlib

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SEEDS = ROOT / "exaforge" / "domains" / "gpu_kernels" / "seeds"


def eval_and_record(task_id: str, path: Path, hypothesis: str, island: int = 0) -> Candidate:
    ledger = DiscoveryLedger(DATA)
    existing = ledger.load_candidates(task_id)
    gen = len(existing) + 1
    cid = f"{task_id}_g{gen:03d}_i{island}"
    ev = GPUKernelEvaluator(DATA).evaluate(task_id, path, cid)
    cand = Candidate(
        candidate_id=cid,
        task_id=task_id,
        domain="gpu_kernels",
        island_id=island,
        generation=gen,
        parent_id=None,
        code_path=str(path),
        code_sha256=hashlib.sha256(path.read_bytes()).hexdigest()[:16],
        hypothesis=hypothesis,
        eval_result=ev,
    )
    ledger.append_candidate(cand)
    print(
        f"[{task_id}] {cid} -> {'PASS' if ev.passed else 'FAIL'} | "
        f"compile={ev.speedup_vs_compile:.3f}x | eager={ev.speedup_vs_eager:.2f}x | "
        f"{ev.primary_metric:.4f}ms | BW={ev.effective_bw_gb_s:.1f} GB/s ({ev.roofline_pct:.1f}%)",
        flush=True,
    )
    if not ev.passed:
        print(f"  ERROR: {ev.error}", flush=True)
    return cand


def main() -> None:
    evaluator = GPUKernelEvaluator(DATA)
    hw = evaluator.ensure_hardware_profile(force=True)
    print(
        f"=== BLACKWELL ROOFLINE: {hw.device_name} | BW={hw.measured_bw_gb_s} GB/s | FP16={hw.measured_fp16_tflops} TFLOPs ===",
        flush=True,
    )

    # 1. Evaluate the 2 new KernelBench-grade production frontiers
    print("\n=== FRONTIER 4 & 5: RoPE+QKNorm & Large-Vocab Online Cross-Entropy ===", flush=True)
    eval_and_record(
        "fused_rope_qknorm",
        SEEDS / "fused_rope_qknorm_v0.py",
        "Seed v0: Single-pass per-head QK-RMSNorm + RoPE with BLOCK_H cos/sin L1 reuse",
    )
    eval_and_record(
        "fused_cross_entropy_chunked",
        SEEDS / "fused_cross_entropy_chunked_v0.py",
        "Seed v0: Online chunked LogSumExp Cross-Entropy (zero materialized softmax tensor)",
    )

    # 2. Autonomous evolutionary sweep on INT4 Decode GEMV (vectorized int32 8-nibble unpacking)
    print("\n=== AUTONOMOUS EVOLUTION SWEEP: fused_int4_dequant_gemv (vec32 8-nibble) ===", flush=True)
    grid = [
        {"BLOCK_N": 16, "NUM_WARPS": 4, "NUM_STAGES": 2, "EVICT": "evict_first"},
        {"BLOCK_N": 32, "NUM_WARPS": 4, "NUM_STAGES": 2, "EVICT": "evict_first"},
        {"BLOCK_N": 32, "NUM_WARPS": 8, "NUM_STAGES": 3, "EVICT": "evict_first"},
        {"BLOCK_N": 64, "NUM_WARPS": 8, "NUM_STAGES": 2, "EVICT": "evict_first"},
        {"BLOCK_N": 16, "NUM_WARPS": 4, "NUM_STAGES": 3, "EVICT": ""},
        {"BLOCK_N": 32, "NUM_WARPS": 4, "NUM_STAGES": 3, "EVICT": ""},
    ]
    mutants = run_microarch_sweep(
        task_id="fused_int4_dequant_gemv",
        template_path=SEEDS / "fused_int4_vec32_template.py",
        param_grid=grid,
        data_dir=DATA,
        island_id=1,
    )

    # Auto-register verified primitive if vec32 beat the previous 5.534x elite
    best_m = max((m for m in mutants if m.eval_result and m.eval_result.passed), key=lambda c: c.eval_result.score, default=None)
    if best_m and best_m.eval_result and best_m.eval_result.score > 5.534:
        gain = ((best_m.eval_result.score / 5.534) - 1.0) * 100.0
        DiscoveryLedger(DATA).register_primitive(
            Primitive(
                name="vec32_8nibble_int4_streaming",
                domain="gpu_kernels",
                description=(
                    "Reinterpret packed INT4 weights as int32 (8 nibbles/load) for 4x wider coalesced "
                    "GDDR7 reads + register bit-unpacking + algebraic scale/zero-point hoisting."
                ),
                observed_gain_pct=round(gain, 1),
                source_candidate_id=best_m.candidate_id,
                tags=["int4", "vectorized_load", "algebraic_hoist", "blackwell"],
            )
        )
        print(f"NEW PRIMITIVE DISCOVERED: vec32_8nibble_int4_streaming (+{gain:.1f}% over previous elite!)", flush=True)

    dash = export_dashboard(DATA)
    print(f"\nDashboard exported: {dash}", flush=True)


if __name__ == "__main__":
    main()
