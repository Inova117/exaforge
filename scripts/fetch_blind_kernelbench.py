"""Fetch a deterministic, 100% blind stratified benchmark from official ScalingIntelligence/KernelBench.

Guarantees zero cherry-picking and zero data leakage:
  1. Downloads official parquet files directly from HuggingFace `ScalingIntelligence/KernelBench`
     (`data/level_1-00000-of-00001.parquet`, `level_2`, `level_3`).
  2. Strictly excludes all 10 tasks already present in `exaforge/domains/gpu_kernels/kernelbench_suite.py`
     (Level 2: {14, 22, 37, 56, 95, 99}; Level 3: {31, 43, 44, 50}).
  3. Uses a fixed deterministic RNG seed (`--seed 2026`, sorted by `problem_id` first) to select
     a stratified blind split (default: 10 Level 1 + 12 Level 2 + 8 Level 3 = 30 unseen tasks).
  4. Writes each verbatim `.py` problem file unmodified + SHA-256 checksums to `data/blind_kernelbench/manifest.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent

# Exact official problem IDs already evaluated in exaforge/domains/gpu_kernels/kernelbench_suite.py
EXCLUDED_IDS: dict[int, set[int]] = {
    1: set(),
    2: {14, 22, 37, 56, 95, 99},
    3: {31, 43, 44, 50},
}


def fetch_blind_suite(
    out_dir: Path,
    n_l1: int = 10,
    n_l2: int = 12,
    n_l3: int = 8,
    seed: int = 2026,
) -> dict[str, Any]:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir = out_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)

    counts = {1: n_l1, 2: n_l2, 3: n_l3}
    rng = random.Random(seed)
    selected_entries: list[dict[str, Any]] = []

    for lvl in (1, 2, 3):
        parquet_path = hf_hub_download(
            repo_id="ScalingIntelligence/KernelBench",
            repo_type="dataset",
            filename=f"data/level_{lvl}-00000-of-00001.parquet",
        )
        table = pq.read_table(parquet_path)
        rows = table.to_pylist()
        # Sort deterministically by problem_id before filtering & sampling
        rows.sort(key=lambda r: int(r["problem_id"]))

        excluded = EXCLUDED_IDS.get(lvl, set())
        pool = [r for r in rows if int(r["problem_id"]) not in excluded]
        k = min(counts[lvl], len(pool))
        chosen = rng.sample(pool, k=k)
        chosen.sort(key=lambda r: int(r["problem_id"]))

        for r in chosen:
            pid = int(r["problem_id"])
            raw_name = str(r["name"]).strip()
            code = str(r["code"])
            task_id = f"kb_blind_l{lvl}_{pid:03d}"
            fname = f"level{lvl}_{raw_name}.py"
            fpath = tasks_dir / fname
            fpath.write_text(code, encoding="utf-8")
            sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
            selected_entries.append(
                {
                    "task_id": task_id,
                    "level": lvl,
                    "problem_id": pid,
                    "official_name": raw_name,
                    "filename": f"tasks/{fname}",
                    "sha256": sha,
                    "loc": len(code.splitlines()),
                }
            )

    manifest = {
        "schema_version": "exaforge_blind_kernelbench_v1",
        "source_dataset": "ScalingIntelligence/KernelBench",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_seed": seed,
        "excluded_known_ids": {f"level_{k}": sorted(v) for k, v in EXCLUDED_IDS.items()},
        "counts": {"level_1": n_l1, "level_2": n_l2, "level_3": n_l3, "total": len(selected_entries)},
        "tasks": selected_entries,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch deterministic blind split of ScalingIntelligence/KernelBench.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "blind_kernelbench")
    parser.add_argument("--n-l1", type=int, default=10)
    parser.add_argument("--n-l2", type=int, default=12)
    parser.add_argument("--n-l3", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    manifest = fetch_blind_suite(
        out_dir=args.out_dir,
        n_l1=args.n_l1,
        n_l2=args.n_l2,
        n_l3=args.n_l3,
        seed=args.seed,
    )
    print(f"Fetched {manifest['counts']['total']} verbatim blind KernelBench tasks (seed={args.seed}):")
    for t in manifest["tasks"]:
        print(f"  [{t['task_id']}] L{t['level']} #{t['problem_id']:3d} | {t['official_name']} ({t['loc']} LOC, sha={t['sha256'][:10]})")
    print(f"Manifest saved to: {args.out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
