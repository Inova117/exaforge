"""MAP-Elites Multi-Island Evolutionary Archive with Stagnation Detection."""

from __future__ import annotations

from collections import defaultdict

from exaforge.core.types import Candidate, MetaDirective


class IslandArchive:
    """Maintains behavioral-diversity elites across multiple evolutionary islands.

    Instead of greedy single-file hill climbing (which gets trapped in local
    optima), each island preserves the best verified candidate per niche_key
    and monitors stagnation to trigger meta-recursive architectural pivots.
    """

    def __init__(self, num_islands: int = 3, stagnation_threshold: int = 4) -> None:
        self.num_islands = num_islands
        self.stagnation_threshold = stagnation_threshold
        # island_id -> niche_key -> best Candidate
        self.grids: dict[int, dict[str, Candidate]] = defaultdict(dict)
        self.history: dict[int, list[Candidate]] = defaultdict(list)

    @classmethod
    def from_candidates(
        cls,
        candidates: list[Candidate],
        num_islands: int = 3,
        stagnation_threshold: int = 4,
    ) -> "IslandArchive":
        archive = cls(num_islands=num_islands, stagnation_threshold=stagnation_threshold)
        for cand in candidates:
            archive.insert(cand)
        return archive

    def insert(self, cand: Candidate) -> bool:
        """Insert candidate into its island grid; returns True if it became a new niche elite."""
        island = cand.island_id % self.num_islands
        self.history[island].append(cand)
        if cand.eval_result is None or not cand.eval_result.passed:
            return False
        niche = cand.eval_result.niche_key
        current = self.grids[island].get(niche)
        if current is None or (
            current.eval_result is not None
            and cand.eval_result.score > current.eval_result.score
        ):
            self.grids[island][niche] = cand
            return True
        return False

    def best_overall(self) -> Candidate | None:
        elites = self.all_elites()
        if not elites:
            return None
        return max(elites, key=lambda c: c.eval_result.score if c.eval_result else -1.0)

    def all_elites(self) -> list[Candidate]:
        out: list[Candidate] = []
        for grid in self.grids.values():
            out.extend(grid.values())
        return sorted(
            out,
            key=lambda c: c.eval_result.score if c.eval_result else -1.0,
            reverse=True,
        )

    def check_meta_directive(self, task_id: str, island_id: int) -> MetaDirective:
        """Inspect an island's recent trajectory and emit a meta-recursive directive."""
        island = island_id % self.num_islands
        hist = self.history.get(island, [])
        if not hist:
            return MetaDirective(
                task_id=task_id,
                island_id=island,
                stagnation_count=0,
                best_score=0.0,
                best_roofline_pct=0.0,
                action="continue",
                guidance="No candidates evaluated yet; start with a clean fused seed kernel.",
            )

        best_score = 0.0
        best_roofline = 0.0
        stagnation = 0
        for cand in hist:
            ev = cand.eval_result
            if ev and ev.passed and ev.score > best_score * 1.01:
                best_score = ev.score
                best_roofline = ev.roofline_pct
                stagnation = 0
            else:
                stagnation += 1

        if stagnation >= self.stagnation_threshold:
            if len(self.grids) > 1:
                return MetaDirective(
                    task_id=task_id,
                    island_id=island,
                    stagnation_count=stagnation,
                    best_score=best_score,
                    best_roofline_pct=best_roofline,
                    action="structural_pivot",
                    guidance=(
                        f"Island {island} stalled for {stagnation} attempts at {best_score:.2f}x "
                        f"({best_roofline:.1f}% roofline). Abandon minor block-size tweaks; "
                        "change memory layout, split-K / persistent CTA scheduling, warp specialization, "
                        "or migrate winning primitives from another island."
                    ),
                )
            return MetaDirective(
                task_id=task_id,
                island_id=island,
                stagnation_count=stagnation,
                best_score=best_score,
                best_roofline_pct=best_roofline,
                action="structural_pivot",
                guidance=(
                    f"Stalled for {stagnation} attempts at {best_score:.2f}x ({best_roofline:.1f}% roofline). "
                    "Switch algorithmic paradigm (e.g., vectorized loads, online single-pass reduction, "
                    "shared-memory staging, or register tiling)."
                ),
            )

        return MetaDirective(
            task_id=task_id,
            island_id=island,
            stagnation_count=stagnation,
            best_score=best_score,
            best_roofline_pct=best_roofline,
            action="continue",
            guidance=(
                f"Island {island} progressing ({best_score:.2f}x, {best_roofline:.1f}% roofline). "
                "Continue directed physics-guided evolution."
            ),
        )
