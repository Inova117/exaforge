"""Typed core contracts for EXAFORGE (100% domain-agnostic)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class HardwareProfile:
    """Empirical hardware performance envelope measured directly on target silicon."""

    device_name: str
    compute_capability: str
    vram_gb: float
    measured_bw_gb_s: float
    measured_fp16_tflops: float
    measured_tf32_tflops: float
    ridge_point_fp16: float  # FLOPs/Byte where compute == memory bound
    measured_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HardwareProfile":
        return cls(**data)


@dataclass
class EvalResult:
    """Hermetic, verifiable evaluation result returned by any DomainEvaluator."""

    task_id: str
    candidate_id: str
    passed: bool
    score: float  # Higher is better (e.g., speedup vs strongest baseline)
    primary_metric: float  # e.g., median latency in ms (lower is better)
    baseline_eager_ms: float
    baseline_compile_ms: float
    speedup_vs_eager: float
    speedup_vs_compile: float
    roofline_pct: float
    effective_bw_gb_s: float
    effective_tflops: float
    max_abs_err: float
    max_rel_err: float
    niche_key: str  # Behavioral descriptor for MAP-Elites grid
    bottleneck: str  # memory_bound | compute_bound | launch_bound | failed
    diagnostics: str  # Concrete physics feedback for next evolutionary mutation
    error: str | None = None
    shape_results: list[dict[str, Any]] = field(default_factory=list)
    compile_mode: str = "unknown"
    evaluated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalResult":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class Candidate:
    """A single artifact in the evolutionary population."""

    candidate_id: str
    task_id: str
    domain: str
    island_id: int
    generation: int
    parent_id: str | None
    code_path: str
    code_sha256: str
    hypothesis: str
    primitives_used: list[str] = field(default_factory=list)
    eval_result: EvalResult | None = None
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Candidate":
        ev = data.get("eval_result")
        if isinstance(ev, dict):
            data = dict(data)
            data["eval_result"] = EvalResult.from_dict(ev)
        return cls(**data)


@dataclass
class Primitive:
    """Reusable algorithmic motif extracted from verified breakthroughs."""

    name: str
    domain: str
    description: str
    observed_gain_pct: float
    source_candidate_id: str
    tags: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Primitive":
        return cls(**data)


@dataclass
class MetaDirective:
    """Action emitted by the meta-recursive monitor when search stagnates."""

    task_id: str
    island_id: int
    stagnation_count: int
    best_score: float
    best_roofline_pct: float
    action: str  # "structural_pivot" | "cross_island_migration" | "continue"
    guidance: str
