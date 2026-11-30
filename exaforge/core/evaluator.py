"""Domain-agnostic evaluator protocol.

Any future scientific or engineering frontier (GPU kernels, EDA circuits,
molecular simulation, compression codecs) plugs into EXAFORGE by implementing
this single interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from exaforge.core.types import EvalResult


class DomainEvaluator(ABC):
    """Abstract hermetic verifier for a discovery domain."""

    domain_name: str = "generic"

    @abstractmethod
    def list_tasks(self) -> list[str]:
        """Return all benchmark/frontier task IDs available in this domain."""

    @abstractmethod
    def evaluate(self, task_id: str, candidate_path: Path, candidate_id: str) -> EvalResult:
        """Run isolated, anti-cheat verification and return an EvalResult."""
