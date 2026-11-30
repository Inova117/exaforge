"""Immutable append-only experiment ledger and persistent Primitive Knowledge Graph."""

from __future__ import annotations

import json
from pathlib import Path

from exaforge.core.types import Candidate, Primitive


class DiscoveryLedger:
    """Stores every evaluated candidate and extracted primitive on disk."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.data_dir / "ledger.jsonl"
        self.primitives_path = self.data_dir / "primitives.json"

    def append_candidate(self, candidate: Candidate) -> None:
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(candidate.to_dict(), ensure_ascii=False) + "\n")

    def load_candidates(self, task_id: str | None = None) -> list[Candidate]:
        if not self.ledger_path.exists():
            return []
        out: list[Candidate] = []
        with self.ledger_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                cand = Candidate.from_dict(json.loads(line))
                if task_id is None or cand.task_id == task_id:
                    out.append(cand)
        return out

    def load_primitives(self) -> list[Primitive]:
        if not self.primitives_path.exists():
            return []
        raw = json.loads(self.primitives_path.read_text(encoding="utf-8"))
        return [Primitive.from_dict(item) for item in raw]

    def register_primitive(self, primitive: Primitive) -> None:
        existing = self.load_primitives()
        by_name = {p.name: p for p in existing}
        by_name[primitive.name] = primitive
        payload = [p.to_dict() for p in by_name.values()]
        self.primitives_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
