"""Cryptographic & Git provenance utilities for EXAFORGE audit artifacts.

Guarantees that no audited benchmark JSON ever reports `git_commit="unknown"` without
an immutable cryptographic fingerprint of the executed source tree (`source_tree_sha256`).
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def file_sha256(path: Path) -> str:
    """Return full 64-char SHA-256 hex digest of a single file."""
    return hashlib.sha256(path.resolve().read_bytes()).hexdigest()


def compute_source_tree_sha256(repo_root: Path | None = None) -> str:
    """Compute a deterministic SHA-256 over all Python & shell sources in `exaforge/`, `scripts/`, and `data/generated/`."""
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()
    h = hashlib.sha256()
    files: list[Path] = []
    for sub in ("exaforge", "scripts", "data/generated"):
        base = root / sub
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts:
                continue
            if path.suffix in {".py", ".sh"}:
                files.append(path)

    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        rel = path.relative_to(root).as_posix().encode("utf-8")
        h.update(rel + b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _run_git(args: list[str], cwd: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            val = res.stdout.strip()
            return val if val else None
    except Exception:
        pass
    return None


def collect_provenance(repo_root: Path | None = None) -> dict[str, Any]:
    """Return full git + source-tree provenance metadata for benchmark JSON reports."""
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()
    tree_sha = compute_source_tree_sha256(root)

    short_sha = _run_git(["rev-parse", "--short", "HEAD"], root)
    full_sha = _run_git(["rev-parse", "HEAD"], root)
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], root)
    status_out = _run_git(["status", "--porcelain"], root)
    git_dirty: bool | None = None
    git_source = "git"

    if short_sha is not None:
        git_dirty = bool(status_out)
    else:
        env_sha = os.environ.get("EXAFORGE_GIT_COMMIT", "").strip()
        stamp_file = root / ".git_commit"
        file_sha = stamp_file.read_text(encoding="utf-8").strip() if stamp_file.exists() else ""
        if env_sha:
            short_sha = env_sha[:12]
            full_sha = env_sha
            git_source = "env:EXAFORGE_GIT_COMMIT"
        elif file_sha:
            short_sha = file_sha[:12]
            full_sha = file_sha
            git_source = "file:.git_commit"
        else:
            short_sha = f"nogit-tree:{tree_sha[:12]}"
            full_sha = None
            git_source = "source_tree_sha256"

    return {
        "git_commit": short_sha,
        "git_commit_full": full_sha,
        "git_branch": branch,
        "git_dirty": git_dirty,
        "git_source": git_source,
        "source_tree_sha256": tree_sha,
    }
