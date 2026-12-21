"""Repository path helpers."""

from __future__ import annotations

from pathlib import Path


def repo_root(start: Path | None = None) -> Path:
    """Locate the infiniflow/benchmark repository root."""
    candidates = []
    if start is not None:
        p = Path(start).resolve()
        candidates.extend([p, *p.parents])
    here = Path(__file__).resolve()
    candidates.extend(here.parents)
    for c in candidates:
        if (c / "benchmark-runner" / "benchmarks.json").is_file():
            return c
    raise FileNotFoundError("Could not locate benchmark repository root containing benchmark-runner/benchmarks.json")


def runner_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "benchmark-runner"


def results_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "results"


def schemas_dir(root: Path | None = None) -> Path:
    return runner_dir(root) / "schemas"
