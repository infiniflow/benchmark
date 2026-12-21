"""Deterministic hashing, statistical helpers, and rubric score recomputation."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prompt_sha256(text: str) -> str:
    """SHA-256 of the stripped UTF-8 prompt text, matching the FACTS runner convention."""
    return sha256_bytes(text.strip().encode("utf-8"))


def canonical_questions_sha256(rows: list[dict[str, Any]]) -> str:
    """SHA-256 of sorted [query_id, query, gold_answers, rubric] compact UTF-8 JSON."""
    payload = [
        [r["query_id"], r["query"], r["gold_answers"], r["rubric"]]
        for r in sorted(rows, key=lambda x: str(x["query_id"]))
    ]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(encoded)


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))


def load_questions_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_questions_jsonl_gz(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write deterministic gzip-9 JSONL (mtime=0 so re-runs produce identical bytes)."""
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    with path.open("wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=9, mtime=0) as gz:
            gz.write(raw)


def recompute_beam_metrics(rows: list[dict[str, Any]], rubric_step: float = 0.5) -> dict[str, Any]:
    """Recompute BEAM rubric metrics and integrity statistics from per-question rows."""
    if not rows:
        raise ValueError("Cannot recompute metrics from empty question list")

    scores: list[float] = []
    by_cat: dict[str, list[float]] = defaultdict(list)
    non_grid_ids: list[str] = []
    criteria_mismatches: list[str] = []

    for r in rows:
        qid = str(r["query_id"])
        score = float(r["score"])
        cat = str(r["category"])
        scores.append(score)
        by_cat[cat].append(score)

        rubric = r.get("rubric") or []
        criteria = (r.get("grading") or {}).get("criteria") or []
        n = len(criteria) if criteria else len(rubric)
        if n > 0 and rubric_step > 0:
            scale = round(1.0 / rubric_step) * n
            if abs(score * scale - round(score * scale)) > 1e-9:
                non_grid_ids.append(qid)
        if criteria:
            crit_mean = sum(float(c["score"]) for c in criteria) / len(criteria)
            if abs(crit_mean - score) > 1e-9:
                criteria_mismatches.append(qid)

    total = len(scores)
    fully_correct = sum(1 for s in scores if abs(s - 1.0) <= 1e-12)
    at_least_half = sum(1 for s in scores if s >= 0.5 - 1e-12)
    zero = sum(1 for s in scores if abs(s) <= 1e-12)
    mean = sum(scores) / total

    cat_summary: dict[str, dict[str, Any]] = {}
    for cat in sorted(by_cat):
        vals = by_cat[cat]
        cat_summary[cat] = {
            "count": len(vals),
            "mean": sum(vals) / len(vals),
            "fully_correct": sum(1 for s in vals if abs(s - 1.0) <= 1e-12),
            "at_least_half": sum(1 for s in vals if s >= 0.5 - 1e-12),
            "zero": sum(1 for s in vals if abs(s) <= 1e-12),
        }

    return {
        "total": total,
        "rubric_mean": mean,
        "fully_correct": fully_correct,
        "fully_correct_rate": fully_correct / total,
        "at_least_half": at_least_half,
        "at_least_half_rate": at_least_half / total,
        "zero": zero,
        "zero_rate": zero / total,
        "by_category": cat_summary,
        "non_grid_ids": non_grid_ids,
        "criteria_mismatches": criteria_mismatches,
    }
