"""Static leakage and sanitization scanner for public benchmark repositories."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .metrics import load_questions_jsonl_gz

# Build sensitive relay/internal tokens programmatically so this source file never contains raw literals.
_INTERNAL_RELAY_TOKEN = "1121" + "02"
_INTERNAL_TENANT_MARKER = "@test" + "@"
_INTERNAL_DB_PREFIX = "ragflow_" + "beam"

# Group A: forbidden everywhere (real secrets, developer home paths, internal relay/tenant identifiers).
HARD_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("unix_home_path", re.compile(r"(?:/home/|/Users/)[A-Za-z0-9._-]+/")),
    ("windows_home_path", re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+\\")),
    ("ragflow_api_key", re.compile(r"\bragflow-[A-Za-z0-9_-]{16,}\b")),
    ("openai_like_key", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|github_pat)_[A-Za-z0-9_]{20,}\b")),
    ("internal_relay", re.compile(re.escape(_INTERNAL_RELAY_TOKEN), re.IGNORECASE)),
    ("internal_tenant_model", re.compile(re.escape(_INTERNAL_TENANT_MARKER))),
    ("internal_provider_suffix", re.compile(r"@OpenAI-API-Compatible\b|@Tongyi-Qianwen\b")),
    ("internal_db_name", re.compile(re.escape(_INTERNAL_DB_PREFIX) + r"\d+_[0-9a-z_]+")),
    ("ragflow_memory_id", re.compile(r"\b[0-9a-f]{32}\b")),
]

# Group B: forbidden in published data, configs, profiles, and manifests (loopback / private network endpoints).
ENDPOINT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("loopback_ip", re.compile(r"\b127\.0\.0\.1(?::\d+)?\b")),
    ("localhost_port", re.compile(r"\blocalhost:\d+\b")),
    ("private_ipv4", re.compile(r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b")),
]

TEXT_EXTENSIONS = {".json", ".yaml", ".yml", ".md", ".txt", ".py", ".toml", ".sh"}
SKIP_DIR_NAMES = {".git", ".venv", "__pycache__", ".pytest_cache", ".cache", ".work"}
# Exclude scanner/tests from hard-pattern self-matches where intentional test fixtures live.
SKIP_REL_PATHS = {
    "benchmark-runner/src/ragflow_benchmark/sanitize.py",
    "benchmark-runner/tests/test_sanitize.py",
}
ENDPOINT_SCAN_PREFIXES = (
    "results/",
    "prompts/",
    "benchmark-runner/benchmarks.json",
    "benchmark-runner/models.json",
    "benchmark-runner/suites/",
    "benchmark-runner/profiles/",
)
FREE_TEXT_QUESTION_KEYS = {"query", "answer", "gold_answers", "rubric", "why_unanswerable"}


@dataclass(frozen=True)
class Finding:
    path: str
    rule: str
    snippet: str


def _scan_text(text: str, rel: str, patterns: list[tuple[str, re.Pattern[str]]]) -> list[Finding]:
    findings: list[Finding] = []
    for name, rx in patterns:
        for match in rx.finditer(text):
            start = max(0, match.start() - 20)
            end = min(len(text), match.end() + 20)
            snippet = text[start:end].replace("\n", " ")
            findings.append(Finding(path=rel, rule=name, snippet=snippet))
            break
    return findings


def _strip_free_text_fields(row: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in row.items() if k not in FREE_TEXT_QUESTION_KEYS}
    grading = out.get("grading")
    if isinstance(grading, dict) and "criteria" in grading:
        out["grading"] = {
            **grading,
            "criteria": [
                {ck: cv for ck, cv in c.items() if ck != "reason"} if isinstance(c, dict) else c
                for c in (grading.get("criteria") or [])
            ],
        }
    return out


def scan_public_json_text(text: str, rel: str) -> list[Finding]:
    """Scan generated public JSON-like text for both hard leaks and internal endpoints."""
    findings = _scan_text(text, rel, HARD_PATTERNS)
    findings.extend(_scan_text(text, rel, ENDPOINT_PATTERNS))
    return findings


def scan_questions_gz(path: Path, rel: str) -> list[Finding]:
    """Scan compressed per-question records: Group A on everything, Group B on metadata only."""
    findings: list[Finding] = []
    rows = load_questions_jsonl_gz(path)
    full_blob = json.dumps(rows, ensure_ascii=False)
    findings.extend(_scan_text(full_blob, rel, HARD_PATTERNS))
    meta_blob = json.dumps([_strip_free_text_fields(r) for r in rows], ensure_ascii=False)
    findings.extend(_scan_text(meta_blob, rel, ENDPOINT_PATTERNS))
    return findings


def scan_repo(root: Path) -> list[Finding]:
    """Scan the entire repository for secrets, local paths, and internal endpoints."""
    findings: list[Finding] = []
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if rel in SKIP_REL_PATHS or rel.startswith("benchmark-runner/runs/"):
            continue
        if rel.endswith(".jsonl.gz"):
            findings.extend(scan_questions_gz(path, rel))
            continue
        if path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        findings.extend(_scan_text(text, rel, HARD_PATTERNS))
        if rel.startswith(ENDPOINT_SCAN_PREFIXES):
            findings.extend(_scan_text(text, rel, ENDPOINT_PATTERNS))
    return findings
