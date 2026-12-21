"""Offline verification for runs, suites, baselines, external refs, and sanitization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import yaml

from .metrics import (
    canonical_questions_sha256,
    load_questions_jsonl_gz,
    prompt_sha256,
    recompute_beam_metrics,
    sha256_file,
)
from .model_metadata import model_parts
from .paths import repo_root, results_dir, runner_dir, schemas_dir
from .sanitize import scan_repo

TOL = 1e-12


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _validate_schema(data: Any, schema_name: str, root: Path, label: str) -> list[str]:
    schema = _load_json(schemas_dir(root) / schema_name)
    validator = jsonschema.Draft202012Validator(schema)
    errors = []
    for err in sorted(validator.iter_errors(data), key=lambda e: list(e.path)):
        loc = ".".join(str(p) for p in err.path) or "(root)"
        errors.append(f"{label} schema error at {loc}: {err.message}")
    return errors


def discover_run_dirs(root: Path) -> list[Path]:
    res = results_dir(root)
    if not res.exists():
        return []
    return sorted(p.parent for p in res.rglob("manifest.json"))


def verify_run(run_dir: Path, root: Path | None = None) -> list[str]:
    """Verify a single run directory completely offline. Returns a list of error strings."""
    root = root or repo_root(run_dir)
    run_dir = run_dir.resolve()
    try:
        rel_run = run_dir.relative_to(root.resolve()).as_posix()
    except ValueError:
        rel_run = str(run_dir)
    errors: list[str] = []

    manifest_path = run_dir / "manifest.json"
    summary_path = run_dir / "summary.json"
    questions_path = run_dir / "questions.jsonl.gz"

    for req in (manifest_path, summary_path, questions_path):
        if not req.is_file():
            errors.append(f"{rel_run}: missing required file {req.name}")
    if errors:
        return errors

    manifest = _load_json(manifest_path)
    summary = _load_json(summary_path)

    errors.extend(_validate_schema(manifest, "manifest.schema.json", root, f"{rel_run}/manifest.json"))
    errors.extend(_validate_schema(summary, "summary.schema.json", root, f"{rel_run}/summary.json"))

    # Path & identity consistency (strictly enforced for published runs under results/)
    expected_rel = f"results/{manifest['track']}/{manifest['dataset']}/{manifest['split']}/{manifest['run_id']}"
    if rel_run.startswith("results/") and rel_run != expected_rel:
        errors.append(f"{rel_run}: directory path does not match manifest coordinates ({expected_rel})")
    for field in ("run_id", "track", "dataset", "split", "system", "mode"):
        if manifest.get(field) != summary.get(field):
            errors.append(f"{rel_run}: manifest.{field}={manifest.get(field)!r} != summary.{field}={summary.get(field)!r}")

    # Archive file SHA-256 integrity
    if manifest.get("questions_sha256"):
        actual_file_sha = sha256_file(questions_path)
        if actual_file_sha != manifest["questions_sha256"]:
            errors.append(
                f"{rel_run}: questions.jsonl.gz SHA-256 mismatch: file={actual_file_sha}, "
                f"manifest={manifest['questions_sha256']}"
            )

    # Suite and profile existence
    suite_path = runner_dir(root) / manifest["suite_ref"]
    profile_path = runner_dir(root) / manifest["profile_ref"]
    if not suite_path.is_file():
        errors.append(f"{rel_run}: suite_ref not found: {manifest['suite_ref']}")
        return errors
    if not profile_path.is_file():
        errors.append(f"{rel_run}: profile_ref not found: {manifest['profile_ref']}")

    suite = _load_yaml(suite_path)
    split_spec = (suite.get("splits") or {}).get(manifest["split"])
    if not split_spec:
        errors.append(f"{rel_run}: split {manifest['split']!r} not defined in {manifest['suite_ref']}")
        return errors

    # Older manifests might only have a snapshot. If both are recorded,
    # a dated DeepSeek snapshot and the claimed release must agree.
    for role in ("answer", "judge"):
        stage = (manifest.get("pipeline") or {}).get(role) or {}
        model = stage.get("model") or {}
        if not isinstance(model, dict):
            continue
        version = model.get("model_version")
        snapshot = model.get("model_snapshot")
        if version and isinstance(snapshot, str):
            _, observed = model_parts(snapshot)
            if observed and observed != version:
                errors.append(f"{rel_run}: {role} model_version {version} conflicts with snapshot {snapshot}")

    # Prompt hash integrity
    answer_cfg = (manifest.get("pipeline") or {}).get("answer") or {}
    if answer_cfg.get("prompt_path"):
        prompt_file = root / answer_cfg["prompt_path"]
        if not prompt_file.is_file():
            errors.append(f"{rel_run}: prompt_path not found: {answer_cfg['prompt_path']}")
        else:
            actual_prompt_sha = prompt_sha256(prompt_file.read_text(encoding="utf-8"))
            if actual_prompt_sha != answer_cfg.get("prompt_sha256"):
                errors.append(
                    f"{rel_run}: prompt SHA-256 mismatch: file={actual_prompt_sha}, manifest={answer_cfg.get('prompt_sha256')}"
                )

    # Per-question verification & score recomputation
    rows = load_questions_jsonl_gz(questions_path)
    qids = [str(r.get("query_id")) for r in rows]
    if len(qids) != len(set(qids)):
        errors.append(f"{rel_run}: duplicate query_id entries found in questions.jsonl.gz")

    expected_count = manifest["dataset_info"]["question_count"]
    if len(rows) != expected_count:
        errors.append(f"{rel_run}: questions.jsonl.gz has {len(rows)} rows, manifest expects {expected_count}")
    if summary["coverage"]["scored"] != len(rows):
        errors.append(f"{rel_run}: summary.coverage.scored={summary['coverage']['scored']} != {len(rows)}")

    actual_canon_sha = canonical_questions_sha256(rows)
    if actual_canon_sha != manifest["dataset_info"]["canonical_questions_sha256"]:
        errors.append(
            f"{rel_run}: canonical_questions_sha256 mismatch: recomputed={actual_canon_sha}, "
            f"manifest={manifest['dataset_info']['canonical_questions_sha256']}"
        )

    # Publishing gate checks for official full runs
    if manifest.get("publish_to_leaderboard"):
        if manifest.get("run_kind") != "official":
            errors.append(f"{rel_run}: publish_to_leaderboard=true requires run_kind='official'")
        if manifest.get("status") != "complete":
            errors.append(f"{rel_run}: publish_to_leaderboard=true requires status='complete'")
        errs_block = summary["errors"]
        if errs_block["generation"] != 0 or errs_block["judge"] != 0:
            errors.append(f"{rel_run}: publish_to_leaderboard=true requires zero terminal errors")
        if len(rows) != split_spec["expected_questions"]:
            errors.append(
                f"{rel_run}: official run requires {split_spec['expected_questions']} questions, got {len(rows)}"
            )
        if split_spec.get("canonical_questions_sha256") and actual_canon_sha != split_spec["canonical_questions_sha256"]:
            errors.append(
                f"{rel_run}: canonical_questions_sha256={actual_canon_sha} does not match suite spec "
                f"{split_spec['canonical_questions_sha256']}"
            )

    # Task-specific metric recomputation
    if suite.get("task_type") == "qa_rubric":
        rubric_step = float((suite.get("validation") or {}).get("rubric_step", 0.5))
        recomputed = recompute_beam_metrics(rows, rubric_step=rubric_step)
        if recomputed["non_grid_ids"]:
            errors.append(
                f"{rel_run}: {len(recomputed['non_grid_ids'])} questions violate rubric grid "
                f"(first: {recomputed['non_grid_ids'][:3]})"
            )
        if recomputed["criteria_mismatches"]:
            errors.append(
                f"{rel_run}: {len(recomputed['criteria_mismatches'])} questions disagree with criteria mean "
                f"(first: {recomputed['criteria_mismatches'][:3]})"
            )

        pm = summary["primary_metric"]
        if pm["key"] != suite["primary_metric"]["key"]:
            errors.append(f"{rel_run}: primary_metric.key={pm['key']!r} != {suite['primary_metric']['key']!r}")
        if abs(pm["value"] - recomputed["rubric_mean"]) > TOL:
            errors.append(
                f"{rel_run}: primary_metric.value={pm['value']} != recomputed {recomputed['rubric_mean']}"
            )

        for key in ("rubric_mean", "fully_correct_rate", "at_least_half_rate", "zero_rate"):
            val = summary["metrics"].get(key)
            if val is None or abs(val - recomputed[key]) > TOL:
                errors.append(f"{rel_run}: summary.metrics.{key}={val} != recomputed {recomputed[key]}")

        summary_cats = (summary.get("breakdowns") or {}).get("by_category") or {}
        if set(summary_cats.keys()) != set(recomputed["by_category"].keys()):
            errors.append(f"{rel_run}: summary by_category keys differ from questions.jsonl.gz")
        else:
            for cat, exp in recomputed["by_category"].items():
                got = summary_cats[cat]
                if got["count"] != exp["count"] or abs(got["mean"] - exp["mean"]) > TOL:
                    errors.append(
                        f"{rel_run}: category {cat} mismatch: summary={got}, recomputed={exp}"
                    )
                if manifest.get("publish_to_leaderboard") and split_spec.get("expected_per_category"):
                    if exp["count"] != split_spec["expected_per_category"]:
                        errors.append(
                            f"{rel_run}: category {cat} has {exp['count']} questions, expected "
                            f"{split_spec['expected_per_category']}"
                        )

    return errors


def verify_external(root: Path) -> list[str]:
    errors: list[str] = []
    ext_dir = results_dir(root) / "external"
    if not ext_dir.exists():
        return errors
    for path in sorted(ext_dir.rglob("*.json")):
        rel = path.relative_to(root).as_posix()
        data = _load_json(path)
        errors.extend(_validate_schema(data, "external.schema.json", root, rel))
    return errors


def verify_baselines(root: Path) -> list[str]:
    errors: list[str] = []
    bp = results_dir(root) / "baselines.json"
    if not bp.is_file():
        return ["results/baselines.json is missing"]
    data = _load_json(bp)
    for key, entry in (data.get("baselines") or {}).items():
        run_path = root / entry["run_path"]
        if not (run_path / "manifest.json").is_file():
            errors.append(f"results/baselines.json[{key}]: run_path does not exist: {entry['run_path']}")
            continue
        m = _load_json(run_path / "manifest.json")
        if m.get("run_id") != entry.get("run_id"):
            errors.append(f"results/baselines.json[{key}]: run_id mismatch with manifest")
        if m.get("status") != "complete" or not m.get("publish_to_leaderboard"):
            errors.append(f"results/baselines.json[{key}]: baseline must be complete and publish_to_leaderboard=true")
        rf = m["code_baselines"]["ragflow"]
        if entry.get("ragflow_commit") and rf["commit"] != entry["ragflow_commit"]:
            errors.append(f"results/baselines.json[{key}]: ragflow_commit mismatch with manifest")
    return errors


def verify_all(root: Path | None = None, *, include_sanitize: bool = True) -> list[str]:
    root = root or repo_root()
    errors: list[str] = []
    runs = discover_run_dirs(root)
    if not runs:
        errors.append("No runs found under results/")
    for r in runs:
        errors.extend(verify_run(r, root))
    errors.extend(verify_external(root))
    errors.extend(verify_baselines(root))
    if include_sanitize:
        for f in scan_repo(root):
            errors.append(f"sanitization leak [{f.rule}] in {f.path}: {f.snippet}")
    return errors
