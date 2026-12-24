"""Import a local RAGFlow BEAM-100K Facts case directory into a clean, sanitized repo run."""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from ..config import LEGACY_PROFILE_REF, RETRIEVE_ENDPOINT, load_profile, normalize_profile_config
from ..metrics import (
    canonical_questions_sha256,
    percentile,
    prompt_sha256,
    recompute_beam_metrics,
    sha256_file,
    write_questions_jsonl_gz,
)
from ..model_metadata import canonicalize_model, completion_model, model_parts
from ..paths import repo_root, results_dir, runner_dir
from ..run_beam import build_retrieve_request_body
from ..sanitize import scan_public_json_text, scan_questions_gz

RUN_ID_PATTERN = re.compile(r"^[0-9]{8}(T[0-9]{6}Z)?-[a-z0-9-]+$")
CREATED_AT_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
HEX40_PATTERN = re.compile(r"^[0-9a-f]{40}$")
HEX32_PATTERN = re.compile(r"^[0-9a-f]{32}$")
VERSION_COMMIT_PATTERN = re.compile(r"-g([0-9a-f]{7,40})$")
INGEST_REQUIREMENT_FIELDS = {
    "RAGFLOW_MEMORY_INGEST_WRITE_TOPICS": "write_topics",
    "RAGFLOW_MEMORY_INGEST_WRITE_TRANSCRIPT": "write_transcript",
    "RAGFLOW_MEMORY_GRAPH_WRITE_LINKS": "write_links",
}
TOL = 1e-9


def _extract_usage_totals(usage: dict[str, Any] | None) -> dict[str, int]:
    u = usage or {}
    return {
        "prompt_tokens": int(u.get("prompt_tokens") or 0),
        "cached_tokens": int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        "completion_tokens": int(u.get("completion_tokens") or 0),
        "reasoning_tokens": int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
    }


def _load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required case file not found: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _close(left: Any, right: Any, label: str) -> None:
    if isinstance(left, bool) or isinstance(right, bool):
        if left != right:
            raise ValueError(f"{label}: expected {right!r}, got {left!r}")
        return
    if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        raise ValueError(f"{label}: expected numeric value {right!r}, got {left!r}")
    if abs(float(left) - float(right)) > TOL:
        raise ValueError(f"{label}: expected {right!r}, got {left!r}")


def _optional_equal(label: str, actual: Any, expected: Any) -> None:
    if expected is None:
        if actual not in (None, ""):
            raise ValueError(f"{label}: expected unset (from profile), got {actual!r}")
        return
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


def _validate_commit(label: str, commit: str | None, *, required: bool) -> str | None:
    if not commit:
        if required:
            raise ValueError(f"{label} is required")
        return None
    if not isinstance(commit, str) or not HEX40_PATTERN.fullmatch(commit):
        raise ValueError(f"{label} must be a 40-character lowercase hex commit SHA")
    if set(commit) == {"0"}:
        raise ValueError(f"{label} must not be a zero placeholder SHA")
    return commit


def _model_matches_expected(observed: str, expected_canonical: str | None) -> bool:
    expected_name, _ = model_parts(expected_canonical)
    observed_name, _ = model_parts(observed)
    if expected_name and observed_name == expected_name:
        return True
    return bool(expected_canonical) and canonicalize_model(observed) == canonicalize_model(expected_canonical)


def _read_checkpoints(sqlite_path: Path) -> dict[str, list[dict[str, Any]]]:
    if not sqlite_path.is_file():
        raise FileNotFoundError("Required case file not found: results/checkpoints.sqlite3")
    grouped: dict[str, list[dict[str, Any]]] = {"retrieval": [], "judgment": [], "model": []}
    try:
        connection = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise ValueError(f"Cannot open checkpoints.sqlite3 read-only: {exc}") from exc
    try:
        table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='checkpoints'"
        ).fetchone()
        if not table:
            raise ValueError("checkpoints.sqlite3 is missing the checkpoints table")
        for kind, payload_text in connection.execute("SELECT kind, payload FROM checkpoints"):
            if kind not in grouped:
                raise ValueError(f"checkpoints.sqlite3 contains unsupported stage kind {kind!r}")
            try:
                payload = json.loads(payload_text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"checkpoints.sqlite3 {kind} payload is not valid JSON: {exc}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"checkpoints.sqlite3 {kind} payload must be an object")
            grouped[kind].append(payload)
        failures_table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='failures'"
        ).fetchone()
        if failures_table:
            failure_count = connection.execute("SELECT COUNT(*) FROM failures").fetchone()[0]
            if failure_count:
                raise ValueError(f"checkpoints.sqlite3 records {failure_count} failure(s)")
    except sqlite3.Error as exc:
        raise ValueError(f"Error reading checkpoints.sqlite3: {exc}") from exc
    finally:
        connection.close()
    return grouped


def _load_suite_split(root: Path, suite_ref: str, split: str) -> dict[str, Any]:
    suite_path = runner_dir(root) / suite_ref
    if not suite_path.is_file():
        raise FileNotFoundError(f"Suite file not found: {suite_ref}")
    suite = yaml.safe_load(suite_path.read_text(encoding="utf-8")) or {}
    split_spec = (suite.get("splits") or {}).get(split)
    if not isinstance(split_spec, dict):
        raise ValueError(f"Split {split!r} is not defined in {suite_ref}")
    return split_spec


def _validate_profile(root: Path, profile_ref: str) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    profile, normalized_profile_ref = load_profile(profile_ref, root)
    if normalized_profile_ref == LEGACY_PROFILE_REF:
        raise ValueError(
            f"Legacy profile {normalized_profile_ref!r} is retained for historical archives only; "
            "use the pinned Git guide at commit be2e417ef4d05ee01621e594f3c5ad937928b742 "
            "or the current Retrieve profile."
        )
    if Path(normalized_profile_ref).is_absolute():
        raise ValueError("Profile reference must live inside benchmark-runner/ (no absolute paths)")
    pipeline = profile.get("pipeline") or {}
    retrieve = pipeline.get("retrieve") or {}
    if str(retrieve.get("endpoint") or "").strip() != RETRIEVE_ENDPOINT:
        raise ValueError(
            f"Import requires a profile using {RETRIEVE_ENDPOINT!r}; legacy/other endpoints are not accepted"
        )
    normalized = normalize_profile_config(profile)
    if normalized.get("system") != "ragflow" or normalized.get("mode") != "facts":
        raise ValueError("Import requires a ragflow memory/beam facts profile")
    suite_value = str(profile.get("suite") or "memory/beam#100k")
    if "#" not in suite_value:
        raise ValueError("Profile suite must specify a split, e.g. memory/beam#100k")
    split = suite_value.split("#", 1)[1].strip()
    if not split:
        raise ValueError("Profile suite does not specify a split")
    return profile, normalized, normalized_profile_ref, split


def _validate_source_identity(
    *,
    raw_manifest: dict[str, Any],
    raw_summary: dict[str, Any],
    ingest_manifest: dict[str, Any],
    normalized: dict[str, Any],
    split_spec: dict[str, Any],
    ragflow_commit: str,
    suite_ref: str,
    root: Path,
) -> None:
    ingest = normalized["ingest"]
    retrieve = normalized["retrieve"]
    answer = normalized["answer"]
    judge = normalized["judge"]

    extract_model = ingest["models"]["extract"]
    consolidate_model = ingest["models"]["consolidate"]
    if extract_model != consolidate_model:
        raise ValueError("Import requires one ingest LLM binding shared by extraction and consolidation")

    for source_label, source_data in (("ingest/manifest.json", ingest_manifest), ("results/manifest.json", raw_manifest)):
        llm_canonical = canonicalize_model(source_data.get("llm_id"))
        if llm_canonical != extract_model:
            raise ValueError(
                f"{source_label} llm_id canonicalizes to {llm_canonical!r}, expected {extract_model!r}"
            )
        embd_canonical = canonicalize_model(source_data.get("embd_id"))
        if embd_canonical != ingest["models"]["embedding"]:
            raise ValueError(
                f"{source_label} embd_id canonicalizes to {embd_canonical!r}, "
                f"expected {ingest['models']['embedding']!r}"
            )
        rerank_canonical = canonicalize_model(source_data.get("rerank_id"))
        if rerank_canonical != retrieve["rerank_model"]:
            raise ValueError(
                f"{source_label} rerank_id canonicalizes to {rerank_canonical!r}, "
                f"expected {retrieve['rerank_model']!r}"
            )
        decision_canonical = canonicalize_model(source_data.get("decision_id"))
        if decision_canonical != retrieve["decision_model"]:
            raise ValueError(
                f"{source_label} decision_id canonicalizes to {decision_canonical!r}, "
                f"expected {retrieve['decision_model']!r}"
            )

    if raw_manifest.get("mode") != normalized["mode"]:
        raise ValueError(f"results/manifest.json mode {raw_manifest.get('mode')!r} != {normalized['mode']!r}")
    if "facts" not in (raw_manifest.get("groups") or []):
        raise ValueError("results/manifest.json does not contain the facts group")

    if int(raw_manifest.get("batch_chars", -1)) != ingest["batch_chars"]:
        raise ValueError("results/manifest.json batch_chars does not match the profile")
    if int(ingest_manifest.get("batch_chars", -1)) != ingest["batch_chars"]:
        raise ValueError("ingest/manifest.json batch_chars does not match the profile")
    _close(ingest_manifest.get("temperature"), ingest["temperature"], "ingest/manifest.json temperature")
    for requirement, flag in INGEST_REQUIREMENT_FIELDS.items():
        expected_flag = ingest["server_requirements"].get(requirement)
        if expected_flag is not True:
            raise ValueError(f"Profile must require {requirement}=true")
        if ingest_manifest.get(flag) is not True:
            raise ValueError(f"ingest/manifest.json {flag} must be true to match the profile")

    ingest_commit = str(ingest_manifest.get("commit") or "")
    if not re.fullmatch(r"[0-9a-f]{7,40}", ingest_commit) or not ragflow_commit.startswith(ingest_commit):
        raise ValueError(
            f"ingest/manifest.json commit {ingest_commit!r} is not a prefix of --ragflow-commit"
        )

    dataset_sha = raw_manifest.get("dataset_sha256")
    if not isinstance(dataset_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", dataset_sha):
        raise ValueError("results/manifest.json dataset_sha256 is missing or malformed")
    if ingest_manifest.get("dataset_sha256") != dataset_sha:
        raise ValueError("ingest/manifest.json dataset_sha256 differs from results/manifest.json")
    if split_spec.get("source_dataset_sha256") and split_spec["source_dataset_sha256"] != dataset_sha:
        raise ValueError("results/manifest.json dataset_sha256 does not match the suite source hash")

    version = str(raw_manifest.get("ragflow_version") or "")
    version_match = VERSION_COMMIT_PATTERN.search(version)
    if version_match and not ragflow_commit.startswith(version_match.group(1)):
        raise ValueError(
            f"results/manifest.json ragflow_version {version!r} does not match --ragflow-commit"
        )
    if raw_summary.get("ragflow_version") != version:
        raise ValueError("results/summary.json ragflow_version differs from results/manifest.json")
    if raw_manifest.get("amb_commit") != judge["evaluator_commit"]:
        raise ValueError("results/manifest.json amb_commit does not match the profile evaluator commit")
    if raw_summary.get("amb_commit") != judge["evaluator_commit"]:
        raise ValueError("results/summary.json amb_commit does not match the profile evaluator commit")
    suite = yaml.safe_load((runner_dir(root) / suite_ref).read_text(encoding="utf-8")) or {}
    suite_evaluator = (suite.get("upstream") or {}).get("evaluator_commit")
    if suite_evaluator and suite_evaluator != judge["evaluator_commit"]:
        raise ValueError("Suite evaluator_commit does not match the profile judge evaluator commit")

    if int(raw_manifest.get("top_n", -1)) != retrieve["top_n"]:
        raise ValueError("results/manifest.json top_n does not match the profile")
    expected_max_tokens = 0 if retrieve["context_token_limit"] is None else retrieve["context_token_limit"]
    if int(raw_manifest.get("max_tokens", -1)) != expected_max_tokens:
        raise ValueError("results/manifest.json max_tokens does not match the profile")
    expected_raw_chars = 0 if retrieve["raw_agent_char_limit"] is None else retrieve["raw_agent_char_limit"]
    if int(raw_manifest.get("raw_agent_chars", -1)) != expected_raw_chars:
        raise ValueError("results/manifest.json raw_agent_chars does not match the profile")
    if raw_manifest.get("token_counter") != retrieve["token_counter"]:
        raise ValueError("results/manifest.json token_counter does not match the profile")
    if raw_summary.get("token_counter") != retrieve["token_counter"]:
        raise ValueError("results/summary.json token_counter does not match the profile")

    retrieval_meta = raw_manifest.get("retrieval") or {}
    endpoint_label = str(retrieval_meta.get("endpoint") or "")
    if "retrieve" not in endpoint_label.lower() or "/facts" in endpoint_label.lower():
        raise ValueError("results/manifest.json retrieval endpoint is not a Retrieve endpoint")
    retrieval_params = retrieval_meta.get("params") or {}
    _optional_equal(
        "results/manifest.json retrieval similarity_threshold",
        retrieval_params.get("similarity_threshold"),
        retrieve["similarity_threshold"],
    )
    _optional_equal(
        "results/manifest.json retrieval keywords_similarity_weight",
        retrieval_params.get("keywords_similarity_weight"),
        retrieve["keyword_weight"],
    )
    expected_overrides = retrieve.get("overrides")
    actual_overrides = retrieval_params.get("overrides")
    if expected_overrides is None:
        if actual_overrides not in (None, {}):
            raise ValueError("results/manifest.json retrieval overrides do not match the profile")
    elif actual_overrides != expected_overrides:
        raise ValueError("results/manifest.json retrieval overrides do not match the profile")

    if raw_manifest.get("answer_stream") is not None:
        if raw_manifest.get("answer_stream") != answer["params"]["stream"]:
            raise ValueError("results/manifest.json answer_stream does not match the profile")
    _optional_equal(
        "results/manifest.json answer_reasoning_effort",
        raw_manifest.get("answer_reasoning_effort"),
        answer["params"]["reasoning_effort"],
    )
    _optional_equal(
        "results/manifest.json judge_reasoning_effort",
        raw_manifest.get("judge_reasoning_effort"),
        judge["params"]["reasoning_effort"],
    )
    raw_answer_model = raw_manifest.get("answer_model")
    if not raw_answer_model or not _model_matches_expected(raw_answer_model, answer["model"]["canonical_model"]):
        raise ValueError("results/manifest.json answer_model does not match the profile")
    raw_judge_model = raw_manifest.get("judge_model")
    if not raw_judge_model or not _model_matches_expected(raw_judge_model, judge["model"]["canonical_model"]):
        raise ValueError("results/manifest.json judge_model does not match the profile")

    expected_thinking = answer["params"]["thinking"]
    raw_thinking = raw_manifest.get("answer_thinking")
    if raw_thinking is not None and raw_thinking != expected_thinking:
        provider = str(raw_manifest.get("answer_provider") or "").lower()
        if not (expected_thinking == "adaptive" and raw_thinking == "enabled" and provider == "minimax"):
            raise ValueError(
                "results/manifest.json answer_thinking conflicts with the profile and has no verified execution-path override"
            )

    if judge["params"]["thinking"] is not None:
        raise ValueError(
            "Judge thinking parameter cannot be verified from case checkpoints; refusing to guess"
        )

    if raw_summary.get("mode") != normalized["mode"]:
        raise ValueError("results/summary.json mode does not match the profile")
    if int(raw_summary.get("generation_errors", -1)) != 0 or int(raw_summary.get("judge_errors", -1)) != 0:
        raise ValueError("results/summary.json reports terminal generation or judge errors")
    if raw_summary.get("retrieval", {}).get("params") != retrieval_params and retrieval_params:
        raise ValueError("results/summary.json retrieval params differ from results/manifest.json")

    # Validate prompt identity before reading the large model outputs.
    used_prompt_path = raw_manifest.get("custom_prompt_sha256")
    if used_prompt_path and used_prompt_path != answer["prompt_sha256"]:
        raise ValueError("results/manifest.json custom_prompt_sha256 does not match the profile")


def _validate_prompt(
    *,
    root: Path,
    res_dir: Path,
    normalized: dict[str, Any],
    prompt_repo_path: str | None,
) -> tuple[str, str]:
    answer = normalized["answer"]
    expected_prompt_path = answer.get("prompt_path")
    if not expected_prompt_path:
        raise ValueError("Profile answer prompt_path is required")
    if prompt_repo_path is not None and prompt_repo_path != expected_prompt_path:
        raise ValueError(
            f"--prompt-path {prompt_repo_path!r} must match profile prompt_path {expected_prompt_path!r}"
        )
    repo_prompt_file = root / expected_prompt_path
    if not repo_prompt_file.is_file():
        raise FileNotFoundError(f"Repository prompt file not found: {expected_prompt_path}")
    repo_text = repo_prompt_file.read_text(encoding="utf-8")
    repo_sha = prompt_sha256(repo_text)
    expected_sha = answer.get("prompt_sha256")
    if not expected_sha:
        raise ValueError("Profile answer prompt_sha256 is required")
    if repo_sha != expected_sha:
        raise ValueError(f"Repository prompt SHA-256 {repo_sha} differs from profile {expected_sha}")
    used_prompt_file = res_dir / "answer-prompt-used.txt"
    if not used_prompt_file.is_file():
        raise FileNotFoundError("Required case file not found: results/answer-prompt-used.txt")
    used_text = used_prompt_file.read_text(encoding="utf-8")
    used_sha = prompt_sha256(used_text)
    if used_sha != repo_sha:
        raise ValueError(f"Case prompt SHA-256 {used_sha} differs from repository prompt {repo_sha}")
    return expected_prompt_path, expected_sha


def _validate_memories_and_ledger(
    *,
    raw_memories: dict[str, Any],
    ingest_ledger: dict[str, Any],
    conversation_ids: list[str],
    normalized: dict[str, Any],
) -> None:
    ingest = normalized["ingest"]
    retrieve = normalized["retrieve"]
    facts_memories = raw_memories.get("facts")
    if not isinstance(facts_memories, dict):
        raise ValueError("results/memories.json is missing the facts group")
    if set(facts_memories.keys()) != set(conversation_ids) or len(conversation_ids) != len(facts_memories):
        raise ValueError("results/memories.json conversations do not match results/manifest.json")

    seen_ids: set[str] = set()
    for cid in conversation_ids:
        entry = facts_memories[cid]
        if not isinstance(entry, dict):
            raise ValueError(f"results/memories.json conversation {cid} entry is malformed")
        memory_id = str(entry.get("id") or "")
        if not HEX32_PATTERN.fullmatch(memory_id):
            raise ValueError(f"results/memories.json conversation {cid} has an invalid memory id")
        if memory_id in seen_ids:
            raise ValueError("results/memories.json contains duplicate memory ids")
        seen_ids.add(memory_id)
        actual_types = entry.get("memory_type")
        if not isinstance(actual_types, list) or any(not isinstance(item, str) for item in actual_types):
            raise ValueError(f"results/memories.json conversation {cid} has invalid memory_type")
        expected_types = set(ingest["memory_types"])
        actual_type_set = set(actual_types)
        if "raw" not in expected_types:
            actual_type_set.discard("raw")
        if actual_type_set != expected_types:
            raise ValueError(
                f"results/memories.json conversation {cid} memory_type {actual_types!r} "
                f"does not match profile {ingest['memory_types']!r}"
            )
        if str(entry.get("system_prompt") or "").strip() != ingest["system_prompt"]:
            raise ValueError(f"results/memories.json conversation {cid} system_prompt does not match the profile")
        if canonicalize_model(entry.get("rerank_id")) != retrieve["rerank_model"]:
            raise ValueError(f"results/memories.json conversation {cid} rerank_id does not match the profile")
        if canonicalize_model(entry.get("decision_id")) != retrieve["decision_model"]:
            raise ValueError(f"results/memories.json conversation {cid} decision_id does not match the profile")

    if not isinstance(ingest_ledger, dict) or set(ingest_ledger.keys()) != set(conversation_ids):
        raise ValueError("results/ingest.json does not cover the manifest conversations")
    for cid in conversation_ids:
        record = ingest_ledger[cid]
        if not isinstance(record, dict) or record.get("complete") is not True:
            raise ValueError(f"results/ingest.json conversation {cid} is not complete")
        batches = record.get("batches")
        if not isinstance(batches, int) or isinstance(batches, bool) or batches < 1:
            raise ValueError(f"results/ingest.json conversation {cid} has an invalid batch count")


def _validate_audit(
    *,
    audit: dict[str, Any],
    question_count: int,
    retrieval_qids: set[str],
    answer_calls: int,
    judge_calls: int,
) -> None:
    if not isinstance(audit, dict):
        raise ValueError("results/audit.json must be a JSON object")
    if audit.get("failures"):
        raise ValueError("results/audit.json records failure(s)")
    for key in ("retrievals", "model_calls", "judgments"):
        if not isinstance(audit.get(key), list):
            raise ValueError(f"results/audit.json is missing {key}")
    retrievals = audit["retrievals"]
    judgments = audit["judgments"]
    model_calls = audit["model_calls"]
    if len(retrievals) != question_count or len(judgments) != question_count:
        raise ValueError("results/audit.json retrieval/judgment counts do not match the question count")
    if len(model_calls) != answer_calls + judge_calls:
        raise ValueError("results/audit.json model call count does not match checkpoints.sqlite3")
    audit_retrieval_ids = {str(item.get("query_id")) for item in retrievals if isinstance(item, dict)}
    audit_judgment_ids = {str(item.get("query_id")) for item in judgments if isinstance(item, dict)}
    if audit_retrieval_ids != retrieval_qids or audit_judgment_ids != retrieval_qids:
        raise ValueError("results/audit.json query ids do not match checkpoints.sqlite3")


def _validate_and_build_questions(
    *,
    native: dict[str, Any],
    retrieval_map: dict[str, dict[str, Any]],
    judgment_map: dict[str, dict[str, Any]],
    query_dates: dict[str, str],
    normalized: dict[str, Any],
    raw_manifest: dict[str, Any],
    raw_summary: dict[str, Any],
) -> tuple[list[dict[str, Any]], Counter[str], Counter[str], int, int]:
    answer_cfg = normalized["answer"]
    retrieve = normalized["retrieve"]
    questions: list[dict[str, Any]] = []
    answer_snapshots: Counter[str] = Counter()
    judge_snapshots: Counter[str] = Counter()

    raw_results = native.get("results")
    if not isinstance(raw_results, list) or not raw_results:
        raise ValueError("Native results file has no results list")
    if int(native.get("total_queries", -1)) != len(raw_results):
        raise ValueError("Native results total_queries does not match results length")

    expected_thinking = answer_cfg["params"]["thinking"]
    for item in sorted(raw_results, key=lambda x: str(x.get("query_id"))):
        if not isinstance(item, dict):
            raise ValueError("Native result entry is not an object")
        qid = str(item.get("query_id") or "")
        if not qid:
            raise ValueError("Native result entry is missing query_id")
        retrieval = retrieval_map.get(qid)
        judgment = judgment_map.get(qid)
        if retrieval is None or judgment is None:
            raise ValueError(f"Missing checkpoint retrieval or judgment for question {qid}")
        meta = item.get("meta") or {}
        category = str(meta.get("question_category") or "")
        conversation_id = str(meta.get("conversation_id") or "")
        rubric = [str(x) for x in (meta.get("rubric") or [])]
        if not category or not conversation_id or not rubric:
            raise ValueError(f"Question {qid} is missing category, conversation, or rubric metadata")

        query_date = query_dates.get(conversation_id)
        if not query_date:
            raise ValueError(f"Question {qid} conversation {conversation_id} has no query_date in source manifest")
        expected_request = build_retrieve_request_body(
            query=str(item.get("query") or ""),
            query_date=query_date,
            top_n=retrieve["top_n"],
            raw_agent_chars=0 if retrieve["raw_agent_char_limit"] is None else retrieve["raw_agent_char_limit"],
            similarity_threshold=retrieve["similarity_threshold"],
            keywords_similarity_weight=retrieve["keyword_weight"],
            types=retrieve.get("types"),
            overrides=retrieve.get("overrides"),
        )
        actual_request = retrieval.get("retrieval_request")
        if actual_request != expected_request:
            raise ValueError(f"Question {qid} retrieval_request does not match the resolved profile request")
        endpoint = str(retrieval.get("endpoint") or "")
        if not re.search(r"/memories/[0-9a-f]{32}/retrieve$", endpoint):
            raise ValueError(f"Question {qid} retrieval endpoint is not a Retrieve route")
        if str(retrieval.get("query_date") or "") != query_date:
            raise ValueError(f"Question {qid} query_date does not match the conversation anchor")

        settings = retrieval.get("answer_request_settings")
        if not isinstance(settings, dict):
            raise ValueError(f"Question {qid} is missing answer_request_settings")
        _close(settings.get("temperature"), answer_cfg["params"]["temperature"], f"question {qid} answer temperature")
        if settings.get("stream") is not answer_cfg["params"]["stream"]:
            raise ValueError(f"Question {qid} answer stream flag does not match the profile")
        _optional_equal(
            f"question {qid} answer reasoning_effort",
            settings.get("reasoning_effort"),
            answer_cfg["params"]["reasoning_effort"],
        )
        report_model = settings.get("model")
        if not report_model or not _model_matches_expected(
            str(report_model), answer_cfg["model"]["canonical_model"]
        ):
            raise ValueError(f"Question {qid} answer request model does not match the profile")
        reported_models = settings.get("reported_models")
        if not isinstance(reported_models, list) or not reported_models:
            raise ValueError(f"Question {qid} answer request is missing reported_models evidence")
        for reported in reported_models:
            if not isinstance(reported, str) or not _model_matches_expected(
                reported, answer_cfg["model"]["canonical_model"]
            ):
                raise ValueError(f"Question {qid} reported answer model does not match the profile")
            answer_snapshots[reported] += 1
        raw_thinking_block = settings.get("thinking")
        actual_thinking = (
            raw_thinking_block.get("type") if isinstance(raw_thinking_block, dict) else raw_thinking_block
        )
        if actual_thinking != expected_thinking:
            provider = str(raw_manifest.get("answer_provider") or "").lower()
            verified_override = (
                expected_thinking == "adaptive"
                and actual_thinking == "enabled"
                and provider == "minimax"
            )
            if not verified_override:
                raise ValueError(
                    f"Question {qid} answer thinking {actual_thinking!r} conflicts with the profile "
                    "and has no verified execution-path override"
                )
        if answer_cfg["params"]["output_max_tokens"] is None and settings.get("max_tokens") is not None:
            raise ValueError(f"Question {qid} sends max_tokens although the profile output limit is unset")

        item_answer = item.get("answer")
        if not isinstance(item_answer, str) or not item_answer.strip():
            raise ValueError(f"Question {qid} has an empty answer")
        if retrieval.get("answer") != item_answer:
            raise ValueError(f"Question {qid} checkpoint answer differs from native result")
        if retrieval.get("context") != item.get("context"):
            raise ValueError(f"Question {qid} checkpoint context differs from native result")
        if str(retrieval.get("question") or "") != str(item.get("query") or ""):
            raise ValueError(f"Question {qid} checkpoint question differs from native result")

        criteria_raw = judgment.get("criteria")
        if not isinstance(criteria_raw, list) or not criteria_raw:
            raise ValueError(f"Question {qid} has no rubric criteria grading")
        if len(criteria_raw) != len(rubric):
            raise ValueError(f"Question {qid} criteria count does not match rubric criteria count")
        criteria: list[dict[str, Any]] = []
        for criterion in criteria_raw:
            if not isinstance(criterion, dict):
                raise ValueError(f"Question {qid} has malformed rubric criteria")
            score_value = criterion.get("score")
            if isinstance(score_value, bool) or not isinstance(score_value, (int, float)):
                raise ValueError(f"Question {qid} has non-numeric rubric score")
            if float(score_value) not in (0.0, 0.5, 1.0):
                raise ValueError(f"Question {qid} criterion score {score_value!r} is not on the rubric grid")
            criteria.append({"score": float(score_value), "reason": str(criterion.get("reason") or "")})
        item_score = float(item.get("score"))
        judgment_score = float(judgment.get("score"))
        if abs(judgment_score - item_score) > TOL:
            raise ValueError(f"Question {qid} judgment score differs from native score")
        criteria_mean = sum(c["score"] for c in criteria) / len(criteria)
        if abs(criteria_mean - item_score) > TOL:
            raise ValueError(f"Question {qid} criteria mean differs from native score")

        latency_ms = float(item.get("retrieve_time_ms"))
        context_tokens = int(item.get("context_tokens"))
        if latency_ms < 0 or context_tokens < 0:
            raise ValueError(f"Question {qid} has negative latency or context token count")

        row: dict[str, Any] = {
            "query_id": qid,
            "conversation_id": conversation_id,
            "category": category,
            "query": str(item["query"]),
            "gold_answers": [str(x) for x in (item.get("gold_answers") or [])],
            "rubric": rubric,
            "answer": item_answer,
            "score": item_score,
            "grading": {"criteria": criteria},
            "context_tokens": context_tokens,
            "retrieve_time_ms": latency_ms,
            "tokens": {"answer": _extract_usage_totals(retrieval.get("usage"))},
        }
        if meta.get("why_unanswerable"):
            row["why_unanswerable"] = str(meta["why_unanswerable"])
        questions.append(row)

    if abs(float(native.get("accuracy", -1)) - (sum(r["score"] for r in questions) / len(questions))) > TOL:
        raise ValueError("Native accuracy does not match recomputed per-question scores")
    return questions, answer_snapshots, judge_snapshots, len(questions), len(questions)


def _validate_model_calls(
    *,
    model_calls: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    normalized: dict[str, Any],
) -> tuple[Counter[str], Counter[str], Counter[str], int, int]:
    """Validate model-call evidence and return answer usage, judge usage, judge snapshots, call counts."""
    answer_cfg = normalized["answer"]
    judge_cfg = normalized["judge"]
    expected_answer_transport = "stream" if answer_cfg["params"]["stream"] else "completion"
    expected_judge_transport = "stream" if judge_cfg["params"]["stream"] else "completion"
    expected_judge_calls = sum(len(row.get("rubric") or []) for row in questions)

    answer_calls = [c for c in model_calls if c.get("purpose") == "answer"]
    judge_calls = [c for c in model_calls if c.get("purpose") == "judge"]
    if len(answer_calls) + len(judge_calls) != len(model_calls):
        raise ValueError("checkpoints.sqlite3 contains model calls with unknown purpose")
    if len(answer_calls) != len(questions):
        raise ValueError(
            f"checkpoints.sqlite3 has {len(answer_calls)} answer model calls for {len(questions)} questions"
        )
    if len(judge_calls) != expected_judge_calls:
        raise ValueError(
            f"checkpoints.sqlite3 has {len(judge_calls)} judge model calls, expected {expected_judge_calls}"
        )

    answer_usage: Counter[str] = Counter()
    for call in answer_calls:
        if call.get("transport") != expected_answer_transport:
            raise ValueError("Answer checkpoint transport does not match the profile stream setting")
        model_name = call.get("model")
        if not model_name or not _model_matches_expected(
            str(model_name), answer_cfg["model"]["canonical_model"]
        ):
            raise ValueError("Answer checkpoint model does not match the profile")
        for key, value in _extract_usage_totals(call.get("usage")).items():
            answer_usage[key] += value

    retrieval_answer_usage: Counter[str] = Counter()
    for row in questions:
        for key, value in row["tokens"]["answer"].items():
            retrieval_answer_usage[key] += value
    if dict(answer_usage) != dict(retrieval_answer_usage):
        raise ValueError("Answer checkpoint usage differs from retrieval-embedded answer usage")

    judge_usage: Counter[str] = Counter()
    judge_snapshots: Counter[str] = Counter()
    for call in judge_calls:
        if call.get("transport") != expected_judge_transport:
            raise ValueError("Judge checkpoint transport does not match the profile stream setting")
        usage = call.get("usage") or {}
        reported = usage.get("reported_model")
        if not isinstance(reported, str) or not reported.strip():
            raise ValueError("Judge checkpoint is missing usage.reported_model evidence")
        if not _model_matches_expected(reported, judge_cfg["model"]["canonical_model"]):
            raise ValueError("Judge reported model does not match the profile")
        judge_snapshots[reported] += 1
        for key, value in _extract_usage_totals(usage).items():
            judge_usage[key] += value

    return answer_usage, judge_usage, judge_snapshots, len(answer_calls), len(judge_calls)


def _validate_summary_and_metrics(
    *,
    raw_summary: dict[str, Any],
    questions: list[dict[str, Any]],
    recomputed: dict[str, Any],
    split_spec: dict[str, Any],
    conversation_ids: list[str],
    canonical_sha: str,
) -> None:
    facts_group = (raw_summary.get("groups") or {}).get("facts") or {}
    if int(facts_group.get("total", -1)) != len(questions):
        raise ValueError("results/summary.json facts total does not match questions")
    _close(facts_group.get("mean"), recomputed["rubric_mean"], "results/summary.json facts mean")
    per_ability = facts_group.get("per_ability") or {}
    if set(per_ability.keys()) != set(recomputed["by_category"].keys()):
        raise ValueError("results/summary.json per_ability categories do not match questions")
    for category, expected in recomputed["by_category"].items():
        actual = per_ability[category]
        if int(actual.get("total", -1)) != expected["count"]:
            raise ValueError(f"results/summary.json category {category} count mismatch")
        _close(actual.get("mean"), expected["mean"], f"results/summary.json category {category} mean")
        for key in ("fully_correct", "at_least_half", "zero"):
            if key in actual and int(actual[key]) != expected[key]:
                raise ValueError(f"results/summary.json category {category} {key} mismatch")

    consolidation = raw_summary.get("consolidation")
    if not isinstance(consolidation, dict) or set(consolidation.keys()) != set(conversation_ids):
        raise ValueError("results/summary.json consolidation does not cover all conversations")
    for cid in conversation_ids:
        entry = consolidation[cid]
        if not isinstance(entry, dict):
            raise ValueError(f"results/summary.json consolidation for conversation {cid} is malformed")
        if entry.get("failed_rows") != 0:
            raise ValueError(f"results/summary.json consolidation for conversation {cid} has failed rows")
        if str(entry.get("status") or "").lower() != "idle":
            raise ValueError(f"results/summary.json consolidation for conversation {cid} is not complete")

    if split_spec.get("expected_questions") is not None:
        if len(questions) != int(split_spec["expected_questions"]):
            raise ValueError("Question count does not match the suite split specification")
    expected_per_category = split_spec.get("expected_per_category")
    if expected_per_category is not None:
        for category, stats in recomputed["by_category"].items():
            if stats["count"] != int(expected_per_category):
                raise ValueError(
                    f"Category {category} has {stats['count']} questions, expected {expected_per_category}"
                )
        if len(recomputed["by_category"]) != len(split_spec.get("categories") or []):
            raise ValueError("Category count does not match the suite split specification")
    expected_conversations = split_spec.get("expected_conversations")
    if expected_conversations is not None and len(conversation_ids) != int(expected_conversations):
        raise ValueError("Conversation count does not match the suite split specification")
    if split_spec.get("conversation_ids") is not None:
        if [str(x) for x in split_spec["conversation_ids"]] != conversation_ids:
            raise ValueError("Conversation ids do not match the suite split specification")
    if split_spec.get("categories") is not None:
        if set(recomputed["by_category"].keys()) != {str(x) for x in split_spec["categories"]}:
            raise ValueError("Categories do not match the suite split specification")
    if split_spec.get("canonical_questions_sha256") is not None:
        if canonical_sha != split_spec["canonical_questions_sha256"]:
            raise ValueError("Canonical question hash does not match the suite split specification")


def _build_summary(
    *,
    run_id: str,
    split: str,
    questions: list[dict[str, Any]],
    recomputed: dict[str, Any],
    raw_summary: dict[str, Any],
    normalized: dict[str, Any],
    answer_usage: Counter[str],
    judge_usage: Counter[str],
    answer_calls: int,
    judge_calls: int,
) -> dict[str, Any]:
    latencies = [float(row["retrieve_time_ms"]) for row in questions]
    context_tokens = [float(row["context_tokens"]) for row in questions]
    return {
        "schema_version": 1,
        "run_id": run_id,
        "track": "memory",
        "dataset": "beam",
        "split": split,
        "system": "ragflow",
        "mode": normalized["mode"],
        "coverage": {"planned": len(questions), "scored": len(questions)},
        "primary_metric": {
            "key": "rubric_mean",
            "label": "Rubric Mean",
            "value": recomputed["rubric_mean"],
            "unit": "ratio",
        },
        "metrics": {
            "rubric_mean": recomputed["rubric_mean"],
            "fully_correct_rate": recomputed["fully_correct_rate"],
            "at_least_half_rate": recomputed["at_least_half_rate"],
            "zero_rate": recomputed["zero_rate"],
        },
        "distributions": {
            "fully_correct": recomputed["fully_correct"],
            "at_least_half": recomputed["at_least_half"],
            "zero": recomputed["zero"],
            "total": recomputed["total"],
        },
        "breakdowns": {"by_category": recomputed["by_category"]},
        "latency": {
            "avg_retrieve_time_ms": round(sum(latencies) / len(latencies), 1),
            "p50_retrieve_time_ms": round(percentile(latencies, 50) or 0.0, 1),
            "p95_retrieve_time_ms": round(percentile(latencies, 95) or 0.0, 1),
        },
        "context": {
            "token_counter": normalized["retrieve"]["token_counter"],
            "avg_context_tokens": round(sum(context_tokens) / len(context_tokens), 1),
            "p50_context_tokens": round(percentile(context_tokens, 50) or 0.0, 1),
            "p95_context_tokens": round(percentile(context_tokens, 95) or 0.0, 1),
        },
        "tokens": {
            "completion_includes_reasoning": True,
            "answer": {
                "calls": answer_calls,
                "prompt_tokens": answer_usage["prompt_tokens"],
                "cached_tokens": answer_usage["cached_tokens"],
                "completion_tokens": answer_usage["completion_tokens"],
                "reasoning_tokens": answer_usage["reasoning_tokens"],
            },
            "judge": {
                "calls": judge_calls,
                "prompt_tokens": judge_usage["prompt_tokens"],
                "cached_tokens": judge_usage["cached_tokens"],
                "completion_tokens": judge_usage["completion_tokens"],
                "reasoning_tokens": judge_usage["reasoning_tokens"],
            },
        },
        "errors": {
            "generation": int(raw_summary.get("generation_errors", 0)),
            "judge": int(raw_summary.get("judge_errors", 0)),
        },
    }


def _scan_temp_outputs(temp_dir: Path, run_id: str) -> None:
    for name in ("manifest.json", "summary.json"):
        path = temp_dir / name
        findings = scan_public_json_text(path.read_text(encoding="utf-8"), f"{run_id}/{name}")
        if findings:
            rules = ", ".join(sorted({finding.rule for finding in findings}))
            raise ValueError(f"Generated {name} failed sanitization scan: {rules}")
    questions_path = temp_dir / "questions.jsonl.gz"
    findings = scan_questions_gz(questions_path, f"{run_id}/questions.jsonl.gz")
    if findings:
        rules = ", ".join(sorted({finding.rule for finding in findings}))
        raise ValueError(f"Generated questions.jsonl.gz failed sanitization scan: {rules}")


def import_ragflow_beam_case(
    case_dir: Path,
    *,
    profile_ref: str,
    run_id: str,
    created_at: str,
    ragflow_commit: str,
    merged_pr: int | None = None,
    main_merge_commit: str | None = None,
    prompt_repo_path: str | None = None,
    run_kind: str = "official",
    publish_to_leaderboard: bool = True,
    root: Path | None = None,
) -> Path:
    """Read a local BEAM case directory and write a clean, sanitized run under results/."""
    root = root or repo_root()
    case_dir = case_dir.resolve()
    if not case_dir.is_dir():
        raise FileNotFoundError(f"Case directory not found: {case_dir}")
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(
            "run_id must match ^[0-9]{8}(T[0-9]{6}Z)?-[a-z0-9-]+$ (for example 20261223-ragflow-facts-m3)"
        )
    if not CREATED_AT_PATTERN.fullmatch(created_at):
        raise ValueError("created_at must be a UTC ISO timestamp like 2026-12-23T12:08:08Z")
    ragflow_commit = _validate_commit("ragflow_commit", ragflow_commit, required=True) or ""
    if (merged_pr is None) != (main_merge_commit is None):
        raise ValueError("merged_pr and main_merge_commit must be provided together")
    if merged_pr is not None:
        if not isinstance(merged_pr, int) or isinstance(merged_pr, bool) or merged_pr <= 0:
            raise ValueError("merged_pr must be a positive integer when provided")
        main_merge_commit = _validate_commit("main_merge_commit", main_merge_commit, required=True) or ""

    profile, normalized, normalized_profile_ref, split = _validate_profile(root, profile_ref)
    res_dir = case_dir / "results"
    raw_manifest = _load_json(res_dir / "manifest.json")
    raw_summary = _load_json(res_dir / "summary.json")
    native_rel = str(((raw_summary.get("groups") or {}).get("facts") or {}).get("path") or "")
    if not native_rel:
        raise ValueError("results/summary.json is missing groups.facts.path")
    native_path = (res_dir / native_rel).resolve()
    try:
        native_path.relative_to(res_dir.resolve())
    except ValueError as exc:
        raise ValueError("results/summary.json groups.facts.path escapes the results directory") from exc
    native = _load_json(native_path)

    native_split = str(native.get("split") or "")
    if not native_split:
        raise ValueError("Native results file is missing split")
    if native_split != split:
        raise ValueError(f"Native results split {native_split!r} does not match profile split {split!r}")

    out_dir = results_dir(root) / "memory" / "beam" / split / run_id
    if out_dir.exists():
        raise FileExistsError(f"Target run directory already exists: {out_dir}")
    if run_kind not in {"official", "ablation", "diagnostic", "rejudge"}:
        raise ValueError(f"Unsupported run_kind: {run_kind}")
    if publish_to_leaderboard and run_kind != "official":
        raise ValueError("publish_to_leaderboard requires run_kind='official'")

    normalized = copy.deepcopy(normalized)
    split_spec = _load_suite_split(root, normalized["suite_ref"], split)
    ingest_manifest = _load_json(case_dir / "ingest" / "manifest.json")
    raw_memories = _load_json(res_dir / "memories.json")
    ingest_ledger = _load_json(res_dir / "ingest.json")
    audit = _load_json(res_dir / "audit.json")
    prompt_path, prompt_sha = _validate_prompt(
        root=root,
        res_dir=res_dir,
        normalized=normalized,
        prompt_repo_path=prompt_repo_path,
    )

    _validate_source_identity(
        raw_manifest=raw_manifest,
        raw_summary=raw_summary,
        ingest_manifest=ingest_manifest,
        normalized=normalized,
        split_spec=split_spec,
        ragflow_commit=ragflow_commit,
        suite_ref=normalized["suite_ref"],
        root=root,
    )

    conversation_ids = [str(x) for x in (raw_manifest.get("conversation_ids") or [])]
    if not conversation_ids or len(set(conversation_ids)) != len(conversation_ids):
        raise ValueError("results/manifest.json conversation_ids are missing or duplicated")
    query_dates_raw = ((raw_manifest.get("retrieval") or {}).get("query_dates"))
    if not isinstance(query_dates_raw, list) or len(query_dates_raw) != len(conversation_ids):
        raise ValueError("results/manifest.json retrieval.query_dates must align with conversation_ids")
    query_dates = {cid: str(qdate) for cid, qdate in zip(conversation_ids, query_dates_raw)}
    if any(not qdate for qdate in query_dates.values()):
        raise ValueError("results/manifest.json retrieval.query_dates contains an empty anchor")

    _validate_memories_and_ledger(
        raw_memories=raw_memories,
        ingest_ledger=ingest_ledger,
        conversation_ids=conversation_ids,
        normalized=normalized,
    )

    checkpoints = _read_checkpoints(res_dir / "checkpoints.sqlite3")
    retrieval_map: dict[str, dict[str, Any]] = {}
    for payload in checkpoints["retrieval"]:
        qid = str(payload.get("query_id") or "")
        if not qid or qid in retrieval_map:
            raise ValueError("checkpoints.sqlite3 has missing or duplicate retrieval query_id")
        retrieval_map[qid] = payload
    judgment_map: dict[str, dict[str, Any]] = {}
    for payload in checkpoints["judgment"]:
        qid = str(payload.get("query_id") or "")
        if not qid or qid in judgment_map:
            raise ValueError("checkpoints.sqlite3 has missing or duplicate judgment query_id")
        judgment_map[qid] = payload

    questions, answer_snapshots, _, _, _ = _validate_and_build_questions(
        native=native,
        retrieval_map=retrieval_map,
        judgment_map=judgment_map,
        query_dates=query_dates,
        normalized=normalized,
        raw_manifest=raw_manifest,
        raw_summary=raw_summary,
    )
    native_qids = {row["query_id"] for row in questions}
    if set(retrieval_map.keys()) != native_qids or set(judgment_map.keys()) != native_qids:
        raise ValueError("checkpoints.sqlite3 query ids do not match native results")
    if int(raw_manifest.get("question_count", -1)) != len(questions):
        raise ValueError("results/manifest.json question_count does not match native results")
    if len({row["query_id"] for row in questions}) != len(questions):
        raise ValueError("Duplicate query_id entries found in native results")
    if {row["conversation_id"] for row in questions} != set(conversation_ids):
        raise ValueError("Question conversation ids do not match results/manifest.json")

    recomputed = recompute_beam_metrics(questions)
    if recomputed["non_grid_ids"]:
        raise ValueError(f"Questions violate rubric grid: {recomputed['non_grid_ids'][:3]}")
    if recomputed["criteria_mismatches"]:
        raise ValueError(f"Questions disagree with criteria mean: {recomputed['criteria_mismatches'][:3]}")
    canonical_sha = canonical_questions_sha256(questions)
    _validate_summary_and_metrics(
        raw_summary=raw_summary,
        questions=questions,
        recomputed=recomputed,
        split_spec=split_spec,
        conversation_ids=conversation_ids,
        canonical_sha=canonical_sha,
    )

    answer_usage, judge_usage, judge_snapshots, answer_calls, judge_calls = _validate_model_calls(
        model_calls=checkpoints["model"],
        questions=questions,
        normalized=normalized,
    )
    _validate_audit(
        audit=audit,
        question_count=len(questions),
        retrieval_qids=native_qids,
        answer_calls=answer_calls,
        judge_calls=judge_calls,
    )

    expected_answer_model = normalized["answer"]["model"]
    observed_answer_model = completion_model(
        expected_answer_model["canonical_model"], answer_snapshots
    )
    if (
        observed_answer_model["canonical_model"] != expected_answer_model["canonical_model"]
        or observed_answer_model["model_version"] != expected_answer_model["model_version"]
        or observed_answer_model["protocol"] != expected_answer_model["protocol"]
    ):
        raise ValueError("Observed answer model metadata conflicts with the profile")
    expected_judge_model = normalized["judge"]["model"]
    observed_judge_model = completion_model(expected_judge_model["canonical_model"], judge_snapshots)
    if (
        observed_judge_model["canonical_model"] != expected_judge_model["canonical_model"]
        or observed_judge_model["model_version"] != expected_judge_model["model_version"]
        or observed_judge_model["protocol"] != expected_judge_model["protocol"]
    ):
        raise ValueError("Observed judge model metadata conflicts with the profile")

    answer_usage_totals: Counter[str] = Counter()
    for row in questions:
        for key, value in row["tokens"]["answer"].items():
            answer_usage_totals[key] += value
    if dict(answer_usage_totals) != dict(answer_usage):
        raise ValueError("Answer token usage is inconsistent between retrieval and model checkpoints")

    pipeline = {
        "ingest": normalized["ingest"],
        "retrieve": normalized["retrieve"],
        "answer": {**normalized["answer"], "prompt_path": prompt_path, "prompt_sha256": prompt_sha, "model": observed_answer_model},
        "judge": {**normalized["judge"], "model": observed_judge_model},
    }

    summary = _build_summary(
        run_id=run_id,
        split=split,
        questions=questions,
        recomputed=recomputed,
        raw_summary=raw_summary,
        normalized=normalized,
        answer_usage=answer_usage_totals,
        judge_usage=judge_usage,
        answer_calls=answer_calls,
        judge_calls=judge_calls,
    )

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=".import-beam-", dir=root))
    moved = False
    try:
        questions_path = temp_dir / "questions.jsonl.gz"
        write_questions_jsonl_gz(questions_path, questions)
        manifest = {
            "schema_version": 1,
            "run_id": run_id,
            "created_at": created_at,
            "track": "memory",
            "dataset": "beam",
            "split": split,
            "system": "ragflow",
            "mode": normalized["mode"],
            "run_kind": run_kind,
            "status": "complete",
            "publish_to_leaderboard": publish_to_leaderboard,
            "retraction_reason": None,
            "parent_run_id": None,
            "changed_vars": [],
            "suite_ref": normalized["suite_ref"],
            "profile_ref": normalized_profile_ref,
            "questions_sha256": sha256_file(questions_path),
            "dataset_info": {
                "split": split,
                "categories": raw_manifest.get("categories", "all"),
                "conversation_ids": conversation_ids,
                "question_count": len(questions),
                "source_dataset_sha256": raw_manifest.get("dataset_sha256"),
                "canonical_questions_sha256": canonical_sha,
            },
            "code_baselines": {
                "ragflow": {
                    "repo": "https://github.com/infiniflow/ragflow",
                    "commit": ragflow_commit,
                    "version": raw_manifest.get("ragflow_version"),
                    "merged_pr": merged_pr,
                    "main_merge_commit": main_merge_commit,
                },
                "evaluator": {
                    "name": "agent-memory-benchmark",
                    "repo": "https://github.com/hindsightai/agent-memory-benchmark",
                    "commit": raw_manifest["amb_commit"],
                },
            },
            "pipeline": pipeline,
        }
        (temp_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (temp_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        _scan_temp_outputs(temp_dir, run_id)
        from ..verify import verify_run

        temp_errors = verify_run(temp_dir, root)
        if temp_errors:
            raise ValueError("Generated archive failed offline verification: " + "; ".join(temp_errors))
        if out_dir.exists():
            raise FileExistsError(f"Target run directory already exists: {out_dir}")
        os.replace(temp_dir, out_dir)
        moved = True
        final_errors = verify_run(out_dir, root)
        if final_errors:
            shutil.rmtree(out_dir, ignore_errors=True)
            moved = False
            raise ValueError("Published archive failed offline verification: " + "; ".join(final_errors))
    finally:
        if not moved and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
    return out_dir
