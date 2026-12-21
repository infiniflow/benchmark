"""Import a local RAGFlow BEAM-100K Facts case directory into a clean, sanitized repo run."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

from ..metrics import (
    canonical_questions_sha256,
    percentile,
    prompt_sha256,
    recompute_beam_metrics,
    sha256_file,
    write_questions_jsonl_gz,
)
from ..model_metadata import canonicalize_model, completion_model
from ..paths import repo_root, results_dir


def _extract_usage_totals(usage: dict[str, Any] | None) -> dict[str, int]:
    u = usage or {}
    return {
        "prompt_tokens": int(u.get("prompt_tokens") or 0),
        "cached_tokens": int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        "completion_tokens": int(u.get("completion_tokens") or 0),
        "reasoning_tokens": int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
    }


def import_ragflow_beam_case(
    case_dir: Path,
    *,
    run_id: str,
    created_at: str,
    ragflow_commit: str,
    merged_pr: int | None = None,
    main_merge_commit: str | None = None,
    prompt_repo_path: str = "prompts/memory/beam/facts-answer-v1.txt",
    run_kind: str = "official",
    publish_to_leaderboard: bool = True,
    root: Path | None = None,
) -> Path:
    """Read a local BEAM case directory and write a clean, sanitized run under results/."""
    root = root or repo_root()
    case_dir = case_dir.resolve()
    res_dir = case_dir / "results"

    raw_manifest = json.loads((res_dir / "manifest.json").read_text(encoding="utf-8"))
    raw_summary = json.loads((res_dir / "summary.json").read_text(encoding="utf-8"))
    raw_memories = json.loads((res_dir / "memories.json").read_text(encoding="utf-8"))

    native_rel = raw_summary["groups"]["facts"]["path"]
    native = json.loads((res_dir / native_rel).read_text(encoding="utf-8"))

    used_prompt_text = (res_dir / "answer-prompt-used.txt").read_text(encoding="utf-8")
    repo_prompt_file = root / prompt_repo_path
    if not repo_prompt_file.is_file():
        raise FileNotFoundError(f"Repository prompt file not found: {repo_prompt_file}")
    used_sha = prompt_sha256(used_prompt_text)
    repo_sha = prompt_sha256(repo_prompt_file.read_text(encoding="utf-8"))
    if used_sha != repo_sha:
        raise ValueError(f"Prompt SHA-256 mismatch: case={used_sha} vs repo={repo_sha}")

    sqlite_path = res_dir / "checkpoints.sqlite3"
    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        retrievals: dict[str, dict[str, Any]] = {}
        for (payload,) in con.execute("SELECT payload FROM checkpoints WHERE kind='retrieval'"):
            p = json.loads(payload)
            retrievals[str(p["query_id"])] = p

        judgments: dict[str, dict[str, Any]] = {}
        for (payload,) in con.execute("SELECT payload FROM checkpoints WHERE kind='judgment'"):
            p = json.loads(payload)
            judgments[str(p["query_id"])] = p

        judge_snapshots: Counter[str] = Counter()
        judge_tokens = Counter()
        judge_calls = 0
        for (payload,) in con.execute("SELECT payload FROM checkpoints WHERE kind='model'"):
            p = json.loads(payload)
            if p.get("phase") == "rerun" and p.get("purpose") == "judge":
                judge_calls += 1
                u = p.get("usage") or {}
                if u.get("reported_model"):
                    judge_snapshots[str(u["reported_model"])] += 1
                for k, v in _extract_usage_totals(u).items():
                    judge_tokens[k] += v
    finally:
        con.close()

    answer_tokens = Counter()
    answer_snapshots: Counter[str] = Counter()
    latencies: list[float] = []
    ctx_tokens_list: list[float] = []
    streamed_answers = 0

    questions: list[dict[str, Any]] = []
    for item in sorted(native["results"], key=lambda x: str(x["query_id"])):
        qid = str(item["query_id"])
        meta = item.get("meta") or {}
        ret = retrievals[qid]
        jdg = judgments[qid]
        usage = _extract_usage_totals(ret.get("usage"))
        for k, v in usage.items():
            answer_tokens[k] += v

        settings = ret.get("answer_request_settings") or {}
        for reported in settings.get("reported_models") or []:
            answer_snapshots[str(reported)] += 1
        if settings.get("stream"):
            streamed_answers += 1

        latency_ms = float(item["retrieve_time_ms"])
        ctx_tokens = int(item["context_tokens"])
        latencies.append(latency_ms)
        ctx_tokens_list.append(float(ctx_tokens))

        row: dict[str, Any] = {
            "query_id": qid,
            "conversation_id": str(meta.get("conversation_id") or ""),
            "category": str(meta.get("question_category") or ""),
            "query": str(item["query"]),
            "gold_answers": list(item.get("gold_answers") or []),
            "rubric": list(meta.get("rubric") or []),
            "answer": str(item["answer"]),
            "score": float(item["score"]),
            "grading": {
                "criteria": [
                    {"score": float(c["score"]), "reason": str(c.get("reason") or "")}
                    for c in (jdg.get("criteria") or [])
                ]
            },
            "context_tokens": ctx_tokens,
            "retrieve_time_ms": latency_ms,
            "tokens": {"answer": usage},
        }
        if meta.get("why_unanswerable"):
            row["why_unanswerable"] = str(meta["why_unanswerable"])
        questions.append(row)

    recomputed = recompute_beam_metrics(questions)
    canon_sha = canonical_questions_sha256(questions)

    first_mem = next(iter((raw_memories.get("facts") or {}).values()), {})
    memory_system_prompt = str(first_mem.get("system_prompt") or "").strip()

    ingest_llm_raw = raw_manifest.get("llm_id")
    ingest_embd_raw = raw_manifest.get("embd_id")

    split = str(native.get("split") or "100k")
    out_dir = results_dir(root) / "memory" / "beam" / split / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    questions_path = out_dir / "questions.jsonl.gz"
    write_questions_jsonl_gz(questions_path, questions)
    questions_file_sha = sha256_file(questions_path)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "created_at": created_at,
        "track": "memory",
        "dataset": "beam",
        "split": split,
        "system": "ragflow",
        "mode": "facts",
        "run_kind": run_kind,
        "status": "complete",
        "publish_to_leaderboard": publish_to_leaderboard,
        "retraction_reason": None,
        "parent_run_id": None,
        "changed_vars": [],
        "suite_ref": "suites/memory/beam.yaml",
        "profile_ref": "profiles/ragflow/memory/beam-100k-facts.yaml",
        "questions_sha256": questions_file_sha,
        "dataset_info": {
            "split": split,
            "categories": raw_manifest.get("categories", "all"),
            "conversation_ids": list(raw_manifest.get("conversation_ids") or []),
            "question_count": len(questions),
            "source_dataset_sha256": raw_manifest.get("dataset_sha256"),
            "canonical_questions_sha256": canon_sha,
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
        "pipeline": {
            "ingest": {
                "strategy": "full_session",
                "batch_chars": int(raw_manifest.get("batch_chars", 0)),
                "isolation": "one_memory_per_conversation",
                "memory_types": list(first_mem.get("memory_type") or ["memory_facts"]),
                "system_prompt": memory_system_prompt,
                "models": {
                    "extract": canonicalize_model(ingest_llm_raw),
                    "consolidate": canonicalize_model(ingest_llm_raw),
                    "embedding": canonicalize_model(ingest_embd_raw),
                },
            },
            "retrieve": {
                "endpoint": "GET /api/v1/memories/{id}/facts",
                "top_n": int(raw_manifest.get("top_n", 60)),
                "fusion": raw_manifest.get("fusion") or "rrf",
                "similarity_threshold": 0.2,
                "keyword_weight": 0.7,
                "rerank_model": canonicalize_model(raw_manifest.get("rerank_id")),
                "decision_model": canonicalize_model(raw_manifest.get("decision_id")),
                "context_token_limit": None if raw_manifest.get("max_tokens") == 0 else raw_manifest.get("max_tokens"),
                "raw_agent_char_limit": (
                    None if raw_manifest.get("raw_agent_chars") == 0 else raw_manifest.get("raw_agent_chars")
                ),
                "query_date_policy": "last_time_anchor_midnight",
                "token_counter": raw_manifest.get("token_counter", "cl100k_base"),
            },
            "answer": {
                "prompt_path": prompt_repo_path,
                "prompt_sha256": repo_sha,
                "append_memory_system_prompt": True,
                "model": completion_model(raw_manifest.get("answer_model"), answer_snapshots),
                "params": {
                    "temperature": 0.0,
                    "thinking": raw_manifest.get("answer_thinking", "enabled"),
                    "reasoning_effort": raw_manifest.get("answer_reasoning_effort", "max"),
                    "stream": streamed_answers == len(questions),
                    "output_max_tokens": None,
                },
            },
            "judge": {
                "evaluator": "amb",
                "algorithm": "amb_beam_rubric_v1",
                "model": completion_model(raw_manifest.get("judge_model"), judge_snapshots),
                "params": {
                    "temperature": 0.1,
                    "thinking": "enabled",
                    "reasoning_effort": raw_manifest.get("judge_reasoning_effort", "max"),
                    "stream": False,
                    "output_max_tokens": 8192,
                },
            },
        },
    }

    summary: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "track": "memory",
        "dataset": "beam",
        "split": split,
        "system": "ragflow",
        "mode": "facts",
        "coverage": {
            "planned": len(questions),
            "scored": len(questions),
        },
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
        "breakdowns": {
            "by_category": recomputed["by_category"],
        },
        "latency": {
            "avg_retrieve_time_ms": round(sum(latencies) / len(latencies), 1),
            "p50_retrieve_time_ms": round(percentile(latencies, 50) or 0.0, 1),
            "p95_retrieve_time_ms": round(percentile(latencies, 95) or 0.0, 1),
        },
        "context": {
            "token_counter": raw_manifest.get("token_counter", "cl100k_base"),
            "avg_context_tokens": round(sum(ctx_tokens_list) / len(ctx_tokens_list), 1),
            "p50_context_tokens": round(percentile(ctx_tokens_list, 50) or 0.0, 1),
            "p95_context_tokens": round(percentile(ctx_tokens_list, 95) or 0.0, 1),
        },
        "tokens": {
            "completion_includes_reasoning": True,
            "answer": {
                "calls": len(questions),
                "prompt_tokens": answer_tokens["prompt_tokens"],
                "cached_tokens": answer_tokens["cached_tokens"],
                "completion_tokens": answer_tokens["completion_tokens"],
                "reasoning_tokens": answer_tokens["reasoning_tokens"],
            },
            "judge": {
                "calls": judge_calls,
                "prompt_tokens": judge_tokens["prompt_tokens"],
                "cached_tokens": judge_tokens["cached_tokens"],
                "completion_tokens": judge_tokens["completion_tokens"],
                "reasoning_tokens": judge_tokens["reasoning_tokens"],
            },
        },
        "errors": {
            "generation": int(raw_summary.get("generation_errors", 0)),
            "judge": int(raw_summary.get("judge_errors", 0)),
        },
    }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_dir
