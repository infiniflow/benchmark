"""Unified CLI (`ragflow-bench`) for end-to-end runs, verification, re-judging, and import."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import load_dotenv_files, resolve_rejudge_config, resolve_run_beam_config
from .importers.ragflow_beam import import_ragflow_beam_case
from .paths import repo_root
from .rejudge import rejudge_run
from .run_beam import DEFAULT_LLM_TIMEOUT_S, DEFAULT_WAIT_TIMEOUT_S, run_beam_benchmark
from .sanitize import scan_repo
from .verify import verify_all, verify_run


def _cmd_verify(args: argparse.Namespace) -> int:
    root = repo_root()
    if args.run_dir:
        errs = verify_run(Path(args.run_dir), root)
        if not args.no_sanitize:
            for f in scan_repo(root):
                errs.append(f"sanitization leak [{f.rule}] in {f.path}: {f.snippet}")
    else:
        errs = verify_all(root, include_sanitize=not args.no_sanitize)

    if errs:
        print(f"FAIL: {len(errs)} verification error(s):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    target = args.run_dir or "all runs, baselines, external refs, and sanitization"
    print(f"OK: verified {target}")
    return 0


def _cmd_sanitize(_: argparse.Namespace) -> int:
    root = repo_root()
    findings = scan_repo(root)
    if findings:
        print(f"FAIL: {len(findings)} potential leak(s) found:", file=sys.stderr)
        for f in findings:
            print(f"  - [{f.rule}] {f.path}: {f.snippet}", file=sys.stderr)
        return 1
    print("OK: no sensitive paths, endpoints, or secrets detected")
    return 0


def _cmd_rejudge(args: argparse.Namespace) -> int:
    cfg = resolve_rejudge_config(args)
    cats = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
    report = rejudge_run(
        Path(args.run),
        model=cfg["model"],
        base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        temperature=cfg["temperature"],
        max_tokens=cfg["max_tokens"],
        thinking=cfg["thinking"],
        reasoning_effort=cfg["reasoning_effort"],
        json_mode=cfg["json_mode"],
        extra_body=cfg["extra_body"],
        concurrency=cfg["concurrency"],
        limit=args.limit,
        categories=cats,
        timeout_s=cfg["timeout_s"],
        retries=cfg["retries"],
    )
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote detailed report to {args.output}")

    if report["questions_evaluated"] > 0:
        print(
            f"Evaluated {report['questions_evaluated']}/{report['questions_planned']} questions "
            f"(failed={report['questions_failed']}) with {cfg['model']}: "
            f"original={report['original_mean'] * 100:.2f}% -> "
            f"rejudged={report['rejudged_mean'] * 100:.2f}% "
            f"(delta={report['delta'] * 100:+.2f} pp)"
        )
        for cat, info in report["by_category"].items():
            print(
                f"  {cat:26} n={info['count']:2d}  orig={info['original_mean'] * 100:6.2f}%  "
                f"new={info['rejudged_mean'] * 100:6.2f}%  delta={info['delta'] * 100:+6.2f} pp"
            )
    else:
        print(f"ERROR: 0/{report['questions_planned']} questions succeeded", file=sys.stderr)

    if report["questions_failed"] > 0:
        print(f"WARNING: {report['questions_failed']} question(s) failed:", file=sys.stderr)
        for err in report["errors"][:10]:
            print(f"  - {err['query_id']}: {err['error']}", file=sys.stderr)
        return 1
    return 0


def _cmd_run_beam(args: argparse.Namespace) -> int:
    try:
        cfg = resolve_run_beam_config(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    for label, key in (
        ("RAGFLOW_BASE_URL / --ragflow-url", "ragflow_base_url"),
        ("RAGFLOW_API_KEY / --ragflow-api-key", "ragflow_api_key"),
        ("ANSWER_BASE_URL / --answer-base-url", "answer_base_url"),
        ("ANSWER_API_KEY / --answer-api-key", "answer_api_key"),
        ("JUDGE_BASE_URL / --judge-base-url", "judge_base_url"),
        ("JUDGE_API_KEY / --judge-api-key (not reused across different base URLs)", "judge_api_key"),
    ):
        if not cfg[key]:
            print(f"ERROR: {label} is required", file=sys.stderr)
            return 2

    run_id = args.run_id
    if not run_id and not args.resume:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-ragflow-facts")
    if args.output:
        output_dir = Path(args.output)
    elif run_id:
        output_dir = repo_root() / "results" / "memory" / "beam" / "100k" / run_id
    else:
        print("ERROR: --resume requires --output or --run-id to locate the original run", file=sys.stderr)
        return 2
    cats = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
    reuse = [m.strip() for m in args.reuse_memory.split(",") if m.strip()] if args.reuse_memory else None
    if cfg["profile_rerank_model"] and not cfg["rerank_id"] and not reuse and not args.resume:
        print(
            f"WARNING: profile specifies {cfg['profile_rerank_model']} but no reranker will be bound. "
            "Set RAGFLOW_RERANK_ID or --rerank-id to match the profile.",
            file=sys.stderr,
        )

    out = run_beam_benchmark(
        output_dir=output_dir,
        run_id=run_id,
        profile_ref=cfg["profile_ref"],
        profile_ingest_models=cfg["profile_ingest_models"],
        profile_memory_types=cfg["profile_memory_types"],
        profile_rerank_model=cfg["profile_rerank_model"],
        profile_decision_model=cfg["profile_decision_model"],
        ragflow_base_url=cfg["ragflow_base_url"],
        ragflow_api_key=cfg["ragflow_api_key"],
        answer_base_url=cfg["answer_base_url"],
        answer_api_key=cfg["answer_api_key"],
        answer_model=cfg["answer_model"],
        judge_base_url=cfg["judge_base_url"],
        judge_api_key=cfg["judge_api_key"],
        judge_model=cfg["judge_model"],
        ragflow_commit=args.ragflow_commit,
        source_path=Path(args.source) if args.source else None,
        prompt_path=cfg["prompt_path"],
        memory_system_prompt=cfg["memory_system_prompt"],
        llm_id=cfg["llm_id"],
        embd_id=cfg["embd_id"],
        rerank_id=cfg["rerank_id"],
        decision_id=cfg["decision_id"],
        reuse_memories=reuse,
        max_conversations=args.max_conversations,
        categories=cats,
        limit=args.limit,
        retrieve_endpoint=cfg["retrieve_endpoint"],
        retrieve_overrides=cfg["retrieve_overrides"],
        retrieve_types=cfg["retrieve_types"],
        top_n=cfg["top_n"],
        max_tokens=cfg["max_tokens"],
        raw_agent_chars=cfg["raw_agent_chars"],
        similarity_threshold=cfg["similarity_threshold"],
        keywords_similarity_weight=cfg["keywords_similarity_weight"],
        batch_chars=cfg["batch_chars"],
        ingest_temperature=cfg["ingest_temperature"],
        server_requirements=cfg["server_requirements"],
        answer_temperature=cfg["answer_temperature"],
        answer_stream=cfg["answer_stream"],
        answer_max_tokens=cfg["answer_max_tokens"],
        answer_thinking=cfg["answer_thinking"],
        answer_reasoning_effort=cfg["answer_reasoning_effort"],
        answer_extra_body=cfg["answer_extra_body"],
        judge_temperature=cfg["judge_temperature"],
        judge_max_tokens=cfg["judge_max_tokens"],
        judge_thinking=cfg["judge_thinking"],
        judge_reasoning_effort=cfg["judge_reasoning_effort"],
        judge_json_mode=cfg["judge_json_mode"],
        judge_extra_body=cfg["judge_extra_body"],
        concurrency=args.concurrency,
        ragflow_timeout_s=args.ragflow_timeout,
        llm_timeout_s=args.llm_timeout,
        wait_timeout_s=args.wait_timeout,
        poll_interval_s=args.poll_interval,
        resume=args.resume,
        skip_preflight=args.skip_preflight,
    )
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    print(
        f"Done: {summary['coverage']['scored']}/{summary['coverage']['planned']} questions, "
        f"Rubric Mean = {summary['primary_metric']['value'] * 100:.2f}%, "
        f"errors = {summary['errors']}, output = {out}"
    )
    return 1 if (summary["errors"]["generation"] or summary["errors"]["judge"]) else 0


def _cmd_import_beam(args: argparse.Namespace) -> int:
    out_dir = import_ragflow_beam_case(
        Path(args.case_dir),
        profile_ref=args.profile,
        run_id=args.run_id,
        created_at=args.created_at,
        ragflow_commit=args.ragflow_commit,
        merged_pr=args.merged_pr,
        main_merge_commit=args.main_merge_commit,
        prompt_repo_path=args.prompt_path,
        run_kind=args.run_kind,
        publish_to_leaderboard=not args.no_publish,
    )
    print(f"Imported clean run to {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ragflow-bench", description="infiniflow/benchmark CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pv = sub.add_parser("verify", help="Verify run schemas, recomputed scores, hashes, and sanitization")
    pv.add_argument("run_dir", nargs="?", help="Optional single run directory; omit to verify the entire repo")
    pv.add_argument("--no-sanitize", action="store_true", help="Skip repository-wide leak scan")
    pv.set_defaults(func=_cmd_verify)

    ps = sub.add_parser("sanitize", help="Scan the repository for paths, internal endpoints, and secrets")
    ps.set_defaults(func=_cmd_sanitize)

    pr = sub.add_parser(
        "rejudge",
        help="Re-judge archived BEAM answers only (no retrieval or answer generation) with any OpenAI-compatible LLM",
    )
    pr.add_argument("--run", required=True, help="Path to archived run directory containing questions.jsonl.gz")
    pr.add_argument("--profile", help="Optional profile YAML (e.g. profiles/ragflow/memory/beam-100k-facts.yaml)")
    pr.add_argument("--judge-model", help="Judge model ID (overrides profile)")
    pr.add_argument("--base-url", help="OpenAI-compatible API base URL (default: $JUDGE_BASE_URL)")
    pr.add_argument("--api-key", help="API key (default: $JUDGE_API_KEY)")
    pr.add_argument("--temperature", type=float, default=None)
    pr.add_argument("--max-tokens", type=int, default=None, help="Judge max output tokens (default: profile or 8192)")
    pr.add_argument("--thinking", choices=("enabled", "disabled", "adaptive", "omit"), default=None)
    pr.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh", "max", "omit"), default=None)
    pr.add_argument("--json-mode", action="store_true", default=None, help="Send response_format={type: json_object}")
    pr.add_argument("--extra-body", help="Optional JSON object merged into judge request body")
    pr.add_argument("--concurrency", type=int, default=8, help="Concurrent questions (default: 8)")
    pr.add_argument("--limit", type=int, help="Evaluate only the first N matching questions")
    pr.add_argument("--categories", help="Comma-separated BEAM categories to filter")
    pr.add_argument("--timeout", type=float, default=180.0, help="Per-request timeout in seconds (default: 180)")
    pr.add_argument("--retries", type=int, default=6, help="Max attempts on transient/truncation errors (default: 6)")
    pr.add_argument("--output", help="Write full per-question rejudge comparison JSON to this path")
    pr.set_defaults(func=_cmd_rejudge)

    prun = sub.add_parser(
        "run-beam",
        help="Run BEAM-100K end to end (ingest -> extraction -> consolidation -> POST /retrieve -> answer -> rubric judge)",
    )
    prun.add_argument(
        "--profile",
        help="Profile YAML (supports `extends:`; defaults to profiles/ragflow/memory/beam-100k-retrieve-m3-v1.yaml)",
    )
    prun.add_argument("--source", help="Path to BEAM-100K JSON or .parquet (omit to download from Hugging Face)")
    prun.add_argument("--output", help="Output directory (default: results/memory/beam/100k/<run-id>)")
    prun.add_argument("--run-id", help="Run identifier (default: <UTC>-ragflow-facts, or the original ID on resume)")
    prun.add_argument("--ragflow-url", help="RAGFlow base URL (default: $RAGFLOW_BASE_URL)")
    prun.add_argument("--ragflow-api-key", help="RAGFlow API key (default: $RAGFLOW_API_KEY)")
    prun.add_argument("--ragflow-commit", help="RAGFlow commit SHA (40 characters; inherited on resume unless overridden)")
    prun.add_argument("--llm-id", help="RAGFlow extraction/consolidation model ID (default: $RAGFLOW_LLM_ID)")
    prun.add_argument("--embd-id", help="RAGFlow embedding model ID (default: $RAGFLOW_EMBD_ID)")
    prun.add_argument("--rerank-id", help="RAGFlow reranker model ID (default: $RAGFLOW_RERANK_ID)")
    prun.add_argument("--decision-id", help="Optional RAGFlow decision model ID")
    prun.add_argument("--reuse-memory", help="Comma-separated existing memory IDs to skip ingest/extraction")
    prun.add_argument("--prompt-path", default=None, help="Answer prompt path (default: profile or facts-answer-v1.txt)")
    prun.add_argument("--answer-base-url", help="Answer LLM base URL (default: $ANSWER_BASE_URL)")
    prun.add_argument("--answer-api-key", help="Answer LLM API key (default: $ANSWER_API_KEY)")
    prun.add_argument("--answer-model", help="Answer LLM model ID (overrides profile)")
    prun.add_argument("--answer-temperature", type=float, default=None)
    prun.add_argument("--answer-max-tokens", type=int, default=None, help="Optional answer output max_tokens")
    prun.add_argument("--answer-thinking", choices=("enabled", "disabled", "adaptive", "omit"), default=None)
    prun.add_argument("--answer-reasoning-effort", choices=("low", "medium", "high", "xhigh", "max", "omit"), default=None)
    prun.add_argument("--answer-extra-body", help="Optional JSON object merged into answer request body")
    prun.add_argument("--stream", dest="stream", action="store_true", default=None, help="Enable answer streaming")
    prun.add_argument("--no-stream", dest="stream", action="store_false", help="Disable answer streaming")
    prun.add_argument("--judge-base-url", help="Judge LLM base URL (default: $JUDGE_BASE_URL or answer base URL)")
    prun.add_argument(
        "--judge-api-key",
        help="Judge LLM API key (default: $JUDGE_API_KEY; reuses answer key only when base URLs match)",
    )
    prun.add_argument("--judge-model", help="Judge LLM model ID (overrides profile; defaults to answer model)")
    prun.add_argument("--judge-temperature", type=float, default=None)
    prun.add_argument("--judge-max-tokens", type=int, default=None)
    prun.add_argument("--judge-thinking", choices=("enabled", "disabled", "adaptive", "omit"), default=None)
    prun.add_argument("--judge-reasoning-effort", choices=("low", "medium", "high", "xhigh", "max", "omit"), default=None)
    prun.add_argument("--judge-json-mode", action="store_true", default=None)
    prun.add_argument("--judge-extra-body", help="Optional JSON object merged into judge request body")
    prun.add_argument("--max-conversations", type=int, help="Run only first N conversations (marks run diagnostic)")
    prun.add_argument("--categories", help="Comma-separated BEAM categories (marks run diagnostic)")
    prun.add_argument("--limit", type=int, help="Run only first N questions (marks run diagnostic)")
    prun.add_argument("--retrieve-overrides", help="Optional JSON object overriding retrieve defaults (whitelist validated)")
    prun.add_argument("--top-n", type=int, default=None, help="Recall limit (default: profile or 60)")
    prun.add_argument("--max-tokens", type=int, default=None, help="Client context token cap (0 = unlimited)")
    prun.add_argument("--raw-agent-chars", type=int, default=None, help="Sent to /retrieve (0 = unabridged)")
    prun.add_argument("--similarity-threshold", type=float, default=None, help="Optional /retrieve similarity_threshold")
    prun.add_argument("--keywords-similarity-weight", type=float, default=None, help="Optional /retrieve keyword weight")
    prun.add_argument("--batch-chars", type=int, default=None, help="0 = full session per POST /messages")
    prun.add_argument("--concurrency", type=int, default=8)
    prun.add_argument("--ragflow-timeout", type=float, default=300.0)
    prun.add_argument(
        "--llm-timeout", type=float, default=DEFAULT_LLM_TIMEOUT_S,
        help="Socket timeout in seconds for answer and judge requests (default: %(default)g)",
    )
    prun.add_argument(
        "--wait-timeout", type=float, default=DEFAULT_WAIT_TIMEOUT_S,
        help="Total seconds to wait for extraction and consolidation across all memories (default: %(default)g)",
    )
    prun.add_argument("--poll-interval", type=float, default=15.0)
    prun.add_argument("--resume", action="store_true", help="Resume from checkpoints.sqlite3 in --output (reuses ingest/recall/answer/judge stages)")
    prun.add_argument("--skip-preflight", action="store_true")
    prun.set_defaults(func=_cmd_run_beam)

    pi = sub.add_parser("import-beam", help="Import and sanitize a local RAGFlow BEAM case directory")
    pi.add_argument("--case-dir", required=True)
    pi.add_argument("--profile", required=True, help="Explicit profile YAML used to normalize and verify the case")
    pi.add_argument("--run-id", required=True)
    pi.add_argument("--created-at", required=True)
    pi.add_argument("--ragflow-commit", required=True)
    pi.add_argument("--merged-pr", type=int)
    pi.add_argument("--main-merge-commit")
    pi.add_argument("--prompt-path", default=None, help="Repository prompt path (default: profile prompt_path)")
    pi.add_argument("--run-kind", default="official", choices=["official", "ablation", "diagnostic", "rejudge"])
    pi.add_argument("--no-publish", action="store_true")
    pi.set_defaults(func=_cmd_import_beam)

    return p


def main(argv: list[str] | None = None) -> None:
    try:
        load_dotenv_files()
    except FileNotFoundError:
        pass
    parser = build_parser()
    args = parser.parse_args(argv)
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
