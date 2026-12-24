import copy
import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

import yaml

from ragflow_benchmark.config import (
    DEFAULT_PROFILE_REF,
    LEGACY_PROFILE_REF,
    load_profile,
    normalize_profile_config,
)
from ragflow_benchmark.importers.ragflow_beam import import_ragflow_beam_case
from ragflow_benchmark.metrics import (
    canonical_questions_sha256,
    load_questions_jsonl_gz,
    prompt_sha256,
    sha256_bytes,
)
from ragflow_benchmark.paths import repo_root
from ragflow_benchmark.run_beam import build_retrieve_request_body
from ragflow_benchmark.sanitize import scan_public_json_text, scan_questions_gz
from ragflow_benchmark.verify import verify_run

REPO = repo_root()
PROFILE_REF = DEFAULT_PROFILE_REF
PROMPT_PATH = "prompts/memory/beam/facts-answer-v1.txt"
AMB_COMMIT = "7ac44ddfbbcafffab39af736cc91b40be33dc17c"
RAGFLOW_COMMIT = "a" * 40
MAIN_MERGE_COMMIT = "c" * 40
DATASET_SHA = "b" * 64
MEMORY_ID = "0123456789abcdef" * 2
QID = "1_abstention_0"
QUERY = "What is my favorite color?"
QUERY_DATE = "2024-03-15 00:00:00"
ANSWER = "The favorite color is blue."
CONTEXT = "Memory rows:\n[1] User's favorite color is blue"
RAGFLOW_VERSION = "v1.1.0-1-gaaaaaaaaa"
RUN_ID = "20261223-ragflow-test"


def _retrieval_params() -> dict:
    return {
        "similarity_threshold": 0.2,
        "keywords_similarity_weight": 0.7,
        "overrides": {"fusion": "rrf", "raw_quota": 6, "overview_quota": 8},
    }


def _answer_usage() -> dict:
    return {
        "prompt_tokens": 10,
        "prompt_tokens_details": {"cached_tokens": 2},
        "completion_tokens": 5,
        "completion_tokens_details": {"reasoning_tokens": 3},
    }


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _make_case(tmp: Path) -> tuple[Path, Path, dict]:
    root = tmp / "repo"
    case = tmp / "case"
    profile_path = REPO / "benchmark-runner" / PROFILE_REF
    (root / "benchmark-runner" / "profiles" / "ragflow" / "memory").mkdir(parents=True, exist_ok=True)
    shutil.copy2(profile_path, root / "benchmark-runner" / PROFILE_REF)
    shutil.copy2(
        REPO / "benchmark-runner" / LEGACY_PROFILE_REF,
        root / "benchmark-runner" / LEGACY_PROFILE_REF,
    )
    (root / "benchmark-runner" / "benchmarks.json").write_text("{}\n", encoding="utf-8")
    shutil.copytree(REPO / "benchmark-runner" / "schemas", root / "benchmark-runner" / "schemas")
    (root / PROMPT_PATH).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO / PROMPT_PATH, root / PROMPT_PATH)
    suite = yaml.safe_load((REPO / "benchmark-runner" / "suites" / "memory" / "beam.yaml").read_text(encoding="utf-8"))
    suite = copy.deepcopy(suite)
    suite["splits"]["100k"].update(
        {
            "expected_conversations": 1,
            "conversation_ids": ["1"],
            "expected_questions": 1,
            "expected_per_category": 1,
            "categories": ["abstention"],
            "source_dataset_sha256": DATASET_SHA,
            "canonical_questions_sha256": canonical_questions_sha256(
                [{"query_id": QID, "query": QUERY, "gold_answers": ["Blue."], "rubric": ["Mentions blue"]}]
            ),
        }
    )
    suite_path = root / "benchmark-runner" / "suites" / "memory" / "beam.yaml"
    suite_path.parent.mkdir(parents=True, exist_ok=True)
    suite_path.write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")

    profile_data, _ = load_profile(REPO / "benchmark-runner" / PROFILE_REF, REPO)
    normalized = normalize_profile_config(profile_data)
    prompt_text = (REPO / PROMPT_PATH).read_text(encoding="utf-8")
    prompt_sha = prompt_sha256(prompt_text)
    retrieval_request = build_retrieve_request_body(
        query=QUERY,
        query_date=QUERY_DATE,
        top_n=60,
        raw_agent_chars=0,
        similarity_threshold=0.2,
        keywords_similarity_weight=0.7,
        types=None,
        overrides={"fusion": "rrf", "raw_quota": 6, "overview_quota": 8},
    )
    answer_settings = {
        "temperature": 0.0,
        "stream": True,
        "thinking": {"type": "enabled"},
        "reasoning_effort": "max",
        "model": "MiniMax-M3",
        "reported_models": ["MiniMax-M3"],
    }
    retrieval_payload = {
        "query_id": QID,
        "question": QUERY,
        "query_date": QUERY_DATE,
        "endpoint": f"/api/v1/memories/{MEMORY_ID}/retrieve",
        "retrieval_request": retrieval_request,
        "answer_request_settings": answer_settings,
        "answer": ANSWER,
        "context": CONTEXT,
        "usage": _answer_usage(),
    }
    judgment_payload = {
        "query_id": QID,
        "score": 1.0,
        "criteria": [{"score": 1.0, "reason": "Correct."}],
    }
    model_calls = [
        {
            "purpose": "answer",
            "transport": "stream",
            "model": "MiniMax-M3",
            "usage": _answer_usage(),
        },
        {
            "purpose": "judge",
            "transport": "completion",
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 3,
                "reported_model": "MiniMax-M3",
            },
        },
    ]
    _write_json(
        case / "ingest" / "manifest.json",
        {
            "llm_id": "MiniMax-M3@instance@provider",
            "embd_id": "text-embedding-v4@instance@provider",
            "rerank_id": "qwen3-rerank@instance@provider",
            "decision_id": None,
            "source": "source.json",
            "dataset_sha256": DATASET_SHA,
            "commit": RAGFLOW_COMMIT[:9],
            "workers": 20,
            "batch_chars": 0,
            "temperature": 0.1,
            "write_topics": True,
            "write_transcript": True,
            "write_links": True,
        },
    )
    raw_manifest = {
        "amb_commit": AMB_COMMIT,
        "custom_prompt_sha256": prompt_sha,
        "answer_generation": "direct model system/user messages",
        "dataset_sha256": DATASET_SHA,
        "ragflow_version": RAGFLOW_VERSION,
        "mode": "facts",
        "groups": ["facts"],
        "top_n": 60,
        "max_tokens": 0,
        "batch_chars": 0,
        "llm_id": "MiniMax-M3@instance@provider",
        "embd_id": "text-embedding-v4@instance@provider",
        "decision_id": None,
        "rerank_id": "qwen3-rerank@instance@provider",
        "answer_provider": "minimax",
        "answer_model": "MiniMax-M3",
        "judge_provider": "minimax",
        "judge_model": "MiniMax-M3",
        "answer_reasoning_effort": "max",
        "judge_reasoning_effort": "max",
        "answer_thinking": "enabled",
        "answer_stream": True,
        "question_count": 1,
        "conversation_ids": ["1"],
        "token_counter": "cl100k_base",
        "raw_agent_chars": 0,
        "retrieval": {
            "endpoint": "internal-retrieve",
            "params": _retrieval_params(),
            "query_dates": [QUERY_DATE],
        },
    }
    _write_json(case / "results" / "manifest.json", raw_manifest)
    _write_json(
        case / "results" / "summary.json",
        {
            "mode": "facts",
            "amb_commit": AMB_COMMIT,
            "ragflow_version": RAGFLOW_VERSION,
            "token_counter": "cl100k_base",
            "generation_errors": 0,
            "judge_errors": 0,
            "retrieval": {"params": _retrieval_params()},
            "groups": {
                "facts": {
                    "path": "outputs/facts.json",
                    "total": 1,
                    "mean": 1.0,
                    "per_ability": {
                        "abstention": {
                            "total": 1,
                            "mean": 1.0,
                            "fully_correct": 1,
                            "at_least_half": 1,
                            "zero": 0,
                        }
                    },
                }
            },
            "consolidation": {"1": {"failed_rows": 0, "status": "idle"}},
        },
    )
    _write_json(
        case / "results" / "memories.json",
        {
            "facts": {
                "1": {
                    "id": MEMORY_ID,
                    "memory_type": ["memory_facts", "raw"],
                    "system_prompt": normalized["ingest"]["system_prompt"],
                    "rerank_id": "qwen3-rerank@instance@provider",
                    "decision_id": None,
                }
            }
        },
    )
    _write_json(case / "results" / "ingest.json", {"1": {"complete": True, "batches": 1}})
    _write_json(
        case / "results" / "audit.json",
        {
            "failures": [],
            "retrievals": [{"query_id": QID}],
            "judgments": [{"query_id": QID}],
            "model_calls": [{"query_id": QID}, {"query_id": QID}],
        },
    )
    (case / "results" / "answer-prompt-used.txt").write_text(prompt_text, encoding="utf-8")
    _write_json(
        case / "results" / "outputs" / "facts.json",
        {
            "split": "100k",
            "total_queries": 1,
            "accuracy": 1.0,
            "results": [
                {
                    "query_id": QID,
                    "query": QUERY,
                    "meta": {
                        "question_category": "abstention",
                        "conversation_id": "1",
                        "rubric": ["Mentions blue"],
                    },
                    "gold_answers": ["Blue."],
                    "answer": ANSWER,
                    "context": CONTEXT,
                    "score": 1.0,
                    "retrieve_time_ms": 12.5,
                    "context_tokens": 42,
                }
            ],
        },
    )
    _write_checkpoints(
        case / "results" / "checkpoints.sqlite3",
        [("retrieval", retrieval_payload), ("judgment", judgment_payload), *[("model", call) for call in model_calls]],
    )
    meta = {
        "normalized": normalized,
        "prompt_sha": prompt_sha,
        "retrieval_request": retrieval_request,
        "answer_settings": answer_settings,
        "raw_manifest": raw_manifest,
        "retrieval_payload": retrieval_payload,
        "judgment_payload": judgment_payload,
        "model_calls": model_calls,
    }
    return root, case, meta


def _write_checkpoints(path: Path, rows: list[tuple[str, dict]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path))
    try:
        connection.execute("DROP TABLE IF EXISTS checkpoints")
        connection.execute("DROP TABLE IF EXISTS failures")
        connection.execute("CREATE TABLE checkpoints (kind TEXT, payload TEXT)")
        connection.execute("CREATE TABLE failures (error TEXT)")
        connection.executemany(
            "INSERT INTO checkpoints (kind, payload) VALUES (?, ?)",
            [(kind, json.dumps(payload)) for kind, payload in rows],
        )
        connection.commit()
    finally:
        connection.close()


def _mutate_checkpoint(case: Path, kind: str, transform) -> None:
    path = case / "results" / "checkpoints.sqlite3"
    connection = sqlite3.connect(str(path))
    try:
        rows = list(connection.execute("SELECT rowid, payload FROM checkpoints WHERE kind = ? ORDER BY rowid", (kind,)))
        for rowid, payload_text in rows:
            payload = json.loads(payload_text)
            updated = transform(payload)
            connection.execute(
                "UPDATE checkpoints SET payload = ? WHERE rowid = ?",
                (json.dumps(updated), rowid),
            )
        connection.commit()
    finally:
        connection.close()


class ImportRagflowBeamTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root, self.case, self.meta = _make_case(self.tmp)
        self.out_dir = self.root / "results" / "memory" / "beam" / "100k" / RUN_ID

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _import(self, **overrides):
        kwargs = dict(
            profile_ref=str(self.root / "benchmark-runner" / PROFILE_REF),
            run_id=RUN_ID,
            created_at="2026-12-23T12:08:08Z",
            ragflow_commit=RAGFLOW_COMMIT,
            root=self.root,
        )
        kwargs.update(overrides)
        return import_ragflow_beam_case(self.case, **kwargs)

    def _snapshot_case(self) -> dict[str, str]:
        snapshot = {}
        for path in sorted(self.case.rglob("*")):
            if path.is_file():
                snapshot[path.relative_to(self.case).as_posix()] = sha256_bytes(path.read_bytes())
        return snapshot

    def test_import_success_provenance_sanitization_and_read_only_source(self) -> None:
        before = self._snapshot_case()
        out = self._import(merged_pr=24150, main_merge_commit=MAIN_MERGE_COMMIT)
        self.assertEqual(out, self.out_dir)
        self.assertEqual(self._snapshot_case(), before)
        self.assertEqual(verify_run(out, self.root), [])
        manifest = _read_json(out / "manifest.json")
        summary = _read_json(out / "summary.json")
        self.assertEqual(manifest["run_id"], RUN_ID)
        self.assertEqual(manifest["created_at"], "2026-12-23T12:08:08Z")
        self.assertEqual(manifest["profile_ref"], PROFILE_REF)
        self.assertEqual(manifest["code_baselines"]["ragflow"]["commit"], RAGFLOW_COMMIT)
        self.assertEqual(manifest["code_baselines"]["ragflow"]["version"], RAGFLOW_VERSION)
        self.assertEqual(manifest["code_baselines"]["ragflow"]["merged_pr"], 24150)
        self.assertEqual(manifest["code_baselines"]["ragflow"]["main_merge_commit"], MAIN_MERGE_COMMIT)
        self.assertEqual(manifest["code_baselines"]["evaluator"]["commit"], AMB_COMMIT)
        self.assertEqual(manifest["dataset_info"]["question_count"], 1)
        self.assertEqual(manifest["dataset_info"]["source_dataset_sha256"], DATASET_SHA)
        self.assertEqual(manifest["pipeline"]["retrieve"]["endpoint"], "POST /api/v1/memories/{id}/retrieve")
        self.assertEqual(manifest["pipeline"]["retrieve"]["overrides"], {"fusion": "rrf", "overview_quota": 8, "raw_quota": 6})
        self.assertEqual(manifest["pipeline"]["answer"]["params"]["thinking"], "adaptive")
        self.assertIsNone(manifest["pipeline"]["judge"]["params"]["thinking"])
        self.assertEqual(manifest["pipeline"]["answer"]["model"]["model_snapshot"], "MiniMax-M3")
        self.assertEqual(summary["primary_metric"]["value"], 1.0)
        self.assertEqual(summary["errors"], {"generation": 0, "judge": 0})
        self.assertEqual(summary["tokens"]["answer"]["calls"], 1)
        self.assertEqual(summary["tokens"]["judge"]["calls"], 1)

        rows = load_questions_jsonl_gz(out / "questions.jsonl.gz")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["query_id"], QID)
        self.assertEqual(rows[0]["score"], 1.0)
        self.assertNotIn("context", rows[0])
        blob = json.dumps(rows, ensure_ascii=False)
        manifest_text = (out / "manifest.json").read_text(encoding="utf-8")
        summary_text = (out / "summary.json").read_text(encoding="utf-8")
        self.assertNotIn(MEMORY_ID, blob + manifest_text + summary_text)
        self.assertEqual(scan_questions_gz(out / "questions.jsonl.gz", "questions.jsonl.gz"), [])
        self.assertEqual(scan_public_json_text(manifest_text, "manifest.json"), [])
        self.assertEqual(scan_public_json_text(summary_text, "summary.json"), [])

    def test_import_rejects_existing_target_without_touching_it(self) -> None:
        self.out_dir.mkdir(parents=True)
        marker = self.out_dir / "marker.txt"
        marker.write_text("keep me", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self._import()
        self.assertEqual(marker.read_text(encoding="utf-8"), "keep me")
        self.assertEqual(sorted(p.name for p in self.out_dir.iterdir()), ["marker.txt"])
        self.assertEqual(list(self.tmp.glob(".import-beam-*")), [])

    def test_import_rejects_merged_pr_pair_and_zero_commit(self) -> None:
        with self.assertRaises(ValueError):
            self._import(merged_pr=24150)
        with self.assertRaises(ValueError):
            self._import(main_merge_commit=MAIN_MERGE_COMMIT)
        with self.assertRaises(ValueError):
            self._import(ragflow_commit="0" * 40)
        self.assertFalse(self.out_dir.exists())

    def test_import_conflict_errors_leave_no_partial_archive(self) -> None:
        manifest_path = self.case / "results" / "manifest.json"
        raw_manifest = _read_json(manifest_path)
        raw_manifest["amb_commit"] = "d" * 40
        _write_json(manifest_path, raw_manifest)
        with self.assertRaises(ValueError) as ctx:
            self._import()
        self.assertIn("amb_commit", str(ctx.exception))
        self.assertFalse(self.out_dir.exists())
        self.assertEqual(list(self.tmp.glob(".import-beam-*")), [])

        raw_manifest["amb_commit"] = AMB_COMMIT
        _write_json(manifest_path, raw_manifest)
        prompt_path = self.case / "results" / "answer-prompt-used.txt"
        prompt_path.write_text("different prompt", encoding="utf-8")
        with self.assertRaises(ValueError) as prompt_ctx:
            self._import()
        self.assertIn("Case prompt SHA-256", str(prompt_ctx.exception))
        self.assertFalse(self.out_dir.exists())
        self.assertEqual(list(self.tmp.glob(".import-beam-*")), [])

    def test_import_rejects_legacy_profile(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            self._import(profile_ref=str(self.root / "benchmark-runner" / LEGACY_PROFILE_REF))
        self.assertIn("Legacy profile", str(ctx.exception))
        self.assertFalse(self.out_dir.exists())

    def test_import_rejects_retrieval_request_and_endpoint_tampering(self) -> None:
        _mutate_checkpoint(
            self.case,
            "retrieval",
            lambda payload: {**payload, "retrieval_request": {**payload["retrieval_request"], "limit": 40}},
        )
        with self.assertRaises(ValueError) as ctx:
            self._import()
        self.assertIn("retrieval_request does not match", str(ctx.exception))
        self.assertFalse(self.out_dir.exists())
        self.assertEqual(list(self.tmp.glob(".import-beam-*")), [])

    def test_import_rejects_legacy_facts_endpoint(self) -> None:
        _mutate_checkpoint(
            self.case,
            "retrieval",
            lambda payload: {**payload, "endpoint": f"/api/v1/memories/{MEMORY_ID}/facts"},
        )
        with self.assertRaises(ValueError) as ctx:
            self._import()
        self.assertIn("Retrieve route", str(ctx.exception))
        self.assertFalse(self.out_dir.exists())

    def test_import_rejects_answer_thinking_conflict(self) -> None:
        _mutate_checkpoint(
            self.case,
            "retrieval",
            lambda payload: {
                **payload,
                "answer_request_settings": {**payload["answer_request_settings"], "thinking": {"type": "disabled"}},
            },
        )
        with self.assertRaises(ValueError) as ctx:
            self._import()
        self.assertIn("answer thinking", str(ctx.exception))
        self.assertFalse(self.out_dir.exists())

    def test_import_rejects_score_and_question_set_tampering(self) -> None:
        native_path = self.case / "results" / "outputs" / "facts.json"
        native = _read_json(native_path)
        native["results"][0]["score"] = 0.5
        native["accuracy"] = 0.5
        _write_json(native_path, native)
        with self.assertRaises(ValueError) as ctx:
            self._import()
        self.assertIn("judgment score differs", str(ctx.exception))
        self.assertFalse(self.out_dir.exists())

        native["results"][0]["score"] = 1.0
        native["accuracy"] = 1.0
        native["results"].append(copy.deepcopy(native["results"][0]))
        native["total_queries"] = 2
        _write_json(native_path, native)
        manifest_path = self.case / "results" / "manifest.json"
        raw_manifest = _read_json(manifest_path)
        raw_manifest["question_count"] = 2
        _write_json(manifest_path, raw_manifest)
        with self.assertRaises(ValueError) as dup_ctx:
            self._import()
        self.assertIn("Duplicate query_id", str(dup_ctx.exception))
        self.assertFalse(self.out_dir.exists())
        self.assertEqual(list(self.tmp.glob(".import-beam-*")), [])

    def test_import_rejects_usage_and_ingest_inconsistencies(self) -> None:
        ingest_path = self.case / "results" / "ingest.json"
        ingest = _read_json(ingest_path)
        ingest["1"]["complete"] = False
        _write_json(ingest_path, ingest)
        with self.assertRaises(ValueError) as ctx:
            self._import()
        self.assertIn("not complete", str(ctx.exception))
        self.assertFalse(self.out_dir.exists())

        ingest["1"]["complete"] = True
        _write_json(ingest_path, ingest)
        summary_path = self.case / "results" / "summary.json"
        summary = _read_json(summary_path)
        summary["consolidation"]["1"]["failed_rows"] = 1
        _write_json(summary_path, summary)
        with self.assertRaises(ValueError) as failed_ctx:
            self._import()
        self.assertIn("failed rows", str(failed_ctx.exception))
        self.assertFalse(self.out_dir.exists())

        summary["consolidation"]["1"]["failed_rows"] = 0
        _write_json(summary_path, summary)

        def drop_usage(payload):
            payload["usage"]["prompt_tokens"] = 9
            return payload

        _mutate_checkpoint(self.case, "retrieval", drop_usage)
        manifest_path = self.case / "results" / "manifest.json"
        raw_manifest = _read_json(manifest_path)
        native_path = self.case / "results" / "outputs" / "facts.json"
        native = _read_json(native_path)
        native["results"][0]["answer"] = ANSWER
        _write_json(native_path, native)
        _mutate_checkpoint(
            self.case,
            "retrieval",
            lambda payload: {**payload, "usage": _answer_usage()},
        )
        # Reintroduce an answer-token mismatch between retrieval and model checkpoints.
        _mutate_checkpoint(
            self.case,
            "retrieval",
            lambda payload: {
                **payload,
                "usage": {
                    **payload["usage"],
                    "prompt_tokens": payload["usage"]["prompt_tokens"] + 1,
                },
            },
        )
        with self.assertRaises(ValueError) as usage_ctx:
            self._import()
        self.assertIn("Answer checkpoint usage differs", str(usage_ctx.exception))
        self.assertTrue(raw_manifest["amb_commit"])
        self.assertFalse(self.out_dir.exists())

    def test_import_rejects_sensitive_export_content(self) -> None:
        sensitive = "/ho" + "me/alice/private.txt"
        native_path = self.case / "results" / "outputs" / "facts.json"
        native = _read_json(native_path)
        native["results"][0]["answer"] = sensitive
        _write_json(native_path, native)
        _mutate_checkpoint(
            self.case,
            "retrieval",
            lambda payload: {**payload, "answer": sensitive},
        )
        with self.assertRaises(ValueError) as ctx:
            self._import()
        self.assertIn("sanitization scan", str(ctx.exception))
        self.assertFalse(self.out_dir.exists())
        self.assertEqual(list(self.tmp.glob(".import-beam-*")), [])

    def test_import_rejects_memory_id_leak_in_answer(self) -> None:
        native_path = self.case / "results" / "outputs" / "facts.json"
        native = _read_json(native_path)
        native["results"][0]["answer"] = f"memory {MEMORY_ID}"
        _write_json(native_path, native)
        _mutate_checkpoint(
            self.case,
            "retrieval",
            lambda payload: {**payload, "answer": f"memory {MEMORY_ID}"},
        )
        with self.assertRaises(ValueError) as ctx:
            self._import()
        self.assertIn("sanitization scan", str(ctx.exception))
        self.assertIn("ragflow_memory_id", str(ctx.exception))
        self.assertFalse(self.out_dir.exists())


if __name__ == "__main__":
    unittest.main()
