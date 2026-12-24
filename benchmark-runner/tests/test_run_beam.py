import copy
import io
import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from ragflow_benchmark.cli import build_parser
from ragflow_benchmark.config import DEFAULT_PROFILE_REF, LEGACY_PROFILE_REF
from ragflow_benchmark.model_metadata import canonicalize_model, completion_model
from ragflow_benchmark.rejudge import call_judge_criterion
from ragflow_benchmark.run_beam import (
    DEFAULT_MEMORY_SYSTEM_PROMPT,
    RunCheckpointStore,
    await_memory_ready,
    call_answer_llm,
    extract_beam_queries,
    filter_needed_conversations,
    last_beam_query_date,
    prepare_session_batches,
    render_rows,
    run_beam_benchmark,
    validate_reused_memory_config,
)


def _sample_conv(cid: str) -> dict:
    return {
        "conversation_id": cid,
        "conversation_seed": {"title": f"Topic {cid}", "category": "General"},
        "chat": [
            [
                {"role": "user", "content": f"hi {cid}", "time_anchor": "March-15-2024"},
                {"role": "assistant", "content": f"hello {cid}"},
            ]
        ],
        "probing_questions": {
            "abstention": [
                {"question": f"Q{cid}a?", "ideal_response": "No.", "rubric": ["No info"]},
                {"question": f"Q{cid}b?", "ideal_response": "No.", "rubric": ["No info"]},
            ]
        },
    }


def _default_status(mem_id: str, *, failed_rows: int = 0) -> dict:
    return {
        "memory_id": mem_id,
        "rows": {"facts": 1, "transcript": 0, "topics": 0, "observations": 0},
        "tasks": {"outstanding": 0},
        "consolidation": {
            "status": "idle",
            "attempt_count": 1,
            "failed_rows": failed_rows,
            "last_error": "",
            "consolidated_at": "2024-03-15T00:00:00Z",
        },
        "settled": True,
    }


class _FakeRAGFlowClient:
    def __init__(
        self,
        *,
        reused_configs: dict | None = None,
        failed_rows: int = 0,
        total_batches: int = 1,
        status_sequence: list[dict] | None = None,
        retrieve_response: list[dict] | None = None,
        retrieve_error: Exception | None = None,
        fail_posts: dict[str, Exception] | None = None,
        version: str = "v1.0.0-test",
    ):
        self.calls: list[tuple[str, str]] = []
        self.reused_configs = reused_configs or {}
        self.failed_rows = failed_rows
        self.total_batches = total_batches
        self.status_sequence = list(status_sequence or [])
        self.status_calls = 0
        self.retrieve_response = retrieve_response
        self.retrieve_error = retrieve_error
        self.fail_posts = dict(fail_posts or {})
        self.version = version
        self._mem_seq = 0
        self.memory_batches: Counter[str] = Counter()
        self.retrieve_calls: list[tuple[str, dict]] = []
        self.create_bodies: list[dict] = []
        self.message_bodies: list[dict] = []
        self.put_bodies: list[tuple[str, dict]] = []
        self.facts_calls = 0

    def _status_for(self, mem_id: str) -> dict:
        self.status_calls += 1
        if self.status_sequence:
            index = min(self.status_calls - 1, len(self.status_sequence) - 1)
            return copy.deepcopy(self.status_sequence[index])
        return _default_status(mem_id, failed_rows=self.failed_rows)

    def get(self, path: str, *, params=None):
        self.calls.append(("GET", path))
        if path == "/system/version":
            return {"version": self.version}
        if path.endswith("/config"):
            mem_id = path.split("/")[2]
            return copy.deepcopy(self.reused_configs[mem_id])
        if path.endswith("/status"):
            mem_id = path.split("/")[2]
            return self._status_for(mem_id)
        if path.endswith("/facts"):
            self.facts_calls += 1
            raise AssertionError("Legacy GET /facts must never be called")
        if path.startswith("/memories/"):
            mem_id = path.split("/")[2]
            total = self.memory_batches.get(mem_id, self.total_batches)
            return {
                "messages": {
                    "total_count": total,
                    "message_list": [{"task": {"progress": 1.0}} for _ in range(total)],
                },
                "tasks": {"outstanding": 0},
            }
        raise AssertionError(f"Unexpected GET {path}")

    def get_with_retry(self, path: str, *, params=None, retries: int = 4):
        return self.get(path, params=params)

    def post(self, path: str, *, json_body):
        self.calls.append(("POST", path))
        if path in self.fail_posts:
            raise self.fail_posts[path]
        if path == "/memories":
            self._mem_seq += 1
            mem_id = f"mem-{self._mem_seq}"
            self.create_bodies.append(copy.deepcopy(json_body))
            return {"id": mem_id, "name": json_body["name"]}
        if path == "/messages":
            self.message_bodies.append(copy.deepcopy(json_body))
            for mem_id in json_body.get("memory_id") or []:
                self.memory_batches[str(mem_id)] += 1
            return {"ok": True}
        raise AssertionError(f"Unexpected POST {path}")

    def post_with_retry(self, path: str, *, json_body, retries: int = 4):
        self.calls.append(("POST", path))
        if path.endswith("/retrieve"):
            self.retrieve_calls.append((path, copy.deepcopy(json_body)))
            if self.retrieve_error is not None:
                raise self.retrieve_error
            if self.retrieve_response is not None:
                return copy.deepcopy(self.retrieve_response)
            return [
                {
                    "message_type": "memory_facts",
                    "content": "User said hello",
                    "mentioned_at": "2024-03-15 00:00:00",
                    "session_id": "s1",
                }
            ]
        raise AssertionError(f"Unexpected POST with retry {path}")

    def put(self, path: str, *, json_body):
        self.calls.append(("PUT", path))
        self.put_bodies.append((path, copy.deepcopy(json_body)))
        return {"ok": True}


def _run_args(
    tmp: Path,
    *,
    source: Path,
    output: Path,
    run_id: str = "20261221-test-run",
    client: _FakeRAGFlowClient | None = None,
    **overrides,
):
    kwargs = dict(
        output_dir=output,
        run_id=run_id,
        ragflow_base_url="http://127.0.0.1:9380",
        ragflow_api_key="k",
        answer_base_url="https://ans.example/v1",
        answer_api_key="ak",
        answer_model="m",
        judge_base_url="https://ans.example/v1",
        judge_api_key="ak",
        judge_model="m",
        source_path=source,
        llm_id="llm-1",
        embd_id="emb-1",
        skip_preflight=True,
        poll_interval_s=0.01,
        _client=client or _FakeRAGFlowClient(),
    )
    kwargs.update(overrides)
    return kwargs


class RunBeamTest(unittest.TestCase):
    def test_model_versions_require_evidence_for_each_stage(self) -> None:
        family = "deepseek-ai/DeepSeek-V4.1-Flash"
        alias = "deepseek-v4.1-flash"
        self.assertEqual(canonicalize_model(f"{family}-1214@instance@provider"), f"{family}-1214")
        self.assertEqual(canonicalize_model(f"{alias}@instance@provider"), family)
        self.assertIsNone(completion_model(alias, Counter([alias]))["model_version"])
        self.assertEqual(completion_model(f"{family}-1214", Counter())["model_version"], "1214")
        observed = Counter(["deepseek-v4-1-flash-261017", alias])
        self.assertEqual(completion_model(alias, observed)["model_version"], "1017")
        observed.update(["deepseek-v4-1-flash-261214"])
        self.assertIsNone(completion_model(alias, observed)["model_version"])
        self.assertIsNone(completion_model("other-1214", Counter())["model_version"])

    def test_answer_and_judge_identify_the_same_client(self) -> None:
        cfg = {"base_url": "https://example.invalid/v1", "api_key": "test", "model": "model"}
        judge = {"choices": [{"message": {"content": '{"score": 1, "reason": "ok"}'}}]}
        responses = [
            io.BytesIO(b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n'),
            io.BytesIO(json.dumps(judge).encode()),
        ]
        with patch("urllib.request.urlopen", side_effect=responses) as send:
            call_answer_llm(**cfg, system_prompt="test", user_prompt="hi")
            call_judge_criterion(**cfg, prompt="grade")
        for call in send.call_args_list:
            request = call.args[0]
            self.assertTrue(request.get_header("User-agent").startswith("ragflow-benchmark/"))
            self.assertEqual(request.get_header("Authorization"), "Bearer test")

    def test_run_beam_timeouts(self) -> None:
        parser = build_parser()
        for flags in ([], ["--resume"]):
            args = parser.parse_args(["run-beam", *flags])
            self.assertEqual((args.wait_timeout, args.llm_timeout), (21600, 540))
        custom = parser.parse_args(["run-beam", "--resume", "--wait-timeout", "86400", "--llm-timeout", "600"])
        self.assertEqual((custom.wait_timeout, custom.llm_timeout), (86400, 600))

    def test_profile_warns_when_new_memory_has_no_reranker(self) -> None:
        args = build_parser().parse_args([
            "run-beam",
            "--ragflow-url", "http://localhost", "--ragflow-api-key", "test",
            "--answer-base-url", "https://example.invalid/v1", "--answer-api-key", "test",
        ])
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("ragflow_benchmark.cli.run_beam_benchmark", side_effect=TimeoutError) as run,
        ):
            for binding in (None, "qwen3-rerank@instance@provider"):
                args.rerank_id = binding
                with patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(TimeoutError):
                    args.func(args)
                self.assertEqual(run.call_args.kwargs["rerank_id"], binding)
                self.assertEqual("RAGFLOW_RERANK_ID" in err.getvalue(), binding is None)

    def test_render_rows_order_stated_dates_and_observation_said_rule(self) -> None:
        rows = [
            {
                "message_type": "raw",
                "content": "Raw transcript line",
                "mentioned_at": "2024-04-25 08:01:10",
                "session_id": "s1",
            },
            {
                "message_type": "observation",
                "content": "User prefers dark mode",
                "mentioned_at": "2024-04-25 08:01:10",
                "session_id": "s1",
            },
            {
                "message_type": "memory_facts",
                "content": "User deployed v1 | When: April 20 | Involving: app",
                "mentioned_at": "2024-04-25 08:01:10",
                "session_id": "s1",
            },
        ]
        rendered, count = render_rows(rows, max_tokens=0)
        self.assertEqual(count, 3)
        self.assertTrue(rendered.startswith("[1] User deployed v1"))
        self.assertIn("Occurred: 2024-04-20 00:00:00 (stated)\n", rendered)
        self.assertIn("[2] User prefers dark mode\nSession: s1\nType: observation\n", rendered)
        self.assertIn("[3] Raw transcript line\nSaid: 2024-04-25 08:01:10\n", rendered)

    def test_session_batches_increment_conversation_at_and_last_query_date(self) -> None:
        conv = {
            "conversation_id": "1",
            "chat": [
                [
                    {"role": "user", "content": "hi", "time_anchor": "March-15-2024"},
                    {"role": "assistant", "content": "hello"},
                    {"role": "user", "content": "next", "time_anchor": "March-15-2024"},
                    {"role": "assistant", "content": "ok"},
                ],
                [
                    {"role": "user", "content": "later", "time_anchor": "April-2-2024"},
                    {"role": "assistant", "content": "sure"},
                ],
            ],
            "probing_questions": {
                "abstention": [
                    {"question": "Q?", "ideal_response": "No.", "rubric": "['No info']"}
                ]
            },
        }
        batches, pairs = prepare_session_batches(conv, batch_chars=0)
        self.assertEqual(pairs, 3)
        self.assertEqual(len(batches), 2)
        self.assertEqual(batches[0][2][0]["conversation_at"], "2024-03-15T00:00:00+00:00")
        self.assertEqual(batches[0][2][1]["conversation_at"], "2024-03-15T00:00:02+00:00")
        self.assertEqual(last_beam_query_date(conv), "2024-04-02 00:00:00")

        qs = extract_beam_queries([conv])
        self.assertEqual(len(qs), 1)
        self.assertEqual(qs[0]["query_id"], "1_abstention_0")
        self.assertEqual(qs[0]["rubric"], ["No info"])

    def test_validate_reused_memory_rejects_mismatched_reranker(self) -> None:
        actual = {
            "llm_id": "llm-a",
            "embd_id": "emb-a",
            "rerank_id": "rerank-a",
            "decision_id": "",
            "system_prompt": "mission",
            "temperature": 0.1,
            "memory_type": ["memory_facts"],
        }
        with self.assertRaises(ValueError):
            validate_reused_memory_config("mem-1", actual, rerank_id="rerank-b")
        ok = validate_reused_memory_config("mem-1", actual, rerank_id="rerank-a")
        self.assertEqual(ok["rerank_id"], "rerank-a")

    def test_validate_reused_memory_checks_profile_models_temperature_and_types(self) -> None:
        actual = {
            "llm_id": "MiniMax-M3@instance@provider",
            "embd_id": "text-embedding-v4@instance@provider",
            "rerank_id": "qwen3-rerank@instance@provider",
            "decision_id": "",
            "system_prompt": "mission",
            "temperature": 0.1,
            "memory_type": ["memory_facts", "raw"],
        }
        expected_kwargs = dict(
            expected_ingest_models={
                "extract": "MiniMax-M3",
                "consolidate": "MiniMax-M3",
                "embedding": "Alibaba/text-embedding-v4",
            },
            expected_rerank_model="Qwen/Qwen3-Reranker",
            expected_decision_model=None,
            expected_memory_types=["memory_facts"],
            expected_system_prompt="mission",
            expected_temperature=0.1,
        )
        validated = validate_reused_memory_config("mem-1", actual, **expected_kwargs)
        self.assertEqual(validated["llm_id"], "MiniMax-M3@instance@provider")

        mutations = [
            ("temperature", 0.2),
            ("system_prompt", "different mission"),
            ("memory_type", ["observation"]),
            ("decision_id", "decision@instance@provider"),
            ("llm_id", "other-model@instance@provider"),
            ("embd_id", "other-embedding@instance@provider"),
            ("rerank_id", "qwen3-rerank-b@instance@provider"),
        ]
        for field, value in mutations:
            mutated = {**actual, field: value}
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_reused_memory_config("mem-1", mutated, **expected_kwargs)

    def test_await_memory_ready_rejects_idle_with_failed_rows(self) -> None:
        bad_client = _FakeRAGFlowClient(failed_rows=2)
        with self.assertRaises(RuntimeError):
            await_memory_ready(bad_client, "mem-1", 1, poll_interval=0.01)

        good_client = _FakeRAGFlowClient(failed_rows=0)
        ready = await_memory_ready(good_client, "mem-1", 1, poll_interval=0.01)
        self.assertEqual(ready["consolidation"]["failed_rows"], 0)

    def test_await_memory_ready_polls_pending_states_and_rejects_bad_states(self) -> None:
        pending_running = {
            **_default_status("mem-1"),
            "settled": False,
            "tasks": {"outstanding": 2},
            "consolidation": {
                "status": "running",
                "attempt_count": 1,
                "failed_rows": 0,
                "last_error": "",
                "consolidated_at": None,
            },
        }
        pending_waiting = {
            **pending_running,
            "tasks": {"outstanding": 1},
            "consolidation": {**pending_running["consolidation"], "status": "waiting"},
        }
        settled = _default_status("mem-1")
        client = _FakeRAGFlowClient(status_sequence=[pending_running, pending_waiting, settled])
        ready = await_memory_ready(client, "mem-1", 1, poll_interval=0.001, wait_timeout=1.0)
        self.assertEqual(ready["consolidation"]["failed_rows"], 0)
        self.assertEqual(client.status_calls, 3)

        def status_with(**changes) -> dict:
            data = _default_status("mem-1")
            data.update(changes)
            return data

        def consolidation_with(**changes) -> dict:
            data = _default_status("mem-1")
            data["consolidation"] = {**data["consolidation"], **changes}
            return data

        terminal_cases = [
            (status_with(settled=False, tasks={"outstanding": 0}, consolidation={"status": "idle", "failed_rows": 1}), "failed_rows=1"),
            (consolidation_with(status="failed", failed_rows=0), "consolidation failed"),
            (consolidation_with(status="exhausted", failed_rows=0), "consolidation exhausted"),
            (consolidation_with(status="weird", failed_rows=0), "unknown consolidation status"),
            (status_with(settled="yes"), "boolean settled"),
            (status_with(tasks={"outstanding": True}), "invalid tasks.outstanding"),
            (status_with(tasks={}), "missing tasks.outstanding"),
            (status_with(consolidation={"failed_rows": 0}), "missing consolidation.status"),
            (status_with(consolidation={"status": "idle"}), "missing consolidation.failed_rows"),
            ({"memory_id": "other-memory", "settled": True, "tasks": {"outstanding": 0}, "consolidation": {"status": "idle", "failed_rows": 0}}, "returned memory_id"),
            ({"tasks": {"outstanding": 0}, "consolidation": {"status": "idle", "failed_rows": 0}}, "returned memory_id"),
            ({"memory_id": "mem-1", "tasks": {"outstanding": 0}, "consolidation": {"status": "idle", "failed_rows": 0}}, "missing boolean settled"),
        ]
        for status, expected in terminal_cases:
            with self.subTest(expected=expected):
                bad = _FakeRAGFlowClient(status_sequence=[status])
                with self.assertRaises(RuntimeError) as ctx:
                    await_memory_ready(bad, "mem-1", 1, poll_interval=0.001, wait_timeout=0.05)
                self.assertIn(expected, str(ctx.exception))

        mismatch = _FakeRAGFlowClient(total_batches=2)
        with self.assertRaises(RuntimeError) as ctx:
            await_memory_ready(mismatch, "mem-1", 1, poll_interval=0.001, wait_timeout=0.05)
        self.assertIn("messages.total_count=2", str(ctx.exception))

        stuck = _FakeRAGFlowClient(status_sequence=[pending_running])
        with self.assertRaises(TimeoutError):
            await_memory_ready(stuck, "mem-1", 1, poll_interval=0.001, wait_timeout=0.01)

    def test_pending_memory_does_not_start_retrieval(self) -> None:
        pending = {**_default_status("mem-1"), "settled": False, "tasks": {"outstanding": 1}, "consolidation": {**_default_status("mem-1")["consolidation"], "status": "pending"}}
        settled = _default_status("mem-1")
        convs = [_sample_conv("1")]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "beam.json"
            src.write_text(json.dumps(convs), encoding="utf-8")
            client = _FakeRAGFlowClient(status_sequence=[pending, pending, settled])
            with (
                patch(
                    "ragflow_benchmark.run_beam.call_answer_llm",
                    return_value=("Answer", "snap-1", {"prompt_tokens": 10, "completion_tokens": 5}),
                ),
                patch(
                    "ragflow_benchmark.run_beam.grade_beam_question",
                    return_value={
                        "score": 1.0,
                        "criteria": [{"score": 1.0, "reason": "ok"}],
                        "observed_models": ["snap-1"],
                        "usage": {"calls": 1, "prompt_tokens": 5, "cached_tokens": 0, "completion_tokens": 3, "reasoning_tokens": 0},
                    },
                ),
            ):
                run_beam_benchmark(
                    **_run_args(
                        Path(tmp),
                        source=src,
                        output=Path(tmp) / "run",
                        run_id="20261221-pending",
                        client=client,
                        limit=1,
                    )
                )
            status_indices = [
                i for i, (method, path) in enumerate(client.calls)
                if method == "GET" and path.endswith("/status")
            ]
            retrieve_indices = [
                i for i, (method, path) in enumerate(client.calls) if method == "POST" and path.endswith("/retrieve")
            ]
            self.assertEqual(len(status_indices), 3)
            self.assertLess(max(status_indices), min(retrieve_indices))
            self.assertEqual(len(client.retrieve_calls), 1)

    def test_limit_only_ingests_needed_conversations_and_submits_all_before_waiting(self) -> None:
        convs = [_sample_conv("1"), _sample_conv("2"), _sample_conv("3")]
        qs_limit1 = extract_beam_queries(convs, limit=1)
        needed = filter_needed_conversations(convs, qs_limit1)
        self.assertEqual([c["conversation_id"] for c in needed], ["1"])

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "beam.json"
            src.write_text(json.dumps(convs[:2]), encoding="utf-8")
            out_dir = Path(tmp) / "run"
            fake_client = _FakeRAGFlowClient()
            with (
                patch(
                    "ragflow_benchmark.run_beam.call_answer_llm",
                    return_value=("Answer", "snap-1", {"prompt_tokens": 10, "completion_tokens": 5}),
                ),
                patch(
                    "ragflow_benchmark.run_beam.grade_beam_question",
                    return_value={
                        "score": 1.0,
                        "criteria": [{"score": 1.0, "reason": "ok"}],
                        "observed_models": ["snap-1"],
                        "usage": {"calls": 1, "prompt_tokens": 5, "cached_tokens": 0, "completion_tokens": 3, "reasoning_tokens": 0},
                    },
                ),
            ):
                run_beam_benchmark(
                    **_run_args(
                        Path(tmp),
                        source=src,
                        output=out_dir,
                        run_id="20261221-test-parallel",
                        client=fake_client,
                    )
                )

            post_indices = [i for i, (m, p) in enumerate(fake_client.calls) if m == "POST" and p == "/messages"]
            poll_indices = [i for i, (m, p) in enumerate(fake_client.calls) if m == "GET" and p.endswith("/status")]
            self.assertEqual(len(post_indices), 2)
            self.assertLess(max(post_indices), min(poll_indices))

    def test_cli_resume_preserves_id_and_commit_after_interruption_before_manifest(self) -> None:
        parser = build_parser()
        run_id = "20261221-original"
        commit = "a" * 40
        client = _FakeRAGFlowClient()
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "beam.json"
            src.write_text(json.dumps([_sample_conv("1")]), encoding="utf-8")
            out = Path(tmp) / "custom-output"
            command = [
                "run-beam", "--profile", DEFAULT_PROFILE_REF,
                "--source", str(src), "--output", str(out), "--skip-preflight",
                "--ragflow-url", "http://localhost", "--ragflow-api-key", "test",
                "--llm-id", "MiniMax-M3@inst@provider", "--embd-id", "text-embedding-v4@inst@provider",
                "--rerank-id", "qwen3-rerank@inst@provider",
                "--answer-base-url", "https://answer.example/v1", "--answer-api-key", "test",
                "--poll-interval", "0.01",
            ]
            first = parser.parse_args([*command, "--run-id", run_id, "--ragflow-commit", commit])
            with (
                patch.dict(os.environ, {}, clear=True),
                patch("ragflow_benchmark.run_beam.RAGFlowClient", return_value=client),
                patch("ragflow_benchmark.run_beam.call_answer_llm", return_value=("Answer", "snap-1", {"prompt_tokens": 1, "completion_tokens": 1})),
                patch(
                    "ragflow_benchmark.run_beam.grade_beam_question",
                    return_value={
                        "score": 1.0,
                        "criteria": [{"score": 1.0, "reason": "ok"}],
                        "observed_models": ["snap-1"],
                        "usage": {"calls": 1, "prompt_tokens": 1, "cached_tokens": 0, "completion_tokens": 1, "reasoning_tokens": 0},
                    },
                ),
                patch("ragflow_benchmark.run_beam.write_questions_jsonl_gz", side_effect=RuntimeError("crash before manifest")),
                self.assertRaises(RuntimeError),
            ):
                first.func(first)
            self.assertFalse((out / "manifest.json").exists())

            resumed = parser.parse_args([*command, "--resume"])
            with (
                patch.dict(os.environ, {}, clear=True),
                patch("ragflow_benchmark.run_beam.RAGFlowClient", return_value=_FakeRAGFlowClient()),
                patch("ragflow_benchmark.run_beam.call_answer_llm", side_effect=AssertionError("cached answer must be reused")),
                patch("ragflow_benchmark.run_beam.grade_beam_question", side_effect=AssertionError("cached judgment must be reused")),
            ):
                self.assertEqual(resumed.func(resumed), 0)
            for name in ("manifest.json", "summary.json"):
                self.assertEqual(json.loads((out / name).read_text(encoding="utf-8"))["run_id"], run_id)

            def recorded_commit() -> str:
                manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
                return manifest["code_baselines"]["ragflow"]["commit"]

            self.assertEqual(recorded_commit(), commit)

            # Older checkpoints wrote only run identity; the manifest supplies the commit.
            store = RunCheckpointStore(out / "checkpoints.sqlite3")
            try:
                store.put("run", "identity", {"run_id": run_id})
            finally:
                store.close()
            resumed_manifest_commit = parser.parse_args([*command, "--resume"])
            with (
                patch.dict(os.environ, {}, clear=True),
                patch("ragflow_benchmark.run_beam.RAGFlowClient", return_value=_FakeRAGFlowClient()),
                patch("ragflow_benchmark.run_beam.call_answer_llm", side_effect=AssertionError("cached answer must be reused")),
                patch("ragflow_benchmark.run_beam.grade_beam_question", side_effect=AssertionError("cached judgment must be reused")),
            ):
                self.assertEqual(resumed_manifest_commit.func(resumed_manifest_commit), 0)
            self.assertEqual(recorded_commit(), commit)

            resumed_override = parser.parse_args([*command, "--resume", "--ragflow-commit", "b" * 40])
            with (
                patch.dict(os.environ, {}, clear=True),
                patch("ragflow_benchmark.run_beam.RAGFlowClient", return_value=_FakeRAGFlowClient()),
                patch("ragflow_benchmark.run_beam.call_answer_llm", side_effect=AssertionError("cached answer must be reused")),
                patch("ragflow_benchmark.run_beam.grade_beam_question", side_effect=AssertionError("cached judgment must be reused")),
            ):
                self.assertEqual(resumed_override.func(resumed_override), 0)
            self.assertEqual(recorded_commit(), "b" * 40)

    def test_staged_checkpoint_resume_reuses_recall_and_answer_when_judge_fails(self) -> None:
        convs = [_sample_conv("1")]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "beam.json"
            src.write_text(json.dumps(convs), encoding="utf-8")
            out_dir = Path(tmp) / "run"

            answer_calls = 0

            def fake_answer(**_kwargs):
                nonlocal answer_calls
                answer_calls += 1
                return ("Saved answer", "snap-1", {"prompt_tokens": 10, "completion_tokens": 5})

            def flaky_judge(row, **_kwargs):
                if row["query_id"] == "1_abstention_1":
                    raise RuntimeError("judge timeout")
                return {
                    "score": 1.0,
                    "criteria": [{"score": 1.0, "reason": "ok"}],
                    "observed_models": ["snap-1"],
                    "usage": {"calls": 1, "prompt_tokens": 5, "cached_tokens": 0, "completion_tokens": 3, "reasoning_tokens": 0},
                }

            client1 = _FakeRAGFlowClient()
            with (
                patch("ragflow_benchmark.run_beam.call_answer_llm", side_effect=fake_answer),
                patch("ragflow_benchmark.run_beam.grade_beam_question", side_effect=flaky_judge),
            ):
                run_beam_benchmark(
                    **_run_args(
                        Path(tmp),
                        source=src,
                        output=out_dir,
                        run_id="20261221-test-resume",
                        client=client1,
                        concurrency=1,
                    )
                )
            self.assertEqual(answer_calls, 2)
            self.assertEqual(len(client1.retrieve_calls), 2)
            summary1 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary1["errors"]["judge"], 1)

            judge_calls_2 = 0

            def ok_judge(row, **_kwargs):
                nonlocal judge_calls_2
                judge_calls_2 += 1
                return {
                    "score": 1.0,
                    "criteria": [{"score": 1.0, "reason": "ok"}],
                    "observed_models": ["snap-1"],
                    "usage": {"calls": 1, "prompt_tokens": 5, "cached_tokens": 0, "completion_tokens": 3, "reasoning_tokens": 0},
                }

            client2 = _FakeRAGFlowClient()
            with (
                patch("ragflow_benchmark.run_beam.call_answer_llm", side_effect=fake_answer),
                patch("ragflow_benchmark.run_beam.grade_beam_question", side_effect=ok_judge),
            ):
                run_beam_benchmark(
                    **_run_args(
                        Path(tmp),
                        source=src,
                        output=out_dir,
                        run_id="20261221-test-resume",
                        client=client2,
                        concurrency=1,
                        resume=True,
                    )
                )
            self.assertEqual(answer_calls, 2)
            self.assertEqual(client2.retrieve_calls, [])
            self.assertEqual(judge_calls_2, 1)
            self.assertFalse(any(m == "POST" for m, _ in client2.calls))
            summary2 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary2["errors"]["judge"], 0)
            self.assertEqual(summary2["primary_metric"]["value"], 1.0)

    def test_resume_changed_retrieval_config_recomputes_retrieval_and_answer(self) -> None:
        convs = [_sample_conv("1")]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "beam.json"
            src.write_text(json.dumps(convs), encoding="utf-8")
            out_dir = Path(tmp) / "run"
            row = [{"message_type": "memory_facts", "content": "Fact A", "mentioned_at": "2024-03-15 00:00:00", "session_id": "s1"}]
            client1 = _FakeRAGFlowClient(retrieve_response=row)
            answers: list[str] = []

            def fake_answer(**_kwargs):
                answer_text = f"Answer {len(answers) + 1}"
                answers.append(answer_text)
                return (answer_text, "snap-1", {"prompt_tokens": 10, "completion_tokens": 5})

            def ok_judge(row, **_kwargs):
                return {
                    "score": 1.0,
                    "criteria": [{"score": 1.0, "reason": "ok"}],
                    "observed_models": ["snap-1"],
                    "usage": {"calls": 1, "prompt_tokens": 5, "cached_tokens": 0, "completion_tokens": 3, "reasoning_tokens": 0},
                }

            with (
                patch("ragflow_benchmark.run_beam.call_answer_llm", side_effect=fake_answer),
                patch("ragflow_benchmark.run_beam.grade_beam_question", side_effect=ok_judge),
            ):
                run_beam_benchmark(
                    **_run_args(
                        Path(tmp),
                        source=src,
                        output=out_dir,
                        run_id="20261221-resume-retrieve",
                        client=client1,
                        limit=1,
                        retrieve_overrides={"fusion": "rrf", "raw_quota": 6, "overview_quota": 8},
                    )
                )
                client2 = _FakeRAGFlowClient(retrieve_response=row)
                run_beam_benchmark(
                    **_run_args(
                        Path(tmp),
                        source=src,
                        output=out_dir,
                        run_id="20261221-resume-retrieve",
                        client=client2,
                        limit=1,
                        retrieve_overrides={"fusion": "weighted_sum", "raw_quota": 0, "overview_quota": 0},
                        resume=True,
                    )
                )

            self.assertEqual(len(client1.retrieve_calls), 1)
            self.assertEqual(len(client2.retrieve_calls), 1)
            self.assertEqual(client2.retrieve_calls[0][1]["overrides"], {"fusion": "weighted_sum", "raw_quota": 0, "overview_quota": 0})
            self.assertEqual(answers, ["Answer 1", "Answer 2"])
            self.assertFalse(any(m == "POST" and p in {"/memories", "/messages"} for m, p in client2.calls))
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["primary_metric"]["value"], 1.0)

    def test_resume_changed_ingest_config_refuses_old_memory(self) -> None:
        convs = [_sample_conv("1")]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "beam.json"
            src.write_text(json.dumps(convs), encoding="utf-8")
            out_dir = Path(tmp) / "run"
            client1 = _FakeRAGFlowClient()
            with (
                patch("ragflow_benchmark.run_beam.call_answer_llm", return_value=("Answer", "snap-1", {"prompt_tokens": 1, "completion_tokens": 1})),
                patch("ragflow_benchmark.run_beam.grade_beam_question", return_value={"score": 1.0, "criteria": [{"score": 1.0, "reason": "ok"}], "observed_models": ["snap-1"], "usage": {"calls": 1, "prompt_tokens": 1, "cached_tokens": 0, "completion_tokens": 1, "reasoning_tokens": 0}}),
            ):
                run_beam_benchmark(
                    **_run_args(
                        Path(tmp),
                        source=src,
                        output=out_dir,
                        run_id="20261221-resume-ingest",
                        client=client1,
                        limit=1,
                    )
                )
            client2 = _FakeRAGFlowClient()
            with self.assertRaises(ValueError) as ctx:
                run_beam_benchmark(
                    **_run_args(
                        Path(tmp),
                        source=src,
                        output=out_dir,
                        run_id="20261221-resume-ingest",
                        client=client2,
                        limit=1,
                        llm_id="different-llm",
                        resume=True,
                    )
                )
            self.assertIn("changed since checkpoint", str(ctx.exception))
            self.assertFalse(any(m == "POST" for m, _ in client2.calls))

    def test_write_outcome_unknown_refuses_blind_resend(self) -> None:
        convs = [_sample_conv("1")]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "beam.json"
            src.write_text(json.dumps(convs), encoding="utf-8")
            for fail_path, expected_resume_text in (
                ("/memories", "POST /memories"),
                ("/messages", "Previous /messages write"),
            ):
                with self.subTest(fail_path=fail_path):
                    out_dir = Path(tmp) / f"run-{fail_path.strip('/')}"
                    failing = _FakeRAGFlowClient(fail_posts={fail_path: TimeoutError("lost response")})
                    with self.assertRaises(RuntimeError) as ctx:
                        run_beam_benchmark(
                            **_run_args(
                                Path(tmp),
                                source=src,
                                output=out_dir,
                                run_id="20261221-write-unknown",
                                client=failing,
                                limit=1,
                            )
                        )
                    self.assertIn("outcome unknown", str(ctx.exception))
                    resumed = _FakeRAGFlowClient()
                    with self.assertRaises(ValueError) as resume_ctx:
                        run_beam_benchmark(
                            **_run_args(
                                Path(tmp),
                                source=src,
                                output=out_dir,
                                run_id="20261221-write-unknown",
                                client=resumed,
                                limit=1,
                                resume=True,
                            )
                        )
                    self.assertIn(expected_resume_text, str(resume_ctx.exception))
                    self.assertIn("Do not blindly resend", str(resume_ctx.exception))
                    self.assertFalse(any(m == "POST" for m, _ in resumed.calls))

    def test_missing_ingest_cache_fingerprint_is_rejected(self) -> None:
        convs = [_sample_conv("1")]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "beam.json"
            src.write_text(json.dumps(convs), encoding="utf-8")
            out_dir = Path(tmp) / "run"
            out_dir.mkdir()
            store = RunCheckpointStore(out_dir / "checkpoints.sqlite3")
            try:
                store.put(
                    "ingest",
                    "1",
                    {
                        "memory_id": "mem-old",
                        "expected_batches": 1,
                        "accepted_batches": [[1, 1]],
                        "complete": True,
                        "fingerprint": "",
                    },
                )
            finally:
                store.close()
            client = _FakeRAGFlowClient()
            with self.assertRaises(ValueError) as ctx:
                run_beam_benchmark(
                    **_run_args(
                        Path(tmp),
                        source=src,
                        output=out_dir,
                        run_id="20261221-old-cache",
                        client=client,
                        limit=1,
                        resume=True,
                    )
                )
            self.assertIn("no fingerprint", str(ctx.exception))
            self.assertFalse(any(m == "POST" for m, _ in client.calls))

    def test_limit_1_end_to_end_creates_only_one_memory_and_reuse_memory_checks_actual_config(self) -> None:
        convs = [_sample_conv("1"), _sample_conv("2"), _sample_conv("3")]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "beam.json"
            src.write_text(json.dumps(convs), encoding="utf-8")

            c_limit = _FakeRAGFlowClient()
            with (
                patch(
                    "ragflow_benchmark.run_beam.call_answer_llm",
                    return_value=("Answer", "snap-1", {"prompt_tokens": 10, "completion_tokens": 5}),
                ),
                patch(
                    "ragflow_benchmark.run_beam.grade_beam_question",
                    return_value={
                        "score": 1.0,
                        "criteria": [{"score": 1.0, "reason": "ok"}],
                        "observed_models": ["snap-1"],
                        "usage": {"calls": 1, "prompt_tokens": 5, "cached_tokens": 0, "completion_tokens": 3, "reasoning_tokens": 0},
                    },
                ),
            ):
                run_beam_benchmark(
                    **_run_args(
                        Path(tmp),
                        source=src,
                        output=Path(tmp) / "run-limit1",
                        run_id="20261221-limit1",
                        client=c_limit,
                        limit=1,
                    )
                )
            self.assertEqual([p for m, p in c_limit.calls if m == "POST" and p == "/memories"], ["/memories"])

            reused_cfg = {
                "mem-a": {
                    "llm_id": "deepseek-ai/DeepSeek-V4.1-Flash-1214@instance@Provider",
                    "embd_id": "emb-a@Provider",
                    "rerank_id": "rerank-a@Provider",
                    "decision_id": "",
                    "system_prompt": DEFAULT_MEMORY_SYSTEM_PROMPT,
                    "temperature": 0.1,
                    "memory_type": ["memory_facts", "raw"],
                }
            }
            c_reuse = _FakeRAGFlowClient(reused_configs=reused_cfg, total_batches=1)
            with (
                patch(
                    "ragflow_benchmark.run_beam.call_answer_llm",
                    return_value=("Answer", "deepseek-v4-1-flash-261017", {"prompt_tokens": 10, "completion_tokens": 5}),
                ) as answer,
                patch(
                    "ragflow_benchmark.run_beam.grade_beam_question",
                    return_value={
                        "score": 1.0,
                        "criteria": [{"score": 1.0, "reason": "ok"}],
                        "observed_models": ["deepseek-v4-1-flash-261214"],
                        "usage": {"calls": 1, "prompt_tokens": 5, "cached_tokens": 0, "completion_tokens": 3, "reasoning_tokens": 0},
                    },
                ),
            ):
                out_reuse = run_beam_benchmark(
                    **_run_args(
                        Path(tmp),
                        source=src,
                        output=Path(tmp) / "run-reuse",
                        run_id="20261221-reuse",
                        client=c_reuse,
                        reuse_memories=["mem-a"],
                        limit=1,
                        llm_id=None,
                        embd_id=None,
                        answer_model="deepseek-v4.1-flash",
                        judge_model="deepseek-ai/DeepSeek-V4.1-Flash-1214",
                    )
                )
            manifest = json.loads((out_reuse / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["pipeline"]["retrieve"]["rerank_model"], "rerank-a")
            pipeline = manifest["pipeline"]
            self.assertEqual(answer.call_args.kwargs["model"], "deepseek-v4.1-flash")
            for role in ("extract", "consolidate"):
                self.assertEqual(pipeline["ingest"]["models"][role], "deepseek-ai/DeepSeek-V4.1-Flash-1214")
            self.assertEqual(pipeline["answer"]["model"]["model_version"], "1017")
            self.assertEqual(pipeline["judge"]["model"]["model_version"], "1214")

            with self.assertRaises(ValueError):
                run_beam_benchmark(
                    **_run_args(
                        Path(tmp),
                        source=src,
                        output=Path(tmp) / "run-reuse-bad",
                        run_id="20261221-reuse-bad",
                        client=c_reuse,
                        reuse_memories=["mem-a"],
                        rerank_id="rerank-b@Provider",
                        limit=1,
                        llm_id=None,
                        embd_id=None,
                    )
                )


if __name__ == "__main__":
    unittest.main()
