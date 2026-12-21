import io
import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from ragflow_benchmark.cli import build_parser
from ragflow_benchmark.model_metadata import canonicalize_model, completion_model
from ragflow_benchmark.rejudge import call_judge_criterion
from ragflow_benchmark.run_beam import (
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


class _FakeRAGFlowClient:
    def __init__(self, *, reused_configs: dict | None = None, failed_rows: int = 0, total_batches: int = 1):
        self.calls: list[tuple[str, str]] = []
        self.reused_configs = reused_configs or {}
        self.failed_rows = failed_rows
        self.total_batches = total_batches
        self._mem_seq = 0
        self.facts_calls = 0

    def get(self, path: str, *, params=None):
        self.calls.append(("GET", path))
        if path == "/system/version":
            return {"version": "v1.0.0-test"}
        if path.endswith("/config"):
            mem_id = path.split("/")[2]
            return self.reused_configs[mem_id]
        if path.endswith("/consolidation"):
            return {"status": "idle", "failed_rows": self.failed_rows, "last_error": ""}
        if path.startswith("/memories/") and "/facts" not in path:
            return {
                "messages": {
                    "total_count": self.total_batches,
                    "message_list": [{"task": {"progress": 1.0}} for _ in range(self.total_batches)],
                },
                "tasks": {"outstanding": 0},
            }
        if path.endswith("/facts"):
            self.facts_calls += 1
            return [
                {
                    "message_type": "memory_facts",
                    "content": "User said hello",
                    "mentioned_at": "2024-03-15 00:00:00",
                    "session_id": "s1",
                }
            ]
        raise AssertionError(f"Unexpected GET {path}")

    def get_with_retry(self, path: str, *, params=None, retries: int = 4):
        return self.get(path, params=params)

    def post(self, path: str, *, json_body):
        self.calls.append(("POST", path))
        if path == "/memories":
            self._mem_seq += 1
            return {"id": f"mem-{self._mem_seq}", "name": json_body["name"]}
        if path == "/messages":
            return {"ok": True}
        raise AssertionError(f"Unexpected POST {path}")

    def put(self, path: str, *, json_body):
        self.calls.append(("PUT", path))
        return {"ok": True}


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
            "run-beam", "--profile", "profiles/ragflow/memory/beam-100k-facts.yaml",
            "--ragflow-url", "http://localhost", "--ragflow-api-key", "test",
            "--answer-base-url", "https://example.invalid/v1", "--answer-api-key", "test",
        ])
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("ragflow_benchmark.cli.run_beam_benchmark", side_effect=TimeoutError) as run,
        ):
            for binding in (None, "reranker@instance@provider"):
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
        }
        with self.assertRaises(ValueError):
            validate_reused_memory_config("mem-1", actual, rerank_id="rerank-b")
        ok = validate_reused_memory_config("mem-1", actual, rerank_id="rerank-a")
        self.assertEqual(ok["rerank_id"], "rerank-a")

    def test_await_memory_ready_rejects_idle_with_failed_rows(self) -> None:
        bad_client = _FakeRAGFlowClient(failed_rows=2)
        with self.assertRaises(RuntimeError):
            await_memory_ready(bad_client, "mem-1", 1, poll_interval=0.01)

        good_client = _FakeRAGFlowClient(failed_rows=0)
        ready = await_memory_ready(good_client, "mem-1", 1, poll_interval=0.01)
        self.assertEqual(ready["consolidation"]["failed_rows"], 0)

    def test_limit_only_ingests_needed_conversations_and_submits_all_before_waiting(self) -> None:
        convs = [_sample_conv("1"), _sample_conv("2"), _sample_conv("3")]
        qs_limit1 = extract_beam_queries(convs, limit=1)
        needed = filter_needed_conversations(convs, qs_limit1)
        self.assertEqual([c["conversation_id"] for c in needed], ["1"])

        # End-to-end check with 2 conversations: all POST /memories + POST /messages happen before consolidation polling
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
                    output_dir=out_dir,
                    run_id="20261221-test-parallel",
                    ragflow_base_url="http://127.0.0.1:9380",
                    ragflow_api_key="k",
                    answer_base_url="https://ans.example/v1",
                    answer_api_key="ak",
                    answer_model="m",
                    judge_base_url="https://ans.example/v1",
                    judge_api_key="ak",
                    judge_model="m",
                    source_path=src,
                    llm_id="llm-1",
                    embd_id="emb-1",
                    skip_preflight=True,
                    poll_interval_s=0.01,
                    _client=fake_client,
                )

            post_indices = [i for i, (m, p) in enumerate(fake_client.calls) if m == "POST" and p == "/messages"]
            poll_indices = [i for i, (m, p) in enumerate(fake_client.calls) if m == "GET" and p.endswith("/consolidation")]
            self.assertEqual(len(post_indices), 2)
            self.assertLess(max(post_indices), min(poll_indices))

    def test_cli_resume_preserves_id_and_commit_after_interruption_before_manifest(self) -> None:
        parser = build_parser()
        run_id = "20261221-original"
        client = _FakeRAGFlowClient()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {}, clear=True),
            patch("ragflow_benchmark.run_beam.RAGFlowClient", return_value=client),
            patch.object(client, "get_with_retry", return_value=[]),
            patch("ragflow_benchmark.run_beam._ensure_encoder", return_value=(None, "chars_div_4")),
        ):
            src = Path(tmp) / "beam.json"
            src.write_text(json.dumps([_sample_conv("1")]), encoding="utf-8")
            out = Path(tmp) / "custom-output"
            command = [
                "run-beam", "--source", str(src), "--output", str(out), "--skip-preflight",
                "--ragflow-url", "http://localhost", "--ragflow-api-key", "test",
                "--llm-id", "llm", "--embd-id", "emb",
                "--answer-model", "model", "--answer-base-url", "https://answer.example/v1",
                "--answer-api-key", "test",
            ]
            commit = "a" * 40
            first = parser.parse_args([*command, "--run-id", run_id, "--ragflow-commit", commit])
            with patch.object(client, "post", side_effect=TimeoutError), self.assertRaises(TimeoutError):
                first.func(first)
            self.assertFalse((out / "manifest.json").exists())

            resumed = parser.parse_args([*command, "--resume"])
            self.assertEqual(resumed.func(resumed), 0)
            for name in ("manifest.json", "summary.json"):
                self.assertEqual(json.loads((out / name).read_text(encoding="utf-8"))["run_id"], run_id)

            def recorded_commit() -> str:
                manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
                return manifest["code_baselines"]["ragflow"]["commit"]

            self.assertEqual(recorded_commit(), commit)

            # A previous runner wrote the ID alone, with the SHA only in the manifest.
            store = RunCheckpointStore(out / "checkpoints.sqlite3")
            try:
                store.put("run", "identity", {"run_id": run_id})
            finally:
                store.close()
            self.assertEqual(resumed.func(resumed), 0)
            self.assertEqual(recorded_commit(), commit)

            override = parser.parse_args([*command, "--resume", "--ragflow-commit", "b" * 40])
            self.assertEqual(override.func(override), 0)
            self.assertEqual(resumed.func(resumed), 0)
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

            # Pass 1: judge fails on second question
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
                    output_dir=out_dir,
                    run_id="20261221-test-resume",
                    ragflow_base_url="http://127.0.0.1:9380",
                    ragflow_api_key="k",
                    answer_base_url="https://ans.example/v1",
                    answer_api_key="ak",
                    answer_model="m",
                    judge_base_url="https://ans.example/v1",
                    judge_api_key="ak",
                    judge_model="m",
                    source_path=src,
                    llm_id="llm-1",
                    embd_id="emb-1",
                    concurrency=1,
                    skip_preflight=True,
                    poll_interval_s=0.01,
                    _client=client1,
                )
            self.assertEqual(answer_calls, 2)
            self.assertEqual(client1.facts_calls, 2)
            summary1 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary1["errors"]["judge"], 1)

            # Pass 2: resume=True must NOT re-ingest, must NOT re-call /facts or answer LLM, only re-judge the failed question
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
                    output_dir=out_dir,
                    run_id="20261221-test-resume",
                    ragflow_base_url="http://127.0.0.1:9380",
                    ragflow_api_key="k",
                    answer_base_url="https://ans.example/v1",
                    answer_api_key="ak",
                    answer_model="m",
                    judge_base_url="https://ans.example/v1",
                    judge_api_key="ak",
                    judge_model="m",
                    source_path=src,
                    llm_id="llm-1",
                    embd_id="emb-1",
                    concurrency=1,
                    resume=True,
                    skip_preflight=True,
                    poll_interval_s=0.01,
                    _client=client2,
                )
            self.assertEqual(answer_calls, 2)  # zero extra answer calls
            self.assertEqual(client2.facts_calls, 0)  # zero extra /facts calls
            self.assertEqual(judge_calls_2, 1)  # only the failed question was re-judged
            self.assertFalse(any(m == "POST" for m, _ in client2.calls))  # zero extra ingest calls
            summary2 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary2["errors"]["judge"], 0)
            self.assertEqual(summary2["primary_metric"]["value"], 1.0)

    def test_limit_1_end_to_end_creates_only_one_memory_and_reuse_memory_checks_actual_config(self) -> None:
        convs = [_sample_conv("1"), _sample_conv("2"), _sample_conv("3")]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "beam.json"
            src.write_text(json.dumps(convs), encoding="utf-8")

            # 1) --limit 1 on 3 conversations must create only 1 memory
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
                    output_dir=Path(tmp) / "run-limit1",
                    run_id="20261221-limit1",
                    ragflow_base_url="http://127.0.0.1:9380",
                    ragflow_api_key="k",
                    answer_base_url="https://ans.example/v1",
                    answer_api_key="ak",
                    answer_model="m",
                    judge_base_url="https://ans.example/v1",
                    judge_api_key="ak",
                    judge_model="m",
                    source_path=src,
                    llm_id="llm-1",
                    embd_id="emb-1",
                    limit=1,
                    skip_preflight=True,
                    poll_interval_s=0.01,
                    _client=c_limit,
                )
            self.assertEqual([p for m, p in c_limit.calls if m == "POST" and p == "/memories"], ["/memories"])

            # 2) Reuse the server's binding and record the two completion roles separately.
            reused_cfg = {
                "mem-a": {
                    "llm_id": "deepseek-ai/DeepSeek-V4.1-Flash-1214@instance@Provider",
                    "embd_id": "emb-a@Provider",
                    "rerank_id": "rerank-a@Provider",
                    "decision_id": "",
                    "system_prompt": "mission",
                }
            }
            c_reuse = _FakeRAGFlowClient(reused_configs=reused_cfg, total_batches=5)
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
                    output_dir=Path(tmp) / "run-reuse",
                    run_id="20261221-reuse",
                    ragflow_base_url="http://127.0.0.1:9380",
                    ragflow_api_key="k",
                    answer_base_url="https://ans.example/v1",
                    answer_api_key="ak",
                    answer_model="deepseek-v4.1-flash",
                    judge_base_url="https://ans.example/v1",
                    judge_api_key="ak",
                    judge_model="deepseek-ai/DeepSeek-V4.1-Flash-1214",
                    source_path=src,
                    reuse_memories=["mem-a"],
                    limit=1,
                    skip_preflight=True,
                    poll_interval_s=0.01,
                    _client=c_reuse,
                )
            manifest = json.loads((out_reuse / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["pipeline"]["retrieve"]["rerank_model"], "rerank-a")
            pipeline = manifest["pipeline"]
            self.assertEqual(answer.call_args.kwargs["model"], "deepseek-v4.1-flash")
            for role in ("extract", "consolidate"):
                self.assertEqual(pipeline["ingest"]["models"][role], "deepseek-ai/DeepSeek-V4.1-Flash-1214")
            self.assertEqual(pipeline["answer"]["model"]["model_version"], "1017")
            self.assertEqual(pipeline["judge"]["model"]["model_version"], "1214")

            # 3) --reuse-memory rejects mismatched reranker argument
            with self.assertRaises(ValueError):
                run_beam_benchmark(
                    output_dir=Path(tmp) / "run-reuse-bad",
                    run_id="20261221-reuse-bad",
                    ragflow_base_url="http://127.0.0.1:9380",
                    ragflow_api_key="k",
                    answer_base_url="https://ans.example/v1",
                    answer_api_key="ak",
                    answer_model="m",
                    judge_base_url="https://ans.example/v1",
                    judge_api_key="ak",
                    judge_model="m",
                    source_path=src,
                    reuse_memories=["mem-a"],
                    rerank_id="rerank-b@Provider",
                    limit=1,
                    skip_preflight=True,
                    poll_interval_s=0.01,
                    _client=c_reuse,
                )


if __name__ == "__main__":
    unittest.main()
