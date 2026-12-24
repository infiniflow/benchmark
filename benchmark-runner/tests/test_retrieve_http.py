import contextlib
import copy
import json
import os
import tempfile
import threading
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

from ragflow_benchmark.cli import build_parser
from ragflow_benchmark.config import DEFAULT_PROFILE_REF, load_profile, normalize_profile_config
from ragflow_benchmark.run_beam import (
    RAGFlowClient,
    RAGFlowRequestError,
    build_retrieve_request_body,
    run_beam_benchmark,
)

MEMORY_ID = "0123456789abcdef" * 2
FIXTURE_QUERY = "What is my favorite color?"
FIXTURE_DATE = "2024-03-15 00:00:00"
FIXTURE_CONVERSATION = {
    "conversation_id": "1",
    "conversation_seed": {"title": "Color", "category": "General"},
    "chat": [
        [
            {"role": "user", "content": "Remember: my favorite color is blue.", "time_anchor": "March-15-2024"},
            {"role": "assistant", "content": "Noted."},
        ]
    ],
    "probing_questions": {
        "abstention": [
            {"question": FIXTURE_QUERY, "ideal_response": "Blue.", "rubric": ["Must mention blue"]}
        ]
    },
}


class _AppServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, handler_fn):
        super().__init__(("127.0.0.1", 0), _RequestHandler)
        self.handler_fn = handler_fn
        self.records: list[dict] = []
        self.lock = threading.Lock()


class _RequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _handle(self):
        parsed = urllib.parse.urlsplit(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        body = None
        if raw:
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                body = raw.decode("utf-8", errors="replace")
        with self.server.lock:
            self.server.records.append(
                {
                    "method": self.command,
                    "path": parsed.path,
                    "query": parsed.query,
                    "headers": dict(self.headers),
                    "body": body,
                }
            )
        status, headers, payload = self.server.handler_fn(
            self.command, parsed.path, parsed.query, body
        )
        headers = dict(headers or {})
        if isinstance(payload, (dict, list)):
            data = json.dumps(payload).encode("utf-8")
            headers.setdefault("Content-Type", "application/json")
        elif isinstance(payload, bytes):
            data = payload
        elif payload is None:
            data = b""
        else:
            data = str(payload).encode("utf-8")
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = _handle
    do_POST = _handle
    do_PUT = _handle


@contextlib.contextmanager
def _serve(handler_fn):
    server = _AppServer(handler_fn)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class _RagflowApp:
    def __init__(
        self,
        *,
        retrieve_payload: object = None,
        business_error: bool = False,
        ready: bool = True,
        pending_polls: int = 0,
    ):
        self.retrieve_payload = retrieve_payload
        self.business_error = business_error
        self.ready = ready
        self.pending_polls = pending_polls
        self.message_count = 0
        self.status_polls = 0
        self.retrieve_attempts = 0

    def handle(self, method, path, query, body):
        if method == "GET" and path == "/api/v1/system/version":
            return 200, {}, {"code": 0, "data": {"version": "v1.1.0-http-test"}}
        if method == "POST" and path == "/api/v1/memories":
            return 200, {}, {"code": 0, "data": {"id": MEMORY_ID, "name": (body or {}).get("name")}}
        if method == "PUT" and path == f"/api/v1/memories/{MEMORY_ID}":
            return 200, {}, {"code": 0, "data": {}}
        if method == "POST" and path == "/api/v1/messages":
            self.message_count += 1
            return 200, {}, {"code": 0, "data": {}}
        if method == "GET" and path == f"/api/v1/memories/{MEMORY_ID}/status":
            self.status_polls += 1
            settled = self.ready and self.status_polls > self.pending_polls
            return 200, {}, {
                "code": 0,
                "data": {
                    "memory_id": MEMORY_ID,
                    "rows": {"facts": 1, "transcript": 0, "topics": 0, "observations": 0},
                    "tasks": {"outstanding": 0 if settled else 1},
                    "consolidation": {
                        "status": "idle" if settled else "running",
                        "attempt_count": 1,
                        "failed_rows": 0,
                        "last_error": "",
                        "consolidated_at": FIXTURE_DATE if settled else None,
                    },
                    "settled": settled,
                },
            }
        if method == "GET" and path == f"/api/v1/memories/{MEMORY_ID}":
            return 200, {}, {
                "code": 0,
                "data": {"messages": {"total_count": self.message_count, "message_list": []}},
            }
        if method == "POST" and path == f"/api/v1/memories/{MEMORY_ID}/retrieve":
            self.retrieve_attempts += 1
            if self.business_error:
                return 200, {}, {"code": 102, "message": "invalid retrieve request"}
            return 200, {}, {"code": 0, "data": copy.deepcopy(self.retrieve_payload)}
        return 404, {}, {"code": 404, "message": f"unexpected {method} {path}"}


class _LLMApp:
    def __init__(self):
        self.answer_requests: list[dict] = []
        self.judge_requests: list[dict] = []

    def handle(self, method, path, query, body):
        if path != "/v1/chat/completions":
            return 404, {}, {"error": f"unexpected {path}"}
        if body.get("stream"):
            self.answer_requests.append(copy.deepcopy(body))
            events = [
                {
                    "model": "MiniMax-M3",
                    "choices": [{"delta": {"content": "Blue"}, "finish_reason": None}],
                },
                {
                    "model": "MiniMax-M3",
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 10,
                        "prompt_tokens_details": {"cached_tokens": 2},
                        "completion_tokens": 5,
                        "completion_tokens_details": {"reasoning_tokens": 3},
                    },
                },
            ]
            raw = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
            return 200, {"Content-Type": "text/event-stream"}, raw
        self.judge_requests.append(copy.deepcopy(body))
        return 200, {}, {
            "model": "MiniMax-M3",
            "choices": [
                {
                    "message": {"content": json.dumps({"score": 1.0, "reason": "Correct"})},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        }


def _default_retrieve_payload() -> list[dict]:
    return [
        {
            "message_type": "memory_facts",
            "content": "User's favorite color is blue",
            "mentioned_at": "2024-03-15 00:00:00",
            "session_id": "s1",
        }
    ]


class RetrieveHttpTest(unittest.TestCase):
    def _write_source(self, tmp: Path) -> Path:
        src = tmp / "beam.json"
        src.write_text(json.dumps([FIXTURE_CONVERSATION]), encoding="utf-8")
        return src

    def test_cli_captures_exact_retrieve_and_m3_model_requests(self) -> None:
        ragflow_app = _RagflowApp(retrieve_payload=_default_retrieve_payload())
        llm_app = _LLMApp()
        with (
            _serve(ragflow_app.handle) as (ragflow_server, ragflow_url),
            _serve(llm_app.handle) as (_, llm_url),
            tempfile.TemporaryDirectory() as tmp_name,
        ):
            tmp = Path(tmp_name)
            src = self._write_source(tmp)
            out = tmp / "run"
            parser = build_parser()
            args = parser.parse_args(
                [
                    "run-beam",
                    "--profile", DEFAULT_PROFILE_REF,
                    "--source", str(src),
                    "--output", str(out),
                    "--run-id", "20261223-http-integration",
                    "--ragflow-url", ragflow_url,
                    "--ragflow-api-key", "test",
                    "--llm-id", "MiniMax-M3@inst@provider",
                    "--embd-id", "text-embedding-v4@inst@provider",
                    "--rerank-id", "qwen3-rerank@inst@provider",
                    "--answer-base-url", f"{llm_url}/v1",
                    "--answer-api-key", "test",
                    "--skip-preflight",
                    "--poll-interval", "0.001",
                    "--limit", "1",
                    "--ragflow-commit", "c" * 40,
                ]
            )
            with (
                patch.dict(os.environ, {}, clear=True),
                patch("ragflow_benchmark.run_beam.active_token_counter", return_value="cl100k_base"),
            ):
                self.assertEqual(args.func(args), 0)

            retrieve_requests = [
                req for req in ragflow_server.records if req["path"].endswith("/retrieve")
            ]
            self.assertEqual(len(retrieve_requests), 1)
            retrieve = retrieve_requests[0]
            self.assertEqual(retrieve["method"], "POST")
            self.assertEqual(retrieve["path"], f"/api/v1/memories/{MEMORY_ID}/retrieve")
            self.assertEqual(
                retrieve["body"],
                {
                    "query": FIXTURE_QUERY,
                    "query_date": FIXTURE_DATE,
                    "limit": 60,
                    "raw_agent_chars": 0,
                    "similarity_threshold": 0.2,
                    "keywords_similarity_weight": 0.7,
                    "overrides": {"fusion": "rrf", "raw_quota": 6, "overview_quota": 8},
                },
            )
            self.assertFalse(any("/facts" in req["path"] for req in ragflow_server.records))
            self.assertEqual(ragflow_app.retrieve_attempts, 1)

            create_requests = [r for r in ragflow_server.records if r["path"] == "/api/v1/memories"]
            self.assertEqual(len(create_requests), 1)
            create_request = create_requests[0]
            self.assertEqual(create_request["body"]["memory_type"], ["memory_facts"])
            self.assertEqual(create_request["body"]["llm_id"], "MiniMax-M3@inst@provider")
            self.assertEqual(create_request["body"]["embd_id"], "text-embedding-v4@inst@provider")
            self.assertEqual(create_request["body"]["rerank_id"], "qwen3-rerank@inst@provider")
            put_requests = [r for r in ragflow_server.records if r["method"] == "PUT"]
            self.assertEqual(len(put_requests), 1)
            self.assertEqual(put_requests[0]["body"]["temperature"], 0.1)

            self.assertEqual(len(llm_app.answer_requests), 1)
            answer_body = llm_app.answer_requests[0]
            self.assertEqual(answer_body["model"], "MiniMax-M3")
            self.assertEqual(answer_body["temperature"], 0.0)
            self.assertEqual(answer_body["stream"], True)
            self.assertEqual(answer_body["stream_options"], {"include_usage": True})
            self.assertEqual(answer_body["thinking"], {"type": "adaptive"})
            self.assertEqual(answer_body["reasoning_effort"], "max")
            self.assertNotIn("max_tokens", answer_body)
            self.assertIn(FIXTURE_QUERY, answer_body["messages"][1]["content"])
            self.assertIn(FIXTURE_DATE, answer_body["messages"][1]["content"])

            self.assertEqual(len(llm_app.judge_requests), 1)
            judge_body = llm_app.judge_requests[0]
            self.assertEqual(judge_body["model"], "MiniMax-M3")
            self.assertEqual(judge_body["temperature"], 0.1)
            self.assertEqual(judge_body["max_tokens"], 8192)
            self.assertEqual(judge_body["reasoning_effort"], "max")
            self.assertNotIn("thinking", judge_body)
            self.assertNotIn("stream", judge_body)

            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            pipeline = manifest["pipeline"]
            self.assertEqual(manifest["code_baselines"]["ragflow"]["commit"], "c" * 40)
            self.assertEqual(pipeline["ingest"]["temperature"], 0.1)
            self.assertEqual(
                pipeline["ingest"]["server_requirements"],
                {
                    "RAGFLOW_MEMORY_GRAPH_WRITE_LINKS": True,
                    "RAGFLOW_MEMORY_INGEST_WRITE_TOPICS": True,
                    "RAGFLOW_MEMORY_INGEST_WRITE_TRANSCRIPT": True,
                },
            )
            self.assertEqual(pipeline["ingest"]["models"]["extract"], "MiniMax-M3")
            self.assertEqual(pipeline["ingest"]["models"]["consolidate"], "MiniMax-M3")
            self.assertEqual(pipeline["ingest"]["models"]["embedding"], "Alibaba/text-embedding-v4")
            self.assertEqual(pipeline["retrieve"]["endpoint"], "POST /api/v1/memories/{id}/retrieve")
            self.assertEqual(pipeline["retrieve"]["overrides"], {"fusion": "rrf", "overview_quota": 8, "raw_quota": 6})
            self.assertEqual(pipeline["retrieve"]["raw_agent_char_limit"], 0)
            self.assertIsNone(pipeline["retrieve"]["context_token_limit"])
            self.assertEqual(pipeline["retrieve"]["rerank_model"], "Qwen/Qwen3-Reranker")
            self.assertIsNone(pipeline["retrieve"]["decision_model"])
            self.assertEqual(pipeline["answer"]["params"]["temperature"], 0.0)
            self.assertEqual(pipeline["answer"]["params"]["thinking"], "adaptive")
            self.assertEqual(pipeline["answer"]["params"]["reasoning_effort"], "max")
            self.assertTrue(pipeline["answer"]["params"]["stream"])
            self.assertIsNone(pipeline["answer"]["params"]["output_max_tokens"])
            self.assertEqual(pipeline["judge"]["params"]["temperature"], 0.1)
            self.assertIsNone(pipeline["judge"]["params"]["thinking"])
            self.assertEqual(pipeline["judge"]["params"]["reasoning_effort"], "max")
            self.assertFalse(pipeline["judge"]["params"]["stream"])
            self.assertEqual(pipeline["judge"]["params"]["output_max_tokens"], 8192)
            self.assertEqual(pipeline["answer"]["model"]["model_snapshot"], "MiniMax-M3")
            self.assertEqual(pipeline["judge"]["model"]["model_snapshot"], "MiniMax-M3")
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["primary_metric"]["value"], 1.0)
            self.assertEqual(summary["tokens"]["answer"]["calls"], 1)
            self.assertEqual(summary["tokens"]["judge"]["calls"], 1)

            profile_data, _ = load_profile(DEFAULT_PROFILE_REF)
            normalized = normalize_profile_config(profile_data)
            manifest_pipeline = copy.deepcopy(pipeline)
            for role in ("answer", "judge"):
                manifest_pipeline[role]["model"].pop("model_snapshot", None)
            self.assertEqual(manifest_pipeline["ingest"], normalized["ingest"])
            self.assertEqual(manifest_pipeline["retrieve"], normalized["retrieve"])
            self.assertEqual(manifest_pipeline["answer"], normalized["answer"])
            self.assertEqual(manifest_pipeline["judge"], normalized["judge"])

    def test_retrieve_body_omits_overrides_when_unset_and_keeps_zero_values(self) -> None:
        minimal = build_retrieve_request_body(
            query="Q",
            query_date="",
            top_n=10,
            raw_agent_chars=None,
            similarity_threshold=0.0,
            keywords_similarity_weight=0.0,
            types=None,
            overrides=None,
        )
        self.assertEqual(
            minimal,
            {
                "query": "Q",
                "limit": 10,
                "similarity_threshold": 0.0,
                "keywords_similarity_weight": 0.0,
            },
        )
        zeros = build_retrieve_request_body(
            query="Q",
            query_date=FIXTURE_DATE,
            top_n=10,
            raw_agent_chars=0,
            similarity_threshold=0.2,
            keywords_similarity_weight=0.7,
            types=["memory_facts"],
            overrides={"raw_quota": 0, "overview_quota": 0},
        )
        self.assertEqual(zeros["raw_agent_chars"], 0)
        self.assertEqual(zeros["overrides"], {"raw_quota": 0, "overview_quota": 0})
        self.assertEqual(zeros["types"], ["memory_facts"])

        for overrides, expect_override in ((None, False), ({"raw_quota": 0, "overview_quota": 0}, True), ({}, True)):
            app = _RagflowApp(retrieve_payload=_default_retrieve_payload())
            with _serve(app.handle) as (server, ragflow_url), tempfile.TemporaryDirectory() as tmp_name:
                tmp = Path(tmp_name)
                src = self._write_source(tmp)
                with (
                    patch(
                        "ragflow_benchmark.run_beam.call_answer_llm",
                        return_value=("Blue", "MiniMax-M3", {"prompt_tokens": 1, "completion_tokens": 1}),
                    ),
                    patch(
                        "ragflow_benchmark.run_beam.grade_beam_question",
                        return_value={
                            "score": 1.0,
                            "criteria": [{"score": 1.0, "reason": "ok"}],
                            "observed_models": ["MiniMax-M3"],
                            "usage": {"calls": 1, "prompt_tokens": 1, "cached_tokens": 0, "completion_tokens": 1, "reasoning_tokens": 0},
                        },
                    ),
                ):
                    run_beam_benchmark(
                        output_dir=tmp / "run",
                        run_id="20261223-http-overrides",
                        ragflow_base_url=ragflow_url,
                        ragflow_api_key="test",
                        answer_base_url="https://answer.example/v1",
                        answer_api_key="test",
                        answer_model="MiniMax-M3",
                        judge_base_url="https://answer.example/v1",
                        judge_api_key="test",
                        judge_model="MiniMax-M3",
                        source_path=src,
                        llm_id="MiniMax-M3@inst@provider",
                        embd_id="text-embedding-v4@inst@provider",
                        rerank_id="qwen3-rerank@inst@provider",
                        retrieve_overrides=overrides,
                        limit=1,
                        skip_preflight=True,
                        poll_interval_s=0.001,
                        answer_temperature=0.0,
                        answer_stream=True,
                        answer_thinking="adaptive",
                        answer_reasoning_effort="max",
                        judge_temperature=0.1,
                        judge_max_tokens=8192,
                        judge_reasoning_effort="max",
                    )
                retrieve_req = [
                    req for req in server.records if req["path"].endswith("/retrieve")
                ][0]
                self.assertEqual("overrides" in retrieve_req["body"], expect_override)
                self.assertEqual(retrieve_req["body"]["raw_agent_chars"], 0)
                if expect_override:
                    self.assertEqual(retrieve_req["body"]["overrides"], overrides)

    def test_empty_retrieve_result_short_circuits_without_llm_calls(self) -> None:
        for payload in (None, []):
            with self.subTest(payload=payload):
                app = _RagflowApp(retrieve_payload=payload)
                with _serve(app.handle) as (server, ragflow_url), tempfile.TemporaryDirectory() as tmp_name:
                    tmp = Path(tmp_name)
                    src = self._write_source(tmp)
                    with (
                        patch("ragflow_benchmark.run_beam.call_answer_llm", side_effect=AssertionError("must not answer")),
                        patch("ragflow_benchmark.run_beam.grade_beam_question", side_effect=AssertionError("must not judge")),
                    ):
                        out = run_beam_benchmark(
                            output_dir=tmp / "run",
                            run_id="20261223-http-empty",
                            ragflow_base_url=ragflow_url,
                            ragflow_api_key="test",
                            answer_base_url="https://answer.example/v1",
                            answer_api_key="test",
                            answer_model="MiniMax-M3",
                            judge_base_url="https://answer.example/v1",
                            judge_api_key="test",
                            judge_model="MiniMax-M3",
                            source_path=src,
                            llm_id="MiniMax-M3@inst@provider",
                            embd_id="text-embedding-v4@inst@provider",
                            rerank_id="qwen3-rerank@inst@provider",
                            limit=1,
                            skip_preflight=True,
                            poll_interval_s=0.001,
                        )
                    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
                    self.assertEqual(summary["errors"], {"generation": 0, "judge": 0})
                    self.assertEqual(summary["primary_metric"]["value"], 0.0)
                    self.assertFalse(any("/facts" in req["path"] for req in server.records))

    def test_retrieve_failure_and_invalid_response_do_not_fallback(self) -> None:
        cases = [
            ("business_error", dict(retrieve_payload=None, business_error=True), 1),
            ("invalid_response", dict(retrieve_payload={"message_type": "memory_facts"}), 1),
        ]
        for name, app_kwargs, expected_attempts in cases:
            with self.subTest(case=name):
                app = _RagflowApp(**app_kwargs)
                with _serve(app.handle) as (server, ragflow_url), tempfile.TemporaryDirectory() as tmp_name:
                    tmp = Path(tmp_name)
                    src = self._write_source(tmp)
                    with (
                        patch("ragflow_benchmark.run_beam.call_answer_llm", side_effect=AssertionError("must not answer")),
                        patch("ragflow_benchmark.run_beam.grade_beam_question", side_effect=AssertionError("must not judge")),
                    ):
                        out = run_beam_benchmark(
                            output_dir=tmp / "run",
                            run_id="20261223-http-failure",
                            ragflow_base_url=ragflow_url,
                            ragflow_api_key="test",
                            answer_base_url="https://answer.example/v1",
                            answer_api_key="test",
                            answer_model="MiniMax-M3",
                            judge_base_url="https://answer.example/v1",
                            judge_api_key="test",
                            judge_model="MiniMax-M3",
                            source_path=src,
                            llm_id="MiniMax-M3@inst@provider",
                            embd_id="text-embedding-v4@inst@provider",
                            rerank_id="qwen3-rerank@inst@provider",
                            limit=1,
                            skip_preflight=True,
                            poll_interval_s=0.001,
                        )
                    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
                    self.assertEqual(summary["errors"], {"generation": 1, "judge": 0})
                    self.assertEqual(summary["primary_metric"]["value"], 0.0)
                    self.assertEqual(app.retrieve_attempts, expected_attempts)
                    self.assertFalse(any("/facts" in req["path"] for req in server.records))

    def test_ragflow_client_retry_classification_and_base_url_dedup(self) -> None:
        counts: dict[str, int] = {}
        lock = threading.Lock()

        def handler(method, path, query, body):
            with lock:
                counts[path] = counts.get(path, 0) + 1
                attempt = counts[path]
            if path == "/api/v1/system/version":
                return 200, {}, {"code": 0, "data": {"version": "v1"}}
            if path == "/api/v1/retry429":
                if attempt <= 2:
                    return 429, {}, {"code": 429, "message": "rate limited"}
                return 200, {}, {"code": 0, "data": {"ok": True}}
            if path == "/api/v1/retry500":
                return 500, {}, {"code": 500, "message": "server error"}
            if path == "/api/v1/business":
                return 200, {}, {"code": 123, "message": "business error"}
            if path == "/api/v1/auth":
                return 401, {}, {"code": 401, "message": "unauthorized"}
            if path == "/api/v1/bad":
                return 400, {}, {"code": 400, "message": "bad request"}
            if path == "/api/v1/messages":
                return 429, {}, {"code": 429, "message": "write rate limited"}
            return 404, {}, {"code": 404, "message": "not found"}

        with _serve(handler) as (_, base_url), patch("ragflow_benchmark.run_beam.time.sleep", return_value=None):
            client = RAGFlowClient(base_url + "/api/v1", "test", timeout_s=5.0)
            self.assertEqual(client.get("/system/version"), {"version": "v1"})
            self.assertEqual(counts["/api/v1/system/version"], 1)

            self.assertEqual(client.get_with_retry("/retry429", retries=4), {"ok": True})
            self.assertEqual(counts["/api/v1/retry429"], 3)

            with self.assertRaises(RAGFlowRequestError) as ctx:
                client.get_with_retry("/retry500", retries=3)
            self.assertTrue(ctx.exception.retryable)
            self.assertEqual(ctx.exception.status_code, 500)
            self.assertEqual(counts["/api/v1/retry500"], 3)

            for path, status in (("/business", None), ("/auth", 401), ("/bad", 400)):
                with self.subTest(path=path), self.assertRaises(RAGFlowRequestError) as err_ctx:
                    client.get_with_retry(path, retries=3)
                self.assertFalse(err_ctx.exception.retryable)
                if status is not None:
                    self.assertEqual(err_ctx.exception.status_code, status)
                self.assertEqual(counts[f"/api/v1{path}"], 1)

            with self.assertRaises(RAGFlowRequestError) as write_ctx:
                client.post("/messages", json_body={"memory_id": ["x"]})
            self.assertTrue(write_ctx.exception.retryable)
            self.assertEqual(counts["/api/v1/messages"], 1)

            timeout_client = RAGFlowClient("http://127.0.0.1:1", "test", timeout_s=0.01)
            fake_opener = Mock()
            fake_opener.open.side_effect = TimeoutError("socket timed out")
            timeout_client._opener = fake_opener
            with self.assertRaises(RAGFlowRequestError) as timeout_ctx:
                timeout_client.post_with_retry("/memories/x/retrieve", json_body={"query": "q"}, retries=2)
            self.assertTrue(timeout_ctx.exception.retryable)
            self.assertEqual(fake_opener.open.call_count, 2)


if __name__ == "__main__":
    unittest.main()
