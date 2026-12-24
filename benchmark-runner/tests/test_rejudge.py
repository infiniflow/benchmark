import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ragflow_benchmark.metrics import load_questions_jsonl_gz, write_questions_jsonl_gz
from ragflow_benchmark.paths import repo_root
from ragflow_benchmark.rejudge import (
    DEFAULT_JUDGE_MAX_TOKENS,
    TruncatedResponseError,
    build_judge_request_body,
    build_rubric_prompt,
    clamp_rubric_score,
    effective_rubric_items,
    parse_judge_json,
    rejudge_run,
    validate_completion_response,
)


class RejudgeTest(unittest.TestCase):
    def test_effective_rubric_items_frames_event_ordering(self) -> None:
        row = {
            "category": "event_ordering",
            "rubric": ["Event A", "LLM response should mention Event B"],
            "gold_answers": [],
        }
        self.assertEqual(
            effective_rubric_items(row),
            ["LLM response should mention: Event A", "LLM response should mention Event B"],
        )

    def test_clamp_rubric_score_matches_amb(self) -> None:
        self.assertEqual(clamp_rubric_score(0.9), 1.0)
        self.assertEqual(clamp_rubric_score(0.75), 1.0)
        self.assertEqual(clamp_rubric_score(0.74), 0.5)
        self.assertEqual(clamp_rubric_score(0.25), 0.5)
        self.assertEqual(clamp_rubric_score(0.24), 0.0)

    def test_parse_judge_json_strict_validation(self) -> None:
        raw = '```json\n{"score": 0.5, "reason": "Partially covered."}\n```'
        self.assertEqual(parse_judge_json(raw), (0.5, "Partially covered."))

        # Reject booleans, out-of-range numbers, and non-string reasons
        for bad in (
            '{"score": true, "reason": "bool must fail"}',
            '{"score": 1.5, "reason": "out of range"}',
            '{"score": -0.1, "reason": "negative"}',
            '{"score": 1.0, "reason": 123}',
        ):
            with self.assertRaises(ValueError):
                parse_judge_json(bad)

    def test_validate_completion_rejects_finish_reason_length_even_with_valid_json(self) -> None:
        truncated_payload = {
            "model": "test-model",
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": '{"score": 1.0, "reason": "Looks valid but truncated"}'},
                }
            ],
            "usage": {"completion_tokens": 500},
        }
        with self.assertRaises(TruncatedResponseError):
            validate_completion_response(truncated_payload, max_tokens=8192)

        capped_payload = {
            "model": "test-model",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": '{"score": 1.0, "reason": "Hit cap"}'},
                }
            ],
            "usage": {"completion_tokens": 8192},
        }
        with self.assertRaises(TruncatedResponseError):
            validate_completion_response(capped_payload, max_tokens=8192)

    def test_request_body_defaults_and_optional_thinking(self) -> None:
        p = build_rubric_prompt("When did X happen?", "On May 1.", "Must mention May 1")
        self.assertIn('Required keys and types: {"score": "number", "reason": "string"}', p)

        # Standard OpenAI-compatible default omits provider-specific thinking & response_format
        default_body = build_judge_request_body(
            model="gpt-4.1-mini", prompt=p, temperature=0.1, max_tokens=DEFAULT_JUDGE_MAX_TOKENS
        )
        self.assertEqual(default_body["max_tokens"], 8192)
        self.assertNotIn("thinking", default_body)
        self.assertNotIn("reasoning_effort", default_body)
        self.assertNotIn("response_format", default_body)

        # Reasoning model config passes thinking & reasoning_effort explicitly
        reasoning_body = build_judge_request_body(
            model="deepseek-v4.1-flash",
            prompt=p,
            temperature=0.1,
            max_tokens=8192,
            thinking="enabled",
            reasoning_effort="max",
        )
        self.assertEqual(reasoning_body["thinking"], {"type": "enabled"})
        self.assertEqual(reasoning_body["reasoning_effort"], "max")

    def test_rejudge_preserves_report_when_one_question_fails(self) -> None:
        rows = [
            {
                "query_id": "1_abstention_0",
                "category": "abstention",
                "query": "Q1",
                "answer": "A1",
                "gold_answers": [],
                "rubric": ["R1"],
                "score": 1.0,
            },
            {
                "query_id": "1_abstention_1",
                "category": "abstention",
                "query": "Q2",
                "answer": "A2",
                "gold_answers": [],
                "rubric": ["R2"],
                "score": 0.0,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            write_questions_jsonl_gz(run_dir / "questions.jsonl.gz", rows)

            def fake_grade(row, **_kwargs):
                if row["query_id"] == "1_abstention_1":
                    raise RuntimeError("upstream 524")
                return {
                    "score": 1.0,
                    "criteria": [{"score": 1.0, "reason": "ok"}],
                    "observed_models": ["deepseek-v4-1-flash-261017"],
                    "usage": {"calls": 1, "prompt_tokens": 10, "cached_tokens": 0, "completion_tokens": 5, "reasoning_tokens": 0},
                }

            with patch("ragflow_benchmark.rejudge.grade_beam_question", side_effect=fake_grade):
                report = rejudge_run(
                    run_dir,
                    model="deepseek-v4.1-flash",
                    base_url="https://example.invalid/v1",
                    api_key="dummy",
                    concurrency=2,
                )

            self.assertEqual(report["questions_planned"], 2)
            self.assertEqual(report["judge_model_requested"], "deepseek-v4.1-flash")
            self.assertEqual(report["judge_model"]["model_version"], "1017")
            self.assertEqual(report["judge_model"]["model_snapshot"], "deepseek-v4-1-flash-261017")
            self.assertEqual(report["questions_evaluated"], 1)
            self.assertEqual(report["questions_failed"], 1)
            self.assertEqual(report["errors"][0]["query_id"], "1_abstention_1")
            self.assertEqual(report["rejudged_mean"], 1.0)

    def test_rejudge_reads_archived_historical_run_without_modification(self) -> None:
        run_dir = repo_root() / "results/memory/beam/100k/20261221-ragflow-facts-7505466f7"
        archived_rows = load_questions_jsonl_gz(run_dir / "questions.jsonl.gz")
        observed_row: dict[str, object] = {}

        def fake_grade(row, **_kwargs):
            observed_row.update(row)
            return {
                "score": 0.5,
                "criteria": [{"score": 0.5, "reason": "partial"}],
                "observed_models": ["historical-judge"],
                "usage": {"calls": 1, "prompt_tokens": 1, "cached_tokens": 0, "completion_tokens": 1, "reasoning_tokens": 0},
            }

        with patch("ragflow_benchmark.rejudge.grade_beam_question", side_effect=fake_grade):
            report = rejudge_run(
                run_dir,
                model="archived-judge-model",
                base_url="https://example.invalid/v1",
                api_key="dummy",
                limit=1,
            )

        self.assertEqual(report["questions_planned"], 1)
        self.assertEqual(report["questions_evaluated"], 1)
        self.assertEqual(observed_row["query_id"], archived_rows[0]["query_id"])
        self.assertEqual(observed_row["answer"], archived_rows[0]["answer"])
        self.assertEqual(report["original_mean"], archived_rows[0]["score"])
        self.assertEqual(report["rejudged_mean"], 0.5)
        self.assertEqual(load_questions_jsonl_gz(run_dir / "questions.jsonl.gz"), archived_rows)


if __name__ == "__main__":
    unittest.main()
