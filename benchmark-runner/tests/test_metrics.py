import tempfile
import unittest
from pathlib import Path

from ragflow_benchmark.metrics import (
    canonical_questions_sha256,
    load_questions_jsonl_gz,
    percentile,
    prompt_sha256,
    recompute_beam_metrics,
    write_questions_jsonl_gz,
)


class MetricsTest(unittest.TestCase):
    def test_prompt_sha256_strips_whitespace(self) -> None:
        self.assertEqual(prompt_sha256("hello\n"), prompt_sha256("  hello \n\n"))

    def test_canonical_questions_sha256_order_invariant(self) -> None:
        a = {"query_id": "2_a_0", "query": "Q2", "gold_answers": ["A2"], "rubric": ["R2"]}
        b = {"query_id": "1_a_0", "query": "Q1", "gold_answers": ["A1"], "rubric": ["R1"]}
        self.assertEqual(canonical_questions_sha256([a, b]), canonical_questions_sha256([b, a]))

    def test_recompute_beam_metrics_and_grid_detection(self) -> None:
        rows = [
            {
                "query_id": "1_abstention_0",
                "category": "abstention",
                "score": 1.0,
                "rubric": ["r1"],
                "grading": {"criteria": [{"score": 1.0, "reason": "ok"}]},
            },
            {
                "query_id": "1_event_ordering_0",
                "category": "event_ordering",
                "score": 0.75,
                "rubric": ["r1", "r2"],
                "grading": {"criteria": [{"score": 1.0, "reason": "ok"}, {"score": 0.5, "reason": "partial"}]},
            },
            {
                "query_id": "1_event_ordering_1",
                "category": "event_ordering",
                "score": 0.0,
                "rubric": ["r1"],
                "grading": {"criteria": [{"score": 0.0, "reason": "miss"}]},
            },
        ]
        res = recompute_beam_metrics(rows)
        self.assertEqual(res["total"], 3)
        self.assertAlmostEqual(res["rubric_mean"], (1.0 + 0.75 + 0.0) / 3)
        self.assertEqual(res["fully_correct"], 1)
        self.assertEqual(res["at_least_half"], 2)
        self.assertEqual(res["zero"], 1)
        self.assertEqual(res["non_grid_ids"], [])
        self.assertEqual(res["criteria_mismatches"], [])

        # Non-discrete score (e.g. legacy Kendall-tau value) is flagged
        bad_row = {
            "query_id": "6_event_ordering_0",
            "category": "event_ordering",
            "score": 0.6732050807568877,
            "rubric": ["a", "b", "c", "d", "e", "f"],
        }
        bad_res = recompute_beam_metrics([bad_row])
        self.assertEqual(bad_res["non_grid_ids"], ["6_event_ordering_0"])

    def test_deterministic_jsonl_gz_roundtrip(self) -> None:
        rows = [{"query_id": "1", "score": 0.5, "text": "中文测试"}]
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.jsonl.gz"
            p2 = Path(tmp) / "b.jsonl.gz"
            write_questions_jsonl_gz(p1, rows)
            write_questions_jsonl_gz(p2, rows)
            self.assertEqual(p1.read_bytes(), p2.read_bytes())
            self.assertEqual(load_questions_jsonl_gz(p1), rows)

    def test_percentile(self) -> None:
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0], 50), 25.0)
        self.assertIsNone(percentile([], 50))


if __name__ == "__main__":
    unittest.main()
