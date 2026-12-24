import tempfile
import unittest
from pathlib import Path

from ragflow_benchmark.metrics import write_questions_jsonl_gz
from ragflow_benchmark.sanitize import scan_public_json_text, scan_repo


class SanitizeTest(unittest.TestCase):
    def test_detects_home_paths_secrets_and_loopback_in_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "results").mkdir()
            (root / "results" / "bad.json").write_text(
                '{"path": "/home/alice/work", "url": "http://127.0.0.1:9380", '
                '"db": "ragflow_beam40_20261221", "key": "sk-abcdefghij12345678901234"}',
                encoding="utf-8",
            )
            findings = scan_repo(root)
            rules = {f.rule for f in findings}
            self.assertIn("unix_home_path", rules)
            self.assertIn("loopback_ip", rules)
            self.assertIn("internal_db_name", rules)
            self.assertIn("openai_like_key", rules)

    def test_allows_loopback_in_natural_language_question_text_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "results").mkdir()
            rows = [
                {
                    "query_id": "1_coding_0",
                    "query": "Did I bind my local dev server to 127.0.0.1:3000?",
                    "answer": "Yes, on 127.0.0.1:3000.",
                    "gold_answers": ["127.0.0.1:3000"],
                    "rubric": ["Mentions 127.0.0.1:3000"],
                    "score": 1.0,
                    "grading": {"criteria": [{"score": 1.0, "reason": "Mentions 127.0.0.1:3000"}]},
                    "trace_ref": "trace-001.json",
                }
            ]
            write_questions_jsonl_gz(root / "results" / "questions.jsonl.gz", rows)
            self.assertEqual(scan_repo(root), [])

            # But loopback inside metadata fields IS caught
            rows[0]["endpoint"] = "http://127.0.0.1:19682/api"
            write_questions_jsonl_gz(root / "results" / "questions.jsonl.gz", rows)
            rules = {f.rule for f in scan_repo(root)}
            self.assertIn("loopback_ip", rules)

    def test_detects_ragflow_memory_ids_and_internal_endpoints_in_generated_json(self) -> None:
        memory_id = "0123456789abcdef" * 2
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "results").mkdir()
            rows = [
                {
                    "query_id": "1_coding_0",
                    "query": "Q",
                    "answer": f"Found in memory {memory_id}.",
                    "gold_answers": [],
                    "rubric": ["R"],
                    "score": 1.0,
                    "metadata": {"memory_id": memory_id},
                }
            ]
            write_questions_jsonl_gz(root / "results" / "questions.jsonl.gz", rows)
            findings = scan_repo(root)
            self.assertTrue(any(f.rule == "ragflow_memory_id" for f in findings), findings)

            self.assertEqual(scan_public_json_text('{"ok": true}', "manifest.json"), [])
            generated_findings = scan_public_json_text(
                '{"note": "see http://127.0.0.1:9380 and ' + memory_id + '"}',
                "manifest.json",
            )
            self.assertEqual(
                {finding.rule for finding in generated_findings},
                {"loopback_ip", "ragflow_memory_id"},
            )


if __name__ == "__main__":
    unittest.main()
