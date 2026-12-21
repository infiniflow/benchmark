import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ragflow_benchmark.config import load_profile
from ragflow_benchmark.paths import repo_root
from ragflow_benchmark.verify import verify_all, verify_run


class RepoVerificationTest(unittest.TestCase):
    def test_published_beam_versions_match_profile(self) -> None:
        root = repo_root()
        run = root / "results/memory/beam/100k/20261221-ragflow-facts-7505466f7"
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        profile, _ = load_profile(manifest["profile_ref"], root)
        for pipeline in (profile["pipeline"], manifest["pipeline"]):
            for role in ("extract", "consolidate"):
                self.assertEqual(pipeline["ingest"]["models"][role], "deepseek-ai/DeepSeek-V4.1-Flash-1214")
            for role in ("answer", "judge"):
                self.assertEqual(pipeline[role]["model"]["model_version"], "1017")

    def test_public_beam_scores_match_current_baseline(self) -> None:
        root = repo_root()
        baselines = json.loads((root / "results/baselines.json").read_text(encoding="utf-8"))
        entry = baselines["baselines"]["memory/beam/100k/facts"]
        run = root / entry["run_path"]
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        overall = summary["primary_metric"]["value"]

        def check_score(page: Path, label: str, expected: float) -> None:
            rows = [line for line in page.read_text(encoding="utf-8").splitlines()
                    if line.startswith("|") and label in line]
            self.assertEqual(len(rows), 1, f"{page}: expected one table row for {label}")
            # The first percentage is RAGFlow's score, before any external references.
            scores = re.findall(r"\d+(?:\.\d+)?%", rows[0])
            self.assertEqual(scores[:1], [f"{expected * 100:.2f}%"], f"{page}: {label}")

        for name in ("README.md", "README_zh.md"):
            check_score(root / name, f"]({entry['run_path']}/README.md)", overall)
        guide = run.parent.parent / "README.md"
        card = run / "README.md"
        check_score(guide, f"]({run.parent.name}/{run.name}/README.md)", overall)
        check_score(guide, "**Overall (", overall)
        check_score(card, "**Rubric Mean**", overall)
        check_score(card, "**Overall**", overall)
        for category, stats in summary["breakdowns"]["by_category"].items():
            for page in (guide, card):
                check_score(page, f"`{category}`", stats["mean"])

    def test_repo_verifies_cleanly_offline_without_tiktoken_network(self) -> None:
        root = repo_root()
        with patch("tiktoken.get_encoding", side_effect=OSError("offline network disabled")):
            errors = verify_all(root, include_sanitize=True)
        self.assertEqual(errors, [], f"Verification errors: {errors}")

    def test_verify_run_supports_local_scratch_output_dir_outside_results(self) -> None:
        root = repo_root()
        src = root / "results/memory/beam/100k/20261221-ragflow-facts-7505466f7"
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "beam-smoke"
            shutil.copytree(src, dst)
            self.assertEqual(verify_run(dst, root), [])
            path = dst / "manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["pipeline"]["judge"]["model"]["model_version"] = "1214"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            errors = verify_run(dst, root)
            self.assertTrue(any("judge model_version 1214 conflicts" in error for error in errors), errors)


if __name__ == "__main__":
    unittest.main()
