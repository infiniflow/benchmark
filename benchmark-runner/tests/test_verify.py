import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ragflow_benchmark.config import LEGACY_PROFILE_REF, load_profile, normalize_profile_config
from ragflow_benchmark.metrics import load_questions_jsonl_gz, write_questions_jsonl_gz
from ragflow_benchmark.paths import repo_root
from ragflow_benchmark.verify import verify_all, verify_baselines, verify_run

OLD_RUN_ID = "20261221-ragflow-facts-7505466f7"
NEW_RUN_ID = "20261223-ragflow-facts-m3"
OLD_BASELINE_KEY = "memory/beam/100k/facts"
NEW_BASELINE_KEY = "memory/beam/100k/facts/minimax-m3"


class RepoVerificationTest(unittest.TestCase):
    def test_published_beam_versions_match_profile(self) -> None:
        root = repo_root()
        old_run = root / "results/memory/beam/100k" / OLD_RUN_ID
        manifest = json.loads((old_run / "manifest.json").read_text(encoding="utf-8"))
        profile, _ = load_profile(manifest["profile_ref"], root)
        for pipeline in (profile["pipeline"], manifest["pipeline"]):
            for role in ("extract", "consolidate"):
                self.assertEqual(pipeline["ingest"]["models"][role], "deepseek-ai/DeepSeek-V4.1-Flash-1214")
            for role in ("answer", "judge"):
                self.assertEqual(pipeline[role]["model"]["model_version"], "1017")

        new_run = root / "results/memory/beam/100k" / NEW_RUN_ID
        new_manifest = json.loads((new_run / "manifest.json").read_text(encoding="utf-8"))
        new_profile, _ = load_profile(new_manifest["profile_ref"], root)
        normalized = normalize_profile_config(new_profile)
        manifest_pipeline = json.loads(json.dumps(new_manifest["pipeline"]))
        for role in ("answer", "judge"):
            manifest_pipeline[role]["model"].pop("model_snapshot", None)
        for key in ("ingest", "retrieve", "answer", "judge"):
            self.assertEqual(manifest_pipeline[key], normalized[key])
        for role in ("extract", "consolidate", "embedding"):
            self.assertEqual(new_manifest["pipeline"]["ingest"]["models"][role], normalized["ingest"]["models"][role])
        self.assertEqual(new_manifest["pipeline"]["answer"]["params"]["thinking"], "adaptive")
        self.assertIsNone(new_manifest["pipeline"]["judge"]["params"]["thinking"])

    def test_public_beam_scores_and_links_match_both_baselines(self) -> None:
        root = repo_root()
        baselines = json.loads((root / "results/baselines.json").read_text(encoding="utf-8"))["baselines"]
        old_entry = baselines[OLD_BASELINE_KEY]
        self.assertEqual(old_entry["run_id"], OLD_RUN_ID)
        self.assertEqual(old_entry["run_path"], f"results/memory/beam/100k/{OLD_RUN_ID}")
        self.assertEqual(old_entry["ragflow_commit"], "7505466f705b77d18ec2488adee1dd67ae1ae059")
        self.assertEqual(old_entry["ragflow_version"], "v1.0.0-559-g7505466f7")
        self.assertEqual(old_entry["merged_pr"], 23658)
        self.assertEqual(old_entry["main_merge_commit"], "e33e5bb4b149ebd2b8d4a9e8a6bbae6369d74207")
        self.assertEqual(old_entry["evaluator_commit"], "7ac44ddfbbcafffab39af736cc91b40be33dc17c")
        new_entry = baselines[NEW_BASELINE_KEY]
        self.assertEqual(new_entry["run_id"], NEW_RUN_ID)
        self.assertEqual(new_entry["run_path"], f"results/memory/beam/100k/{NEW_RUN_ID}")
        self.assertEqual(new_entry["ragflow_commit"], "35b5d449491f30740ad620858c994dc0aa645d06")
        self.assertEqual(new_entry["ragflow_version"], "v1.1.0-341-g35b5d4494")
        self.assertIsNone(new_entry["merged_pr"])
        self.assertIsNone(new_entry["main_merge_commit"])
        self.assertEqual(new_entry["evaluator_commit"], "7ac44ddfbbcafffab39af736cc91b40be33dc17c")

        entries = [old_entry, new_entry]
        guide = root / "results/memory/beam/README.md"
        for name in ("README.md", "README_zh.md"):
            page = root / name
            content = page.read_text(encoding="utf-8")
            run_card_links = re.findall(r"\]\((results/memory/beam/100k/[^)]+/README\.md)\)", content)
            self.assertEqual(sorted(run_card_links), sorted(entry["run_path"] + "/README.md" for entry in entries))
            for entry in entries:
                summary = json.loads((root / entry["run_path"] / "summary.json").read_text(encoding="utf-8"))
                percent = f"{summary['primary_metric']['value'] * 100:.2f}%"
                rows = [
                    line for line in content.splitlines()
                    if entry["run_path"] + "/README.md" in line
                ]
                self.assertEqual(len(rows), 1, f"{page}: expected exactly one score link for {entry['run_id']}")
                self.assertIn(percent, rows[0])

        guide_content = guide.read_text(encoding="utf-8")
        run_table_rows = [
            line for line in guide_content.splitlines()
            if line.startswith("|") and "](100k/" in line and line.endswith("README.md) |")
        ]
        self.assertEqual(len(run_table_rows), 2)
        for entry in entries:
            summary = json.loads((root / entry["run_path"] / "summary.json").read_text(encoding="utf-8"))
            percent = f"{summary['primary_metric']['value'] * 100:.2f}%"
            run_dir_name = Path(entry["run_path"]).name
            rows = [
                line for line in run_table_rows
                if f"](100k/{run_dir_name}/README.md)" in line
            ]
            self.assertEqual(len(rows), 1)
            self.assertIn(percent, rows[0])
            card = root / entry["run_path"] / "README.md"
            card_content = card.read_text(encoding="utf-8")
            card_rows = [
                line for line in card_content.splitlines()
                if line.startswith("|") and "](100k/" in line
            ]
            self.assertEqual(card_rows, [])
            self.assertIn(f"**{percent}**", card_content)
            for category, stats in summary["breakdowns"]["by_category"].items():
                rows = [
                    line for line in card_content.splitlines()
                    if line.startswith("|") and f"`{category}`" in line
                ]
                self.assertEqual(len(rows), 1, f"{card}: expected one row for {category}")
                scores = re.findall(r"\d+\.\d+%", rows[0])
                self.assertEqual(scores[:1], [f"{stats['mean'] * 100:.2f}%"], f"{card}: {category}")
            assert (root / entry["run_path"] / "README.md").is_file()
            assert (root / entry["run_path"] / "manifest.json").is_file()
            assert (root / entry["run_path"] / "summary.json").is_file()
            assert (root / entry["run_path"] / "questions.jsonl.gz").is_file()

    def test_repo_verifies_cleanly_offline_without_tiktoken_network(self) -> None:
        root = repo_root()
        with patch("tiktoken.get_encoding", side_effect=OSError("offline network disabled")):
            errors = verify_all(root, include_sanitize=True)
        self.assertEqual(errors, [], f"Verification errors: {errors}")

    def test_verify_run_supports_local_scratch_output_dir_outside_results(self) -> None:
        root = repo_root()
        src = root / "results/memory/beam/100k" / OLD_RUN_ID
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

    def test_verify_new_profile_detects_manifest_archive_and_summary_tampering(self) -> None:
        root = repo_root()
        src = root / "results/memory/beam/100k" / NEW_RUN_ID
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "beam-m3"
            shutil.copytree(src, dst)
            self.assertEqual(verify_run(dst, root), [])

            manifest_path = dst / "manifest.json"
            original_manifest = manifest_path.read_text(encoding="utf-8")
            manifest = json.loads(original_manifest)
            manifest["pipeline"]["retrieve"]["overrides"]["raw_quota"] = 4
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            errors = verify_run(dst, root)
            self.assertTrue(
                any("manifest pipeline does not match normalized profile" in error for error in errors),
                errors,
            )
            self.assertTrue(any("pipeline.retrieve.overrides.raw_quota" in error for error in errors), errors)

            manifest["pipeline"]["retrieve"]["overrides"]["raw_quota"] = 6
            manifest["profile_ref"] = "profiles/ragflow/memory/beam-100k-retrieve-m3-v1.yaml"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(verify_run(dst, root), [])

            manifest["profile_ref"] = LEGACY_PROFILE_REF
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            errors = verify_run(dst, root)
            self.assertTrue(any("legacy profile_ref" in error for error in errors), errors)
            manifest["profile_ref"] = "profiles/ragflow/memory/beam-100k-retrieve-m3-v1.yaml"

            manifest["pipeline"]["answer"]["model"]["model_snapshot"] = "other-model"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            errors = verify_run(dst, root)
            self.assertTrue(
                any(
                    "model_snapshot" in error and "conflicts with canonical_model" in error
                    for error in errors
                ),
                errors,
            )
            manifest["pipeline"]["answer"]["model"]["model_snapshot"] = "MiniMax-M3"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(verify_run(dst, root), [])

            questions_path = dst / "questions.jsonl.gz"
            rows = load_questions_jsonl_gz(questions_path)
            rows[0]["answer"] = rows[0]["answer"] + " tampered"
            write_questions_jsonl_gz(questions_path, rows)
            errors = verify_run(dst, root)
            self.assertTrue(any("questions.jsonl.gz SHA-256 mismatch" in error for error in errors), errors)

            shutil.copy2(src / "questions.jsonl.gz", questions_path)
            summary_path = dst / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["primary_metric"]["value"] = 0.99
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            errors = verify_run(dst, root)
            self.assertTrue(any("primary_metric.value" in error for error in errors), errors)

    def test_verify_baselines_checks_nullable_provenance_against_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_id = "20261223-provenance-test"
            run_dir = root / "results/memory/beam/100k" / run_id
            run_dir.mkdir(parents=True)
            manifest = {
                "run_id": run_id,
                "track": "memory",
                "dataset": "beam",
                "split": "100k",
                "system": "ragflow",
                "mode": "facts",
                "status": "complete",
                "publish_to_leaderboard": True,
                "code_baselines": {
                    "ragflow": {
                        "commit": "a" * 40,
                        "version": "v1.1.0-1-gaaaaaaaa",
                        "merged_pr": None,
                        "main_merge_commit": None,
                    },
                    "evaluator": {"commit": "b" * 40},
                },
            }
            (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            baseline_entry = {
                "run_id": run_id,
                "run_path": f"results/memory/beam/100k/{run_id}",
                "system": "ragflow",
                "mode": "facts",
                "ragflow_commit": "a" * 40,
                "ragflow_version": "v1.1.0-1-gaaaaaaaa",
                "merged_pr": None,
                "main_merge_commit": None,
                "evaluator_commit": "b" * 40,
            }
            baselines_path = root / "results/baselines.json"
            baselines_path.write_text(
                json.dumps({"schema_version": 1, "baselines": {"memory/beam/100k/facts/test": baseline_entry}}),
                encoding="utf-8",
            )
            self.assertEqual(verify_baselines(root), [])

            manifest["code_baselines"]["ragflow"]["merged_pr"] = 24150
            manifest["code_baselines"]["ragflow"]["main_merge_commit"] = "c" * 40
            (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            errors = verify_baselines(root)
            self.assertTrue(any("merged_pr mismatch" in error for error in errors), errors)
            self.assertTrue(any("main_merge_commit mismatch" in error for error in errors), errors)


if __name__ == "__main__":
    unittest.main()
