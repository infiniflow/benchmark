import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ragflow_benchmark.cli import build_parser
from ragflow_benchmark.config import (
    load_dotenv_files,
    load_profile,
    resolve_rejudge_config,
    resolve_run_beam_config,
)
from ragflow_benchmark.paths import repo_root


class ConfigTest(unittest.TestCase):
    def test_profile_extends_deep_merge_and_cycle_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = root / "benchmark-runner" / "profiles"
            pdir.mkdir(parents=True)
            (root / "benchmark-runner" / "benchmarks.json").write_text("{}", encoding="utf-8")
            (pdir / "base.yaml").write_text(
                "pipeline:\n"
                "  retrieve:\n"
                "    top_n: 60\n"
                "    similarity_threshold: 0.2\n"
                "  answer:\n"
                "    params:\n"
                "      thinking: enabled\n"
                "      temperature: 0.0\n",
                encoding="utf-8",
            )
            (pdir / "ablation.yaml").write_text(
                "extends: ./base.yaml\n"
                "pipeline:\n"
                "  retrieve:\n"
                "    top_n: 40\n"
                "  answer:\n"
                "    params:\n"
                "      thinking: null\n",
                encoding="utf-8",
            )
            merged, ref = load_profile(pdir / "ablation.yaml", root)
            self.assertEqual(ref, "profiles/ablation.yaml")
            self.assertEqual(merged["pipeline"]["retrieve"]["top_n"], 40)
            self.assertEqual(merged["pipeline"]["retrieve"]["similarity_threshold"], 0.2)
            self.assertIsNone(merged["pipeline"]["answer"]["params"]["thinking"])
            self.assertEqual(merged["pipeline"]["answer"]["params"]["temperature"], 0.0)

            # Cycle detection
            (pdir / "cyc_a.yaml").write_text("extends: ./cyc_b.yaml\n", encoding="utf-8")
            (pdir / "cyc_b.yaml").write_text("extends: ./cyc_a.yaml\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_profile(pdir / "cyc_a.yaml", root)

    def test_precedence_cli_over_profile_over_defaults(self) -> None:
        root = repo_root()
        parser = build_parser()

        # 1. With published profile: picks up DeepSeek thinking=enabled, effort=max, top_n=60
        args_prof = parser.parse_args(
            ["run-beam", "--profile", "profiles/ragflow/memory/beam-100k-facts.yaml"]
        )
        cfg = resolve_run_beam_config(args_prof, root)
        self.assertEqual(cfg["answer_model"], "deepseek-ai/DeepSeek-V4.1-Flash")
        self.assertEqual(cfg["answer_thinking"], "enabled")
        self.assertEqual(cfg["answer_reasoning_effort"], "max")
        self.assertEqual(cfg["judge_max_tokens"], 8192)
        self.assertEqual(cfg["top_n"], 60)
        self.assertEqual(cfg["similarity_threshold"], 0.2)
        self.assertEqual(cfg["keywords_similarity_weight"], 0.7)
        self.assertTrue(cfg["answer_stream"])

        # 2. CLI overrides profile cleanly (including `omit` clearing profile's thinking/effort)
        args_override = parser.parse_args(
            [
                "run-beam",
                "--profile",
                "profiles/ragflow/memory/beam-100k-facts.yaml",
                "--answer-model",
                "gpt-4.1-mini",
                "--answer-thinking",
                "omit",
                "--answer-reasoning-effort",
                "omit",
                "--top-n",
                "40",
                "--no-stream",
            ]
        )
        cfg2 = resolve_run_beam_config(args_override, root)
        self.assertEqual(cfg2["answer_model"], "gpt-4.1-mini")
        self.assertIsNone(cfg2["answer_thinking"])
        self.assertIsNone(cfg2["answer_reasoning_effort"])
        self.assertEqual(cfg2["top_n"], 40)
        self.assertFalse(cfg2["answer_stream"])

        # 3. Without profile: safe universal defaults (no provider-specific thinking)
        args_plain = parser.parse_args(["rejudge", "--run", "x", "--judge-model", "gpt-4.1-mini"])
        rcfg = resolve_rejudge_config(args_plain, root)
        self.assertEqual(rcfg["model"], "gpt-4.1-mini")
        self.assertEqual(rcfg["max_tokens"], 8192)
        self.assertIsNone(rcfg["thinking"])
        self.assertIsNone(rcfg["reasoning_effort"])

        # 4. Rejudge with profile: loads profile judge config
        args_rprof = parser.parse_args(
            ["rejudge", "--run", "x", "--profile", "profiles/ragflow/memory/beam-100k-facts.yaml"]
        )
        rcfg2 = resolve_rejudge_config(args_rprof, root)
        self.assertEqual(rcfg2["model"], "deepseek-ai/DeepSeek-V4.1-Flash")
        self.assertEqual(rcfg2["thinking"], "enabled")
        self.assertEqual(rcfg2["reasoning_effort"], "max")

    def test_cross_provider_api_key_is_never_leaked_to_different_judge_url(self) -> None:
        root = repo_root()
        parser = build_parser()

        # Different judge URL without JUDGE_API_KEY -> MUST NOT reuse ANSWER_API_KEY
        args_diff = parser.parse_args(
            [
                "run-beam",
                "--answer-model",
                "m1",
                "--answer-base-url",
                "https://provider-a.example/v1",
                "--answer-api-key",
                "secret-a",
                "--judge-base-url",
                "https://provider-b.example/v1",
            ]
        )
        with patch.dict(os.environ, {}, clear=True):
            cfg_diff = resolve_run_beam_config(args_diff, root)
        self.assertEqual(cfg_diff["answer_api_key"], "secret-a")
        self.assertEqual(cfg_diff["judge_api_key"], "")

        # Same base URL (or omitted judge URL) -> safe to reuse ANSWER_API_KEY
        args_same = parser.parse_args(
            [
                "run-beam",
                "--answer-model",
                "m1",
                "--answer-base-url",
                "https://provider-a.example/v1/",
                "--answer-api-key",
                "secret-a",
                "--judge-base-url",
                "https://provider-a.example/v1",
            ]
        )
        with patch.dict(os.environ, {}, clear=True):
            cfg_same = resolve_run_beam_config(args_same, root)
        self.assertEqual(cfg_same["judge_api_key"], "secret-a")

    def test_dotenv_loader_does_not_clobber_existing_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "benchmark-runner").mkdir()
            (root / "benchmark-runner" / "benchmarks.json").write_text("{}", encoding="utf-8")
            (root / "benchmark-runner" / ".env").write_text(
                "# comment\n"
                "export TEST_BENCH_A='from_file'\n"
                "TEST_BENCH_B=\"already_set_should_win\"\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"TEST_BENCH_B": "from_env"}, clear=False):
                os.environ.pop("TEST_BENCH_A", None)
                load_dotenv_files(root)
                self.assertEqual(os.environ.get("TEST_BENCH_A"), "from_file")
                self.assertEqual(os.environ.get("TEST_BENCH_B"), "from_env")
                os.environ.pop("TEST_BENCH_A", None)


if __name__ == "__main__":
    unittest.main()
