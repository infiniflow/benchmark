import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ragflow_benchmark.cli import build_parser
from ragflow_benchmark.config import (
    DEFAULT_PROFILE_REF,
    LEGACY_PROFILE_REF,
    load_dotenv_files,
    load_profile,
    normalize_profile_config,
    resolve_rejudge_config,
    resolve_run_beam_config,
    validate_retrieve_overrides,
    validate_retrieve_types,
    validate_server_requirements,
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

    def test_default_profile_and_cli_precedence(self) -> None:
        root = repo_root()
        parser = build_parser()

        # 1. Default profile: unified Retrieve + MiniMax M3 role parameters.
        args_default = parser.parse_args(["run-beam"])
        cfg = resolve_run_beam_config(args_default, root)
        self.assertEqual(cfg["profile_ref"], DEFAULT_PROFILE_REF)
        self.assertEqual(cfg["retrieve_endpoint"], "POST /api/v1/memories/{id}/retrieve")
        self.assertEqual(cfg["retrieve_overrides"], {"fusion": "rrf", "raw_quota": 6, "overview_quota": 8})
        self.assertIsNone(cfg["retrieve_types"])
        self.assertEqual(cfg["top_n"], 60)
        self.assertEqual(cfg["max_tokens"], 0)
        self.assertEqual(cfg["raw_agent_chars"], 0)
        self.assertEqual(cfg["similarity_threshold"], 0.2)
        self.assertEqual(cfg["keywords_similarity_weight"], 0.7)
        self.assertEqual(cfg["ingest_temperature"], 0.1)
        self.assertEqual(
            cfg["server_requirements"],
            {
                "RAGFLOW_MEMORY_GRAPH_WRITE_LINKS": True,
                "RAGFLOW_MEMORY_INGEST_WRITE_TOPICS": True,
                "RAGFLOW_MEMORY_INGEST_WRITE_TRANSCRIPT": True,
            },
        )
        self.assertEqual(cfg["profile_ingest_models"]["extract"], "MiniMax-M3")
        self.assertEqual(cfg["profile_ingest_models"]["consolidate"], "MiniMax-M3")
        self.assertEqual(cfg["profile_ingest_models"]["embedding"], "Alibaba/text-embedding-v4")
        self.assertEqual(cfg["profile_rerank_model"], "Qwen/Qwen3-Reranker")
        self.assertIsNone(cfg["profile_decision_model"])
        self.assertEqual(cfg["answer_model"], "MiniMax-M3")
        self.assertEqual(cfg["answer_temperature"], 0.0)
        self.assertEqual(cfg["answer_thinking"], "adaptive")
        self.assertEqual(cfg["answer_reasoning_effort"], "max")
        self.assertTrue(cfg["answer_stream"])
        self.assertIsNone(cfg["answer_max_tokens"])
        self.assertEqual(cfg["judge_model"], "MiniMax-M3")
        self.assertEqual(cfg["judge_temperature"], 0.1)
        self.assertIsNone(cfg["judge_thinking"])
        self.assertEqual(cfg["judge_reasoning_effort"], "max")
        self.assertEqual(cfg["judge_max_tokens"], 8192)

        # 2. CLI overrides profile cleanly (including omit and explicit zeros).
        args_override = parser.parse_args(
            [
                "run-beam",
                "--profile",
                DEFAULT_PROFILE_REF,
                "--answer-model",
                "gpt-4.1-mini",
                "--answer-thinking",
                "omit",
                "--answer-reasoning-effort",
                "omit",
                "--top-n",
                "40",
                "--raw-agent-chars",
                "0",
                "--max-tokens",
                "0",
                "--no-stream",
                "--retrieve-overrides",
                json.dumps({"raw_quota": 0, "overview_quota": 0}),
            ]
        )
        cfg2 = resolve_run_beam_config(args_override, root)
        self.assertEqual(cfg2["answer_model"], "gpt-4.1-mini")
        self.assertIsNone(cfg2["answer_thinking"])
        self.assertIsNone(cfg2["answer_reasoning_effort"])
        self.assertEqual(cfg2["top_n"], 40)
        self.assertEqual(cfg2["raw_agent_chars"], 0)
        self.assertEqual(cfg2["max_tokens"], 0)
        self.assertEqual(cfg2["retrieve_overrides"], {"overview_quota": 0, "raw_quota": 0})
        self.assertFalse(cfg2["answer_stream"])

        # 3. Explicit zero values in profile are preserved, not dropped as falsy.
        profile_data, _ = load_profile(DEFAULT_PROFILE_REF, root)
        normalized = normalize_profile_config(profile_data)
        self.assertEqual(normalized["ingest"]["batch_chars"], 0)
        self.assertEqual(normalized["retrieve"]["raw_agent_char_limit"], 0)
        self.assertEqual(normalized["answer"]["params"]["temperature"], 0.0)
        self.assertIsNone(normalized["retrieve"]["context_token_limit"])

        # 4. Legacy profile is rejected online with the pinned Git guide message.
        for legacy_args in (
            parser.parse_args(["run-beam", "--profile", LEGACY_PROFILE_REF]),
            parser.parse_args(
                ["run-beam", "--profile", LEGACY_PROFILE_REF, "--judge-model", "m"]
            ),
        ):
            with self.assertRaises(ValueError) as ctx:
                resolve_run_beam_config(legacy_args, root)
            message = str(ctx.exception)
            self.assertIn("be2e417ef4d05ee01621e594f3c5ad937928b742", message)
            self.assertIn(DEFAULT_PROFILE_REF, message)

        # 5. CLI reports the legacy-profile error with exit code 2.
        legacy_cli = parser.parse_args(["run-beam", "--profile", LEGACY_PROFILE_REF])
        with patch("sys.stderr", new_callable=io.StringIO) as err:
            self.assertEqual(legacy_cli.func(legacy_cli), 2)
        self.assertIn("pinned Git guide", err.getvalue())

        # 6. Rejudge keeps historical profile semantics and supports the new profile.
        args_rlegacy = parser.parse_args(
            ["rejudge", "--run", "x", "--profile", LEGACY_PROFILE_REF]
        )
        legacy_rcfg = resolve_rejudge_config(args_rlegacy, root)
        self.assertEqual(legacy_rcfg["model"], "deepseek-ai/DeepSeek-V4.1-Flash")
        self.assertEqual(legacy_rcfg["thinking"], "enabled")
        self.assertEqual(legacy_rcfg["reasoning_effort"], "max")

        args_rnew = parser.parse_args(
            ["rejudge", "--run", "x", "--profile", DEFAULT_PROFILE_REF]
        )
        new_rcfg = resolve_rejudge_config(args_rnew, root)
        self.assertEqual(new_rcfg["model"], "MiniMax-M3")
        self.assertIsNone(new_rcfg["thinking"])
        self.assertEqual(new_rcfg["reasoning_effort"], "max")
        self.assertEqual(new_rcfg["max_tokens"], 8192)

        # 7. Generic rejudge defaults are unchanged when no profile is supplied.
        args_plain = parser.parse_args(["rejudge", "--run", "x", "--judge-model", "gpt-4.1-mini"])
        rcfg = resolve_rejudge_config(args_plain, root)
        self.assertEqual(rcfg["model"], "gpt-4.1-mini")
        self.assertEqual(rcfg["max_tokens"], 8192)
        self.assertIsNone(rcfg["thinking"])
        self.assertIsNone(rcfg["reasoning_effort"])

    def test_retrieve_override_and_type_validation(self) -> None:
        valid = validate_retrieve_overrides(
            {
                "arms": " 8 ",
                "boosts": "0.5",
                "fusion": "RRF",
                "superseded_last": "OFF",
                "topic_quota": 0,
                "overview_quota": 8,
                "entity_quota": 0,
                "raw_quota": 0,
                "observation_quota": 0.0,
                "evidence_floor": 1.0,
            }
        )
        self.assertEqual(valid["arms"], "8")
        self.assertEqual(valid["fusion"], "rrf")
        self.assertEqual(valid["superseded_last"], "off")
        self.assertEqual(valid["raw_quota"], 0)
        self.assertEqual(valid["observation_quota"], 0.0)
        self.assertIsNone(validate_retrieve_overrides(None))
        self.assertEqual(validate_retrieve_types(["memory_facts", "observation", "memory_facts"]), ["memory_facts", "observation"])
        self.assertIsNone(validate_retrieve_types(None))
        self.assertIsNone(validate_retrieve_types([]))
        self.assertEqual(
            validate_server_requirements(
                {
                    "RAGFLOW_MEMORY_INGEST_WRITE_TOPICS": True,
                    "RAGFLOW_MEMORY_INGEST_WRITE_TRANSCRIPT": True,
                    "RAGFLOW_MEMORY_GRAPH_WRITE_LINKS": True,
                }
            ),
            {
                "RAGFLOW_MEMORY_GRAPH_WRITE_LINKS": True,
                "RAGFLOW_MEMORY_INGEST_WRITE_TOPICS": True,
                "RAGFLOW_MEMORY_INGEST_WRITE_TRANSCRIPT": True,
            },
        )

        bad_overrides = [
            [],
            {"unknown": 1},
            {"arms": ""},
            {"arms": 8},
            {"fusion": "nested"},
            {"fusion": {"type": "rrf"}},
            {"superseded_last": "maybe"},
            {"raw_quota": True},
            {"raw_quota": -1},
            {"raw_quota": 1.5},
            {"observation_quota": 1.2},
            {"evidence_floor": -0.1},
            {"evidence_floor": "0.5"},
        ]
        for bad in bad_overrides:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_retrieve_overrides(bad)

        for bad_types in ("memory_facts", [1], ["unknown_type"], {"memory_facts": True}):
            with self.subTest(bad_types=bad_types), self.assertRaises(ValueError):
                validate_retrieve_types(bad_types)

        for bad_requirements in (
            None,
            [],
            {},
            {"RAGFLOW_MEMORY_INGEST_WRITE_TOPICS": True},
            {
                "RAGFLOW_MEMORY_INGEST_WRITE_TOPICS": False,
                "RAGFLOW_MEMORY_INGEST_WRITE_TRANSCRIPT": True,
                "RAGFLOW_MEMORY_GRAPH_WRITE_LINKS": True,
            },
            {
                "RAGFLOW_MEMORY_INGEST_WRITE_TOPICS": True,
                "RAGFLOW_MEMORY_INGEST_WRITE_TRANSCRIPT": True,
                "RAGFLOW_MEMORY_GRAPH_WRITE_LINKS": True,
                "RAGFLOW_MEMORY_EXTRA": True,
            },
            {
                "memory.ingest.write_topics": True,
                "memory.ingest.write_transcript": True,
                "memory.graph.write_links": True,
            },
        ):
            with self.subTest(bad_requirements=bad_requirements), self.assertRaises(ValueError):
                validate_server_requirements(bad_requirements)

    def test_invalid_profile_and_cli_options_are_rejected(self) -> None:
        root = repo_root()
        parser = build_parser()

        for flag, value in (
            ("--retrieve-overrides", "not-json"),
            ("--retrieve-overrides", '{"fusion": {"type": "rrf"}}'),
            ("--retrieve-overrides", '{"raw_quota": -1}'),
            ("--retrieve-overrides", '{"raw_quota": true}'),
            ("--top-n", "0"),
            ("--raw-agent-chars", "-1"),
            ("--max-tokens", "-1"),
        ):
            with self.subTest(flag=flag, value=value):
                args = parser.parse_args(["run-beam", flag, value])
                with self.assertRaises(ValueError):
                    resolve_run_beam_config(args, root)

        with patch("sys.stderr", new_callable=io.StringIO):
            with self.assertRaises(SystemExit) as ctx:
                parser.parse_args(["run-beam", "--extra-query-params", "{}"])
        self.assertEqual(ctx.exception.code, 2)

        base_profile, _ = load_profile(DEFAULT_PROFILE_REF, root)
        mutations = []

        def mutated(mutator):
            import copy

            data = copy.deepcopy(base_profile)
            mutator(data)
            mutations.append(data)

        mutated(lambda d: d["pipeline"]["ingest"].__setitem__("temperature", 0.2))
        mutated(lambda d: d["pipeline"]["ingest"]["server_requirements"].__setitem__("RAGFLOW_MEMORY_INGEST_WRITE_TOPICS", False))
        mutated(lambda d: d["pipeline"]["ingest"]["server_requirements"].pop("RAGFLOW_MEMORY_GRAPH_WRITE_LINKS"))
        mutated(lambda d: d["pipeline"]["retrieve"].__setitem__("endpoint", "GET /api/v1/memories/{id}/facts"))
        mutated(lambda d: d["pipeline"]["retrieve"].__setitem__("extra", {"top_n": 1}))
        mutated(lambda d: d["pipeline"]["retrieve"].__setitem__("extra", {}))
        mutated(lambda d: d["pipeline"]["retrieve"]["overrides"].__setitem__("unknown", 1))
        mutated(lambda d: d["pipeline"]["retrieve"].__setitem__("types", ["not_a_type"]))
        mutated(lambda d: d["pipeline"]["answer"]["params"].__setitem__("stream", False))
        mutated(lambda d: d["pipeline"]["answer"]["params"].__setitem__("thinking", "maybe"))
        mutated(lambda d: d["pipeline"]["judge"]["params"].__setitem__("reasoning_effort", "extreme"))
        for profile in mutations:
            with self.subTest(profile=profile["pipeline"]["retrieve"].get("endpoint")), self.assertRaises(ValueError):
                normalize_profile_config(profile)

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
