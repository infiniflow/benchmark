<div align="center">
  <h1>Infiniflow Benchmarks</h1>
  <p><strong>Open, verifiable benchmark results, configurations, and prompts for <a href="https://github.com/infiniflow/ragflow">RAGFlow</a>.</strong></p>
  <p>
    <a href="./README.md"><img alt="English" src="https://img.shields.io/badge/English-DBEDFA"></a>
    <a href="./README_zh.md"><img alt="简体中文" src="https://img.shields.io/badge/简体中文-DFE0E5"></a>
    <a href="./LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-2e6cc4"></a>
  </p>
</div>

The runner, configurations, prompts, and archived results behind RAGFlow's public benchmarks:

- **Benchmarks:** End-to-end evaluations organized by track (starting with conversational Memory on BEAM-100K; structured to expand to additional splits, memory modes, and RAG benchmarks).
- **Pinned Baselines & Profiles:** Every benchmark pins its RAGFlow commit, evaluator commit, versioned prompts (`prompts/`), and composable YAML profiles (`benchmark-runner/profiles/`).
- **Verifiable Archives:** Every published score is backed by an immutable run directory under `results/` containing per-question answers and gradings (`questions.jsonl.gz`), verified offline in CI (`ragflow-bench verify`).

## Benchmarks

### BEAM-100K

Scores are rubric means on the 400-question BEAM-100K split:

- [DeepSeek V4.1 Flash · 76.99%](results/memory/beam/100k/20261221-ragflow-facts-7505466f7/README.md)
- [MiniMax M3 · 76.29%](results/memory/beam/100k/20261223-ragflow-facts-m3/README.md)

Each Run Card records its own code baseline, models, prompt, configuration, data files, and verification command. Reproduction guides, external references, and methodology live in the [BEAM guide](results/memory/beam/README.md) and [METHODOLOGY.md](METHODOLOGY.md).

## Layout

```text
results/              per-benchmark pages, immutable run archives, external refs, baseline pointers
prompts/              immutable versioned client-side prompts
benchmark-runner/     CLI (`ragflow-bench`), pinned baselines, suites, profiles, schemas, tests
METHODOLOGY.md        dataset hashes, scoring rules, and RAGFlow server-side prompt references
```

## Quick Start

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/).

```bash
cd benchmark-runner
uv sync                    # offline verification & re-judging
uv sync --extra parquet    # optional: auto-download Hugging Face parquet datasets for end-to-end runs
test -f .env || cp .env.example .env       # populate endpoints & API keys when running rejudge / run-beam
```

### Core Commands (`ragflow-bench`)

```bash
# 1. Offline verification — recomputes scores from questions.jsonl.gz, checks hashes, schemas & leaks
uv run ragflow-bench verify

# 2. Independent re-judging — re-grades archived answers with any OpenAI-compatible judge LLM
uv run ragflow-bench rejudge \
  --run ../results/memory/beam/100k/20261223-ragflow-facts-m3 \
  --judge-model gpt-4.1-mini --limit 40

# 3. End-to-end benchmark run — ingest -> consolidate -> retrieve -> answer -> judge (1-question smoke test)
uv run --extra parquet ragflow-bench run-beam \
  --limit 1 --output ./runs/beam-smoke

# 4. Leak & sanitization scan (also included inside `verify`)
uv run ragflow-bench sanitize
```

`run-beam` defaults to the current profile and unified `POST /api/v1/memories/{id}/retrieve`. Set `RAGFLOW_RERANK_ID` to the matching Qwen3 reranker ID in your RAGFlow instance. See the [BEAM current reproduction guide](results/memory/beam/README.md#current-reproduction-guide) for RAGFlow setup, server prerequisites, data preparation, `--resume`, and `--reuse-memory` workflows. The historical DeepSeek V4.1 Flash guide is pinned separately under [Historical Guide](results/memory/beam/README.md#historical-guide-pinned-benchmark-commit).

### How Configuration & Archives Work

- **Config precedence:** `CLI flags > environment variables (.env auto-loaded) > --profile YAML (supports extends:) > safe defaults`. Provider-specific parameters like `thinking` / `reasoning_effort` are omitted unless set by a profile or CLI flag.
- **API key isolation:** `JUDGE_API_KEY` falls back to `ANSWER_API_KEY` only when `JUDGE_BASE_URL` and `ANSWER_BASE_URL` match; cross-provider setups must configure both keys explicitly.
- **Resumable runs** — Use `--resume --output <dir>` to reuse matching checkpoints in `checkpoints.sqlite3`. A changed ingestion fingerprint blocks reuse of the saved memory. Changes to retrieval, answer, or judge settings rerun only the stages whose inputs or settings have changed.
- **Run directory contents:** Each archived run contains `manifest.json`, `summary.json`, `questions.jsonl.gz`, and a human-maintained `README.md` run card.

## Publishing a New Run

1. Archive the completed run under `results/<track>/<dataset>/<split>/<run_id>/` (`manifest.json`, `summary.json`, `questions.jsonl.gz`, and a `README.md` run card).
2. Run `uv run ragflow-bench verify` (and `uv run pytest -v`) from `benchmark-runner/` to confirm recomputed scores, hashes, schemas, and sanitization all pass.
3. Update the benchmark page (`results/<track>/<dataset>/README.md`); if promoting a new official baseline, also update `results/baselines.json` and the score links above. Before replacing the current mainline guide, pin the previous public benchmark commit SHA and guide link first.
4. Open a pull request — GitHub Actions runs `pytest` and `ragflow-bench verify` automatically.
