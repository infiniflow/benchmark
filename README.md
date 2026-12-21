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

## Benchmarks (Latest Baselines)

| Track | Benchmark | Mode | Score | RAGFlow | Extraction & Consolidation | Answer Model | Judge Model | Details |
| --- | --- | --- | ---: | --- | --- | --- | --- | --- |
| Memory | [BEAM-100K](results/memory/beam/README.md) | `facts` | **76.99%** (Rubric Mean) | [`7505466f7`](https://github.com/infiniflow/ragflow/commit/7505466f705b77d18ec2488adee1dd67ae1ae059) | DeepSeek V4.1 Flash (1214) | DeepSeek V4.1 Flash (1017) | DeepSeek V4.1 Flash (1017) | [Leaderboard & Guide](results/memory/beam/README.md) · [Run Card](results/memory/beam/100k/20261221-ragflow-facts-7505466f7/README.md) |

> Full run histories, external reference tables, per-category breakdowns, and dataset-specific reproduction steps live under `results/<track>/<dataset>/README.md`.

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
  --run ../results/memory/beam/100k/20261221-ragflow-facts-7505466f7 \
  --judge-model gpt-4.1-mini --limit 40

# 3. End-to-end benchmark run — ingest -> consolidate -> retrieve -> answer -> judge (1-question smoke test)
uv run --extra parquet ragflow-bench run-beam \
  --profile profiles/ragflow/memory/beam-100k-facts.yaml \
  --limit 1 --output ./runs/beam-smoke

# 4. Leak & sanitization scan (also included inside `verify`)
uv run ragflow-bench sanitize
```

To reproduce the published run, set `RAGFLOW_RERANK_ID` to your Qwen3 reranker ID. See the [BEAM step-by-step guide](results/memory/beam/README.md#step-by-step-guide) for full RAGFlow setup, custom models, `--resume`, and `--reuse-memory` workflows.

### How Configuration & Archives Work

- **Config precedence:** `CLI flags > environment variables (.env auto-loaded) > --profile YAML (supports extends:) > safe defaults`. Provider-specific parameters like `thinking` / `reasoning_effort` are omitted unless set by a profile or CLI flag.
- **API key isolation:** `JUDGE_API_KEY` falls back to `ANSWER_API_KEY` only when `JUDGE_BASE_URL` and `ANSWER_BASE_URL` match; cross-provider setups must configure both keys explicitly.
- **Resumable runs:** `run-beam` persists `ingest`, `retrieval`, `answer`, and `judgment` stages in local `checkpoints.sqlite3` (gitignored); interrupted runs continue without repeating completed stages via `--resume --output <dir>`.
- **Run directory contents:** Each archived run contains `manifest.json`, `summary.json`, `questions.jsonl.gz`, and a human-maintained `README.md` run card.

## Publishing a New Run

1. Archive the completed run under `results/<track>/<dataset>/<split>/<run_id>/` (`manifest.json`, `summary.json`, `questions.jsonl.gz`, and a `README.md` run card).
2. Run `uv run ragflow-bench verify` (and `uv run pytest -v`) from `benchmark-runner/` to confirm recomputed scores, hashes, schemas, and sanitization all pass.
3. Update the benchmark page (`results/<track>/<dataset>/README.md`); if promoting a new official baseline, also update `results/baselines.json` and the summary table above.
4. Open a pull request — GitHub Actions runs `pytest` and `ragflow-bench verify` automatically.
