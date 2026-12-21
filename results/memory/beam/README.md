← [All Benchmarks](../../../README.md) · [Methodology](../../../METHODOLOGY.md)

# Memory Benchmark — BEAM

[BEAM](https://huggingface.co/datasets/Mohammadta/BEAM) evaluates long-horizon conversational memory across 10 ability categories. The **100K** split contains **20 conversations** and **400 questions** (40 per category), graded with AMB's rubric metric (`0 / 0.5 / 1` per criterion, unweighted mean across all 400 questions).

## Code & Prompt Baseline

| Component | Repository | Pinned Version |
| --- | --- | --- |
| **RAGFlow** | [`infiniflow/ragflow`](https://github.com/infiniflow/ragflow) | [`7505466f7`](https://github.com/infiniflow/ragflow/commit/7505466f705b77d18ec2488adee1dd67ae1ae059) (`v1.0.0-559-g7505466f7`, [PR #23658](https://github.com/infiniflow/ragflow/pull/23658), merged to `main` at [`e33e5bb4b`](https://github.com/infiniflow/ragflow/commit/e33e5bb4b149ebd2b8d4a9e8a6bbae6369d74207)) |
| **Evaluator (AMB)** | [`hindsightai/agent-memory-benchmark`](https://github.com/hindsightai/agent-memory-benchmark) | [`7ac44ddfb`](https://github.com/hindsightai/agent-memory-benchmark/commit/7ac44ddfbbcafffab39af736cc91b40be33dc17c) |
| **Answer Prompt** | This repository | [`prompts/memory/beam/facts-answer-v1.txt`](../../../prompts/memory/beam/facts-answer-v1.txt) |
| **Profile** | This repository | [`benchmark-runner/profiles/ragflow/memory/beam-100k-facts.yaml`](../../../benchmark-runner/profiles/ragflow/memory/beam-100k-facts.yaml) |

## BEAM-100K Results

### Verified Runs (RAGFlow)

| System / Mode | Rubric Mean | RAGFlow | Extraction & Consolidation | Answer Model | Judge Model | Avg Context | Avg Recall | Details |
| --- | ---: | --- | --- | --- | --- | ---: | ---: | --- |
| **RAGFlow (`facts`)** | **76.99%** | [`7505466f7`](https://github.com/infiniflow/ragflow/commit/7505466f705b77d18ec2488adee1dd67ae1ae059) | DeepSeek V4.1 Flash (1214) | DeepSeek V4.1 Flash (1017) | DeepSeek V4.1 Flash (1017) | 34,864 tok | 3,207 ms | [Run Card](100k/20261221-ragflow-facts-7505466f7/README.md) |

### External References (different models and setups)

| System | Score | Answer Model | Judge Model | Questions | Source |
| --- | ---: | --- | --- | ---: | --- |
| Hindsight | 73.37% | `gemini-3.1-pro-preview` | `gemini-2.5-flash-lite` | 400 | [AMB @9905feb](https://github.com/hindsightai/agent-memory-benchmark/blob/9905feb48f7f0a820629ac06a88b75ecfef77b7f/outputs/beam/hindsight/single-query/100k.json.gz) |
| Honcho | 63.00% | — | — | — | [Honcho](https://evals.honcho.dev/) |
| LIGHT (Llama-4-Maverick) | 35.80% | `Llama-4-Maverick` | — | 400 | [BEAM Paper](https://arxiv.org/abs/2510.27246) |
| RAG (Llama-4-Maverick) | 32.30% | `Llama-4-Maverick` | — | 400 | [BEAM Paper](https://arxiv.org/abs/2510.27246) |

### Per-Category Breakdown (Latest Baseline)

| Ability Category (40 Q each) | RAGFlow `facts` | Exact (`1.0`) | `>= 0.5` | Zero (`0.0`) | Hindsight (AMB)* |
| --- | ---: | ---: | ---: | ---: | ---: |
| `abstention` | **85.00%** | 34 | 34 | 6 | 97.50% |
| `contradiction_resolution` | **84.69%** | 21 | 38 | 0 | 61.56% |
| `event_ordering` | **47.29%** | 2 | 22 | 1 | 80.47% |
| `information_extraction` | **82.66%** | 27 | 36 | 3 | 64.95% |
| `instruction_following` | **97.50%** | 37 | 40 | 0 | 91.25% |
| `knowledge_update` | **70.00%** | 27 | 29 | 11 | 58.75% |
| `multi_session_reasoning` | **62.27%** | 13 | 30 | 6 | 47.38% |
| `preference_following` | **95.00%** | 36 | 40 | 0 | 95.00% |
| `summarization` | **69.85%** | 4 | 37 | 0 | 79.29% |
| `temporal_reasoning` | **75.62%** | 28 | 30 | 6 | 57.50% |
| **Overall (400 Q)** | **76.99%** | **229** | **336** | **33** | **73.37%** |

> \* Hindsight reference numbers are from [`hindsightai/agent-memory-benchmark@9905feb`](https://github.com/hindsightai/agent-memory-benchmark/blob/9905feb48f7f0a820629ac06a88b75ecfef77b7f/outputs/beam/hindsight/single-query/100k.json.gz) (`gemini-3.1-pro-preview` answer, `gemini-2.5-flash-lite` judge). Both evaluate the same 400 questions, with different models and setups.

---

## Step-by-Step Guide

### Prerequisites

Install Python 3.11+ and [`uv`](https://docs.astral.sh/uv/), then run these commands from the root of the benchmark repository. Run all benchmark commands below from `benchmark-runner/`.

```bash
cd benchmark-runner
uv sync                    # sufficient for offline verification and re-judging
uv sync --extra parquet    # also installs pyarrow to auto-download BEAM-100K from Hugging Face
```

### Option 1: Offline Verification (no API keys, no network)

Recomputes headline and per-category scores from `questions.jsonl.gz`, verifies 400/400 coverage, rubric grid, prompt SHA-256, canonical question set SHA-256, and schemas:

```bash
uv run ragflow-bench verify ../results/memory/beam/100k/20261221-ragflow-facts-7505466f7
```

### Option 2: Independent Re-Judging (archived answers only, no RAGFlow needed)

Re-grades our saved 400 answers with any OpenAI-compatible judge LLM using the verbatim AMB `@7ac44ddfb` BEAM rubric prompt (defaults to `max_tokens=8192`, strictly rejects `finish_reason=length`):

```bash
test -f .env || cp .env.example .env
# Edit .env and fill JUDGE_BASE_URL and JUDGE_API_KEY

# Spot-check 40 questions with another judge model (omit --limit to re-judge all 400)
uv run ragflow-bench rejudge \
  --run ../results/memory/beam/100k/20261221-ragflow-facts-7505466f7 \
  --judge-model gpt-4.1-mini \
  --limit 40 \
  --output rejudge-report.json

# Or load our published DeepSeek judge profile directly (CLI flags override profile values)
uv run ragflow-bench rejudge \
  --run ../results/memory/beam/100k/20261221-ragflow-facts-7505466f7 \
  --profile profiles/ragflow/memory/beam-100k-facts.yaml \
  --concurrency 20 \
  --output rejudge-deepseek.json
```

### Option 3: End-to-End Reproduction (from scratch on RAGFlow)

The full pipeline runs: **create 1 Memory per conversation → submit one batch per session → wait for extraction & consolidation (`failed_rows == 0`) → `GET /api/v1/memories/{id}/facts` → answer generation → AMB rubric judging**.

#### Step 1: Start RAGFlow and prepare models

```bash
# In a separate terminal, start both the API and the ingestor.
git clone https://github.com/infiniflow/ragflow.git && cd ragflow
git checkout 7505466f705b77d18ec2488adee1dd67ae1ae059
# Start RAGFlow following the upstream deployment docs
```

In your running RAGFlow UI:

1. Open **Model Providers** and add the models used inside RAGFlow for memory ingestion/retrieval:
   - **DeepSeek V4.1 Flash 1214** for extraction and consolidation
   - **Embedding model**
   - **Qwen3 reranker** (required to match the published run, optional for custom experiments)
2. Copy the exact model IDs from your deployment. Named instances use `<model>@<instance>@<provider>`, for example `qwen3-rerank@my-instance@<provider>`. For the default instance you can also use `<model>@<provider>`.
3. Open **API Keys** and generate a RAGFlow API key.

#### Step 2: Configure `.env`

Return to the benchmark terminal in `benchmark-runner/`. The profile describes the model family. To bind Qwen3 to a new memory, supply your local ID via `RAGFLOW_RERANK_ID` or `--rerank-id`. Omitting it runs without that binding.

```bash
test -f .env || cp .env.example .env
```

Edit `benchmark-runner/.env` (automatically loaded by `ragflow-bench`; never committed):

```dotenv
RAGFLOW_BASE_URL=http://<ragflow-host>:9380
RAGFLOW_API_KEY=<your-ragflow-api-key>
RAGFLOW_LLM_ID=deepseek-ai/DeepSeek-V4.1-Flash-1214@<instance>@<provider>
RAGFLOW_EMBD_ID=<embedding-model>@<instance>@<provider>
RAGFLOW_RERANK_ID=<rerank-model>@<instance>@<provider>

ANSWER_BASE_URL=https://<answer-provider>/v1
ANSWER_API_KEY=<answer-api-key>

# Optional if identical to ANSWER_BASE_URL; required whenever using a different provider/URL.
JUDGE_BASE_URL=https://<judge-provider>/v1
JUDGE_API_KEY=<judge-api-key>
```

> **Cross-provider safety:** `JUDGE_API_KEY` automatically falls back to `ANSWER_API_KEY` **only** when `JUDGE_BASE_URL` equals `ANSWER_BASE_URL`. If your judge uses a different endpoint, you must set `JUDGE_API_KEY` explicitly.

#### Step 3: Dataset source (online or local)

- **Online (default):** Run with `uv run --extra parquet ragflow-bench run-beam ...`. Each invocation, including `--resume`, downloads `100K-00000-of-00001.parquet` from [`Mohammadta/BEAM`](https://huggingface.co/datasets/Mohammadta/BEAM) into memory. To avoid repeated downloads, save a local copy and pass the same `--source` on each invocation.
- **Offline / mirror:** Pass `--source /path/to/100K-00000-of-00001.parquet` (or a pre-converted BEAM JSON file) to avoid downloading from Hugging Face.

#### Step 4: Run (smoke test, full run, custom models, resume, or reuse)

`--concurrency 20` lets up to 20 questions across all selected conversations run at once. The runner waits for all selected memories to finish ingestion and consolidation first. Each question then goes through retrieval, generation and grading in order, with one judge call per rubric item. Configure ingestion workers separately in RAGFlow.

By default, `run-beam` waits up to 6 hours for extraction and consolidation across all selected memories (`--wait-timeout 21600`). Answer and judge requests use a 9-minute socket timeout (`--llm-timeout 540`). Both defaults apply to fresh runs and `--resume`. If you override them, repeat the flags when resuming.

The published run used **DeepSeek V4.1 Flash 1017** for both answering and judging. The profile's `model_version` describes the target release. Select it using the exact model IDs your provider accepts via `--answer-model` and `--judge-model`. Keep those overrides when resuming. For independent re-judging, use `--judge-model`.

Check both roles in `manifest.json` after the run. The published endpoint reported `deepseek-v4-1-flash-261017` for both. An unversioned alias can change over time.

**A. Fastest 1-question smoke test** (ingests only Conversation 1 and answers 1 question — verifies RAGFlow, models, and judge end to end in minutes):

```bash
uv run --extra parquet ragflow-bench run-beam \
  --profile profiles/ragflow/memory/beam-100k-facts.yaml \
  --limit 1 \
  --output ./runs/beam-smoke
```

**B. Single-conversation test (20 questions):**

```bash
uv run --extra parquet ragflow-bench run-beam \
  --profile profiles/ragflow/memory/beam-100k-facts.yaml \
  --max-conversations 1 --concurrency 20 \
  --ragflow-commit 7505466f705b77d18ec2488adee1dd67ae1ae059 \
  --output ./runs/beam-conv1
```

**C. Full BEAM-100K run (20 conversations, 400 questions):**

```bash
# Reproducing our published profile
uv run --extra parquet ragflow-bench run-beam \
  --profile profiles/ragflow/memory/beam-100k-facts.yaml \
  --concurrency 20 \
  --ragflow-commit 7505466f705b77d18ec2488adee1dd67ae1ae059 \
  --output ./runs/beam-100k-full

# Or running with your own OpenAI / Gemini models (without provider-specific thinking flags)
uv run --extra parquet ragflow-bench run-beam \
  --answer-model gpt-4.1-mini \
  --judge-model gpt-4.1-mini \
  --concurrency 20 \
  --output ./runs/beam-100k-gpt41mini
```

*(If you start from `--profile` but switch to a standard endpoint that rejects `thinking` / `reasoning_effort`, pass `--answer-thinking omit --answer-reasoning-effort omit --judge-thinking omit --judge-reasoning-effort omit`.)*

**D. Resume an interrupted run** (rate limits, HTTP 524, service restart, or switching providers):

Every stage (`ingest`, `retrieval`, `answer`, `judgment`) is checkpointed to `<output>/checkpoints.sqlite3`. Repeat the original command with `--resume`, keeping the same `--output`, dataset, question selection and model settings. The runner inherits `--run-id` and `--ragflow-commit` unless you explicitly override them. For example, to resume the published profile in C:

```bash
uv run --extra parquet ragflow-bench run-beam \
  --profile profiles/ragflow/memory/beam-100k-facts.yaml \
  --concurrency 20 \
  --resume \
  --output ./runs/beam-100k-full
```

**E. Reuse already ingested memories** (iterate on answer prompts, `--top-n`, or answer/judge models without re-running extraction & consolidation):

Pass existing RAGFlow memory IDs in conversation order via `--reuse-memory`. The runner verifies each memory's actual model bindings (`/memories/{id}/config`) against any requested model flags and confirms consolidation finished with `failed_rows == 0`:

```bash
uv run --extra parquet ragflow-bench run-beam \
  --profile profiles/ragflow/memory/beam-100k-facts.yaml \
  --reuse-memory <mem_id_conv1>,<mem_id_conv2>,... \
  --top-n 60 \
  --output ./runs/beam-100k-reuse
```

#### Step 5: Inspect & verify outputs

Each run writes to `--output`:

| File | Purpose |
| --- | --- |
| `summary.json` | Headline Rubric Mean, per-category breakdown, latency percentiles, context tokens, API token usage, error counts |
| `manifest.json` | Exact code baselines, model IDs, prompt SHA-256, dataset hashes, and pipeline parameters |
| `questions.jsonl.gz` | Complete per-question retrieved metrics, generated answers, and rubric criteria scores |
| `checkpoints.sqlite3` | Local SQLite resume cache (gitignored; do not commit) |

Verify any finished run archive offline:

```bash
uv run ragflow-bench verify ./runs/beam-100k-full
```
