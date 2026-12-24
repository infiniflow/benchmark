← [All Benchmarks](../../../README.md) · [Methodology](../../../METHODOLOGY.md)

# Memory Benchmark — BEAM

[BEAM](https://huggingface.co/datasets/Mohammadta/BEAM) evaluates long-horizon conversational memory across 10 ability categories. The **100K** split contains **20 conversations** and **400 questions** (40 per category), graded with AMB's rubric metric (`0 / 0.5 / 1` per criterion, unweighted mean across all 400 questions).

## Published Runs

| Run | Rubric Mean | Details |
| --- | ---: | --- |
| DeepSeek V4.1 Flash | **76.99%** | [Run Card](100k/20261221-ragflow-facts-7505466f7/README.md) |
| MiniMax M3 | **76.29%** | [Run Card](100k/20261223-ragflow-facts-m3/README.md) |

Percentages are rubric means over the 400-question split. Each Run Card records its own code baseline, models, prompt, parameters, per-category breakdown, data files, and verification command.

### External References (different models and setups)

| System | Score | Answer Model | Judge Model | Questions | Source |
| --- | ---: | --- | --- | ---: | --- |
| Hindsight | 73.37% | `gemini-3.1-pro-preview` | `gemini-2.5-flash-lite` | 400 | [AMB @9905feb](https://github.com/hindsightai/agent-memory-benchmark/blob/9905feb48f7f0a820629ac06a88b75ecfef77b7f/outputs/beam/hindsight/single-query/100k.json.gz) |
| Honcho | 63.00% | — | — | — | [Honcho](https://evals.honcho.dev/) |
| LIGHT (Llama-4-Maverick) | 35.80% | `Llama-4-Maverick` | — | 400 | [BEAM Paper](https://arxiv.org/abs/2510.27246) |
| RAG (Llama-4-Maverick) | 32.30% | `Llama-4-Maverick` | — | 400 | [BEAM Paper](https://arxiv.org/abs/2510.27246) |

> \* Hindsight reference numbers are from [`hindsightai/agent-memory-benchmark@9905feb`](https://github.com/hindsightai/agent-memory-benchmark/blob/9905feb48f7f0a820629ac06a88b75ecfef77b7f/outputs/beam/hindsight/single-query/100k.json.gz) (`gemini-3.1-pro-preview` answer, `gemini-2.5-flash-lite` judge). These external references use different models and setups; they are listed for context rather than controlled head-to-head ranking.

---

## Current Reproduction Guide

The current runner profile is [`profiles/ragflow/memory/beam-100k-retrieve-m3-v1.yaml`](../../../benchmark-runner/profiles/ragflow/memory/beam-100k-retrieve-m3-v1.yaml). It targets RAGFlow's unified read-only `POST /api/v1/memories/{id}/retrieve` API and uses the MiniMax M3 model profile, embedding `Alibaba/text-embedding-v4`, and reranker `Qwen/Qwen3-Reranker`. The original MiniMax M3 run used the same retrieval path with one extra segment, `/internal`, after `/api/v1`.

### Prerequisites

Install Python 3.11+ and [`uv`](https://docs.astral.sh/uv/), then run commands from `benchmark-runner/`.

```bash
cd benchmark-runner
uv sync --dev
uv sync --extra parquet    # also installs pyarrow to download BEAM-100K from Hugging Face
```

The MiniMax M3 benchmark ran on the [`refactor/memory` branch](https://github.com/luanchang-zh/ragflow/tree/refactor/memory) of `luanchang-zh/ragflow`. For reproduction, use the pinned revision [`6219c9b61`](https://github.com/infiniflow/ragflow/commit/6219c9b619aaa0431f310c4535284c771cafa06c) from that branch.

In a separate terminal, check out RAGFlow and set the environment variables below before starting the server.

```bash
git clone https://github.com/infiniflow/ragflow.git
cd ragflow
git fetch origin 6219c9b619aaa0431f310c4535284c771cafa06c
git switch --detach 6219c9b619aaa0431f310c4535284c771cafa06c
```

RAGFlow reads Memory deployment settings from `RAGFLOW_MEMORY_*` environment variables at startup; the `memory:` block in `service_conf.yaml` is no longer used. Before starting the RAGFlow API and ingestor, set these startup-only write switches to `true` in the environment of both processes. Write switches accept only `true` or `false` (case-insensitive), and empty, invalid, or out-of-range values prevent startup. These variables are not exposed by the HTTP API, so verify them manually on the server host; the profile declares them and the runner records the declaration in `manifest.json`:

```bash
export RAGFLOW_MEMORY_INGEST_WRITE_TOPICS=true
export RAGFLOW_MEMORY_INGEST_WRITE_TRANSCRIPT=true
export RAGFLOW_MEMORY_GRAPH_WRITE_LINKS=true
```

Keep the other Memory deployment variables unset or at the archived defaults so host overrides do not change ingest, consolidation, or retrieval behavior:

- Ingest limits: `RAGFLOW_MEMORY_INGEST_MAX_MEMORY_IDS=16`, `RAGFLOW_MEMORY_INGEST_MAX_BATCH_TURNS=200`, `RAGFLOW_MEMORY_INGEST_MAX_BATCH_CHARS=768000`, `RAGFLOW_MEMORY_INGEST_WINDOW_CHARS=3000`, `RAGFLOW_MEMORY_INGEST_EARLIER_CONTEXT_CHARS=6000`
- Consolidation limits: `RAGFLOW_MEMORY_CONSOLIDATION_BATCH_SIZE=200`, `RAGFLOW_MEMORY_CONSOLIDATION_MERGE_BATCH_SIZE=12`, `RAGFLOW_MEMORY_CONSOLIDATION_OBSERVATION_SCAN=300`, `RAGFLOW_MEMORY_CONSOLIDATION_OBSERVATION_LIMIT=60`
- Graph limits: `RAGFLOW_MEMORY_GRAPH_ENTITY_CANDIDATE_SCAN=200`, `RAGFLOW_MEMORY_GRAPH_ENTITY_MENTION_LIMIT=200`
- Retrieval and answer limits: `RAGFLOW_MEMORY_RETRIEVAL_ARM_CANDIDATE_CAP=120`, `RAGFLOW_MEMORY_RETRIEVAL_FUSION_POOL_CAP=300`, `RAGFLOW_MEMORY_RETRIEVAL_RERANK_POOL_CAP=300`, `RAGFLOW_MEMORY_ANSWER_MAX_CONTEXT_TOKENS=16384`

The runner sets extraction temperature to `0.1` on each memory and checks it when reusing memories. It waits on `GET /api/v1/memories/{id}/status`, stops on failed, exhausted, or non-zero `failed_rows` states, and checks the expected submitted batch count before starting retrieval.

In the RAGFlow UI, add the models used inside RAGFlow and copy their exact model IDs. Named instances use `<model>@<instance>@<provider>`; for the default instance you can use `<model>@<provider>`.

- Extraction and consolidation: MiniMax M3
- Embedding: `text-embedding-v4`
- Reranker: `qwen3-rerank`

### Configure environment variables

Copy `.env.example` to `.env` in `benchmark-runner/` and fill the endpoints, keys, and model IDs (`.env` is loaded automatically and never committed). Use exact answer/judge model IDs accepted by your provider; the profile defaults to `MiniMax-M3`.

```dotenv
RAGFLOW_BASE_URL=http://<ragflow-host>:9380
RAGFLOW_API_KEY=<your-ragflow-api-key>
RAGFLOW_LLM_ID=MiniMax-M3@<instance>@<provider>
RAGFLOW_EMBD_ID=text-embedding-v4@<instance>@<provider>
RAGFLOW_RERANK_ID=qwen3-rerank@<instance>@<provider>

ANSWER_BASE_URL=https://<answer-provider>/v1
ANSWER_API_KEY=<answer-api-key>

# Optional when JUDGE_BASE_URL equals ANSWER_BASE_URL; required for a different judge endpoint.
JUDGE_BASE_URL=https://<judge-provider>/v1
JUDGE_API_KEY=<judge-api-key>
```

`JUDGE_API_KEY` falls back to `ANSWER_API_KEY` only when the two base URLs match. Cross-provider setups must configure both keys explicitly.

### Data preparation

- **Online (default):** `uv run --extra parquet ragflow-bench run-beam ...` downloads `100K-00000-of-00001.parquet` from [`Mohammadta/BEAM`](https://huggingface.co/datasets/Mohammadta/BEAM) into memory. For repeated runs or `--resume`, save a local copy and pass `--source /path/to/100K-00000-of-00001.parquet` on each invocation.
- **Offline / mirror:** pass `--source /path/to/100K-00000-of-00001.parquet` (or a pre-converted BEAM JSON file).

### Profile parameters

The profile sends `POST /api/v1/memories/{id}/retrieve` with `query_date` set to the conversation's last session anchor and without falling back to any other retrieval endpoint:

```json
{
  "query": "<question>",
  "query_date": "<conversation-anchor>",
  "limit": 60,
  "raw_agent_chars": 0,
  "similarity_threshold": 0.2,
  "keywords_similarity_weight": 0.7,
  "overrides": {"fusion": "rrf", "raw_quota": 6, "overview_quota": 8}
}
```

`--max-tokens` is the client-side retrieved-context cap (`0` = unlimited), not generation token quota. Answer requests use `temperature=0.0`, `thinking={"type":"adaptive"}`, `reasoning_effort=max`, streaming enabled, and no output `max_tokens`. Judge requests use `temperature=0.1`, omit `thinking`, set `reasoning_effort=max`, use `max_tokens=8192`, and are non-streaming. Run the real CLI help with `uv run ragflow-bench run-beam --help` for all flags.

### Run, resume, and reuse

**A. Fast smoke test** (ingests only Conversation 1 and answers 1 question):

```bash
uv run --extra parquet ragflow-bench run-beam \
  --profile profiles/ragflow/memory/beam-100k-retrieve-m3-v1.yaml \
  --limit 1 \
  --output ./runs/beam-smoke
```

**B. Full BEAM-100K run:**

```bash
uv run --extra parquet ragflow-bench run-beam \
  --profile profiles/ragflow/memory/beam-100k-retrieve-m3-v1.yaml \
  --concurrency 20 \
  --ragflow-commit 6219c9b619aaa0431f310c4535284c771cafa06c \
  --output ./runs/beam-100k-full
```

**C. Resume an interrupted run:**

To continue an interrupted run, repeat the original command with `--resume` and the same `--output` directory. The runner checks each stage against `<output>/checkpoints.sqlite3`.

- **Ingestion** — If the dataset, reported server version, or ingestion settings change the ingestion fingerprint, the runner refuses to reuse the saved memory. Restore the original settings or choose a new output directory.
- **Retrieval and answering** — Changing retrieval overrides reruns retrieval and answer generation for affected questions. Changing only the answer prompt or answer model reuses matching retrieval results and regenerates answers.
- **Judging** — The runner reuses a grade if the answer text, question, reference answers, rubric, category, and judge settings still match. Changing only the judge settings reruns grading without repeating retrieval or answer generation.

If a write request has an unknown outcome, the runner stops to avoid sending it twice. Check the affected memory on the server before proceeding.

```bash
uv run --extra parquet ragflow-bench run-beam \
  --profile profiles/ragflow/memory/beam-100k-retrieve-m3-v1.yaml \
  --concurrency 20 \
  --resume \
  --output ./runs/beam-100k-full
```

**D. Reuse existing memories** (iterate on prompts, retrieve parameters, or answer/judge models without re-running extraction and consolidation):

Pass existing RAGFlow memory IDs in conversation order. The runner verifies each memory's actual model bindings, extraction temperature, memory type, decision model, settled/failed status, and expected submitted batch count before retrieval:

```bash
uv run --extra parquet ragflow-bench run-beam \
  --profile profiles/ragflow/memory/beam-100k-retrieve-m3-v1.yaml \
  --reuse-memory <mem_id_conv1>,<mem_id_conv2>,... \
  --output ./runs/beam-100k-reuse
```

### Offline verification and re-judging

Offline verification needs no API keys, RAGFlow server, or network; it recomputes scores and checks schemas, hashes, profiles, and sanitization:

```bash
uv run ragflow-bench verify ../results/memory/beam/100k/20261223-ragflow-facts-m3
uv run ragflow-bench verify          # all runs, baselines, external refs, sanitization
```

Independent re-judging re-grades archived answers only, using the verbatim AMB `@7ac44ddfb` BEAM rubric prompt, without RAGFlow:

```bash
uv run ragflow-bench rejudge \
  --run ../results/memory/beam/100k/20261223-ragflow-facts-m3 \
  --judge-model gpt-4.1-mini \
  --limit 40 \
  --output rejudge-report.json
```

Offline verification is deterministic for the immutable archive. Online re-runs create fresh memories and call models again, so model output and scores can vary across runs.

Each run writes `manifest.json`, `summary.json`, and `questions.jsonl.gz` to `--output`; `checkpoints.sqlite3` is a local resume cache and must not be committed.

---

## Historical Guide (Pinned Benchmark Commit)

The DeepSeek V4.1 Flash archive at [`100k/20261221-ragflow-facts-7505466f7`](100k/20261221-ragflow-facts-7505466f7/README.md) is preserved with its historical profile and script snapshot. Use a separate checkout pinned to the public benchmark commit so you do not switch an active working branch:

```bash
git clone https://github.com/infiniflow/benchmark.git benchmark-deepseek
cd benchmark-deepseek
git switch --detach be2e417ef4d05ee01621e594f3c5ad937928b742
cd benchmark-runner
uv sync --dev
uv run ragflow-bench verify
```

Follow the full guide in that pinned snapshot: [`results/memory/beam/README.md` at `be2e417`](https://github.com/infiniflow/benchmark/blob/be2e417ef4d05ee01621e594f3c5ad937928b742/results/memory/beam/README.md#step-by-step-guide), which covers the setup and reproduction steps for RAGFlow [`7505466f705b77d18ec2488adee1dd67ae1ae059`](https://github.com/infiniflow/ragflow/commit/7505466f705b77d18ec2488adee1dd67ae1ae059), the DeepSeek V4.1 Flash models, and the BEAM-100K data. `be2e417ef4d05ee01621e594f3c5ad937928b742` is a publicly available script snapshot.

## Versioning Notes

- Archived run directories are immutable. Each Run Card and `manifest.json` records the exact RAGFlow commit, evaluator commit, prompt hash, models, and pipeline parameters for that run.
- When publishing a new benchmark generation, first pin the previous public benchmark commit SHA and its guide link (as done above for the DeepSeek V4.1 Flash run), then update the mainline profile and guide.
- `results/baselines.json` keeps historical baseline keys unchanged and adds a new key per published run; consumers should use `run_path`, `run_id`, and the manifest rather than parsing baseline keys.
