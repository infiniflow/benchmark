← [BEAM Guide](../../README.md) · [All Benchmarks](../../../../../README.md)

# Run Card: `20261223-ragflow-facts-m3`

> Verify locally from repo root: `uv run --project benchmark-runner ragflow-bench verify results/memory/beam/100k/20261223-ragflow-facts-m3`.

## Summary

| Metric | Value |
| --- | --- |
| Suite / Split | `memory/beam` (`100k`) |
| System / Mode | `ragflow` (`facts`) |
| Coverage | 400/400 scored (errors: 0/0) |
| **Rubric Mean** | **76.29%** (`0.762853670635`) |
| Exact (`1.0`) / `>= 0.5` / Zero (`0.0`) | 211 (52.75%) / 336 (84.00%) / 45 (11.25%) |

## Setup & Code Baseline

| Component | Configuration |
| --- | --- |
| RAGFlow | [`35b5d4494`](https://github.com/infiniflow/ragflow/commit/35b5d449491f30740ad620858c994dc0aa645d06) (`v1.1.0-341-g35b5d4494`) |
| Evaluator (AMB) | [`7ac44ddfb`](https://github.com/hindsightai/agent-memory-benchmark/commit/7ac44ddfbbcafffab39af736cc91b40be33dc17c) (`amb_beam_rubric_v1`) |
| Profile | [`profiles/ragflow/memory/beam-100k-retrieve-m3-v1.yaml`](../../../../../benchmark-runner/profiles/ragflow/memory/beam-100k-retrieve-m3-v1.yaml) |
| Ingest | `full_session` (`batch_chars=0`), one memory per conversation, extraction temperature `0.1` |
| Ingest Server Requirements | `RAGFLOW_MEMORY_INGEST_WRITE_TOPICS=true`, `RAGFLOW_MEMORY_INGEST_WRITE_TRANSCRIPT=true`, `RAGFLOW_MEMORY_GRAPH_WRITE_LINKS=true` (startup-only environment variables; not observable over HTTP) |
| Extraction | MiniMax M3 (`MiniMax-M3`) |
| Consolidation | MiniMax M3 (`MiniMax-M3`) |
| Embedding | `Alibaba/text-embedding-v4` |
| Retrieve | `POST /api/v1/memories/{id}/retrieve`, `top_n=60`, `similarity_threshold=0.2`, `keyword_weight=0.7`, `raw_agent_char_limit=0`, `overrides={"fusion":"rrf","raw_quota":6,"overview_quota":8}`, context token limit unset |
| Reranking | `Qwen/Qwen3-Reranker` |
| Answer Model | MiniMax M3 (`MiniMax-M3`), temp=`0.0`, thinking=`adaptive`, effort=`max`, stream=`true`, output limit unset |
| Judge Model | MiniMax M3 (`MiniMax-M3`), temp=`0.1`, thinking omitted, effort=`max`, stream=`false`, `max_tokens=8192` |
| Answer Prompt | [`prompts/memory/beam/facts-answer-v1.txt`](../../../../../prompts/memory/beam/facts-answer-v1.txt) (SHA-256 `39948b268b1eecc3...`) |
| Per-Question Archive | [`questions.jsonl.gz`](questions.jsonl.gz) (1.6 MB, SHA-256 `6249e691d04152eb...`) |
| Canonical 400-Question SHA-256 | `5dc15361d1214a5beb9a0f3eed813b13eb31879c632703c1d6ecf28e668e6e6b` |

Answer and judge request parameters follow the profile and the verified source execution path: the answer request sends `thinking: {"type": "adaptive"}`, while the judge request omits the `thinking` field.

## Per-Category Breakdown

| Category | Questions | Rubric Mean | Exact (`1.0`) | `>= 0.5` | Zero (`0.0`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `abstention` | 40 | **52.50%** | 20 | 22 | 18 |
| `contradiction_resolution` | 40 | **86.88%** | 16 | 40 | 0 |
| `event_ordering` | 40 | **70.73%** | 7 | 32 | 0 |
| `information_extraction` | 40 | **88.39%** | 27 | 38 | 1 |
| `instruction_following` | 40 | **88.75%** | 33 | 37 | 3 |
| `knowledge_update` | 40 | **60.62%** | 21 | 27 | 13 |
| `multi_session_reasoning` | 40 | **70.82%** | 20 | 31 | 6 |
| `preference_following` | 40 | **93.75%** | 34 | 40 | 0 |
| `summarization` | 40 | **72.29%** | 5 | 38 | 0 |
| `temporal_reasoning` | 40 | **78.12%** | 28 | 31 | 4 |
| **Overall** | **400** | **76.29%** | **211** | **336** | **45** |

## Latency & Token Usage

| Measure | Value |
| --- | --- |
| Recall Latency (avg / p50 / p95) | 1238.4 ms / 1129.3 ms / 1738.3 ms |
| Context Tokens (`cl100k_base`, avg / p50 / p95) | 13,549.5 / 14,124.0 / 15,905.0 |
| Answer Tokens (400 calls) | prompt `5,662,188` (cached `268,968`), completion `1,137,344` (includes `991,574` reasoning) |
| Judge Tokens (1051 rubric calls) | prompt `4,954,083` (cached `1,425,399`), completion `254,475` (includes `212,326` reasoning) |

## Data & Reproduction

- [Manifest](manifest.json): pinned code baselines, model snapshots, prompt hash, dataset hashes, and pipeline parameters.
- [Summary](summary.json): headline metrics, per-category breakdown, latency, context tokens, and token usage.
- [Per-question archive](questions.jsonl.gz): 400 answers, rubric criteria, scores, context tokens, and latency.
- Offline verification recomputes scores and hashes from the archived files without API keys or model calls. See the [BEAM Guide](../../README.md#current-reproduction-guide) for online reruns, prerequisites, resume, and independent re-judging.
