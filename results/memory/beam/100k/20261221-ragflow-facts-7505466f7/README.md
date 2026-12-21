← [BEAM Leaderboard](../../README.md) · [All Benchmarks](../../../../../README.md)

# Run Card: `20261221-ragflow-facts-7505466f7`

> Verify locally from repo root: `uv run --project benchmark-runner ragflow-bench verify results/memory/beam/100k/20261221-ragflow-facts-7505466f7`.

## Summary

| Metric | Value |
| --- | --- |
| Suite / Split | `memory/beam` (`100k`) |
| System / Mode | `ragflow` (`facts`) |
| Coverage | 400/400 scored (errors: 0/0) |
| **Rubric Mean** | **76.99%** (`0.769881944444`) |
| Exact (`1.0`) / `>= 0.5` / Zero (`0.0`) | 229 (57.25%) / 336 (84.00%) / 33 (8.25%) |

## Setup & Code Baseline

| Component | Configuration |
| --- | --- |
| RAGFlow | [`7505466f7`](https://github.com/infiniflow/ragflow/commit/7505466f705b77d18ec2488adee1dd67ae1ae059) (`v1.0.0-559-g7505466f7`) ([PR #23658](https://github.com/infiniflow/ragflow/pull/23658)) |
| Evaluator (AMB) | [`7ac44ddfb`](https://github.com/hindsightai/agent-memory-benchmark/commit/7ac44ddfbbcafffab39af736cc91b40be33dc17c) (`amb_beam_rubric_v1`) |
| Ingest | `full_session` (`batch_chars=0`), one memory per conversation |
| Extraction | DeepSeek V4.1 Flash **1214**, bound as `deepseek-ai/DeepSeek-V4.1-Flash-1214` |
| Consolidation | DeepSeek V4.1 Flash **1214**, same memory binding as extraction |
| Embedding | `Alibaba/text-embedding-v4` |
| Retrieve | `GET /api/v1/memories/{id}/facts`, `top_n=60`, `fusion=rrf` |
| Reranking | `Qwen/Qwen3-Reranker` |
| Answer Model | DeepSeek V4.1 Flash **1017**, reported as `deepseek-v4-1-flash-261017`, temp=`0.0`, thinking=`enabled`, effort=`max` |
| Judge Model | DeepSeek V4.1 Flash **1017**, reported as `deepseek-v4-1-flash-261017`, temp=`0.1`, thinking=`enabled`, effort=`max` |
| Answer Prompt | [`prompts/memory/beam/facts-answer-v1.txt`](../../../../../prompts/memory/beam/facts-answer-v1.txt) (SHA-256 `39948b268b1eecc3...`) |
| Per-Question Archive | [`questions.jsonl.gz`](questions.jsonl.gz) (279.8 KB, SHA-256 `9c5aad88bbf4adda...`) |
| Canonical 400-Question SHA-256 | `5dc15361d1214a5beb9a0f3eed813b13eb31879c632703c1d6ecf28e668e6e6b` |

## Per-Category Breakdown

| Category | Questions | Rubric Mean | Exact (`1.0`) | `>= 0.5` | Zero (`0.0`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `abstention` | 40 | **85.00%** | 34 | 34 | 6 |
| `contradiction_resolution` | 40 | **84.69%** | 21 | 38 | 0 |
| `event_ordering` | 40 | **47.29%** | 2 | 22 | 1 |
| `information_extraction` | 40 | **82.66%** | 27 | 36 | 3 |
| `instruction_following` | 40 | **97.50%** | 37 | 40 | 0 |
| `knowledge_update` | 40 | **70.00%** | 27 | 29 | 11 |
| `multi_session_reasoning` | 40 | **62.27%** | 13 | 30 | 6 |
| `preference_following` | 40 | **95.00%** | 36 | 40 | 0 |
| `summarization` | 40 | **69.85%** | 4 | 37 | 0 |
| `temporal_reasoning` | 40 | **75.62%** | 28 | 30 | 6 |
| **Overall** | **400** | **76.99%** | **229** | **336** | **33** |

## Latency & Token Usage

| Measure | Value |
| --- | --- |
| Recall Latency (avg / p50 / p95) | 3207.3 ms / 1616.3 ms / 10991.5 ms |
| Context Tokens (`cl100k_base`, avg / p50 / p95) | 34,864 / 8,314 / 164,622 |
| Answer Tokens (400 calls) | prompt `14,274,252` (cached `2,393,472`), completion `1,295,176` (includes `1,164,092` reasoning) |
| Judge Tokens (1051 rubric calls) | prompt `1,056,206` (cached `93,952`), completion `578,045` (includes `536,913` reasoning) |
