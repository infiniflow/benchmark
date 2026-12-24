# Benchmark Methodology

## 1. Dataset & Integrity

Each suite under `benchmark-runner/suites/` defines its splits, expected question counts, primary/secondary metrics, and canonical question set hash.

For **BEAM-100K** ([`Mohammadta/BEAM`](https://huggingface.co/datasets/Mohammadta/BEAM), 20 conversations, 400 questions across 10 categories), the canonical SHA-256 of sorted `[query_id, query, gold_answers, rubric]` compact UTF-8 JSON is:

```text
5dc15361d1214a5beb9a0f3eed813b13eb31879c632703c1d6ecf28e668e6e6b
```

## 2. Scoring (`amb_beam_rubric_v1`)

Scoring matches [`hindsightai/agent-memory-benchmark@7ac44ddfb`](https://github.com/hindsightai/agent-memory-benchmark/blob/7ac44ddfbbcafffab39af736cc91b40be33dc17c/src/memory_bench/dataset/beam.py):

- Each rubric criterion is scored on `{0.0, 0.5, 1.0}` (clamping raw values at `>= 0.75 -> 1.0`, `>= 0.25 -> 0.5`, else `0.0`).
- A question's score is the mean of its rubric criterion scores (`score * 2n` is an integer for `n` criteria).
- **Rubric Mean** is the unweighted average across all 400 questions. Exact (`1.0`), `>= 0.5`, and Zero (`0.0`) counts are reported alongside it.
- Terminal errors count as `0.0` in the denominator; official published runs require zero terminal errors and 100% split coverage.
- Token counts record actual API usage (`prompt_tokens`, `cached_tokens`, `completion_tokens`, `reasoning_tokens`), with `completion_includes_reasoning` explicitly marked.

## 3. Code, Prompts & Retrieval

- **Client-side prompts** live under `prompts/<track>/<dataset>/` as immutable versioned files (e.g. [`prompts/memory/beam/facts-answer-v1.txt`](prompts/memory/beam/facts-answer-v1.txt)). Prompt updates add a new version file (`-v2.txt`) rather than editing existing files in place.
- **Server-side prompts** are versioned with RAGFlow and pinned per run by the RAGFlow commit recorded in that run's manifest and profile. The [DeepSeek V4.1 Flash archive](results/memory/beam/100k/20261221-ragflow-facts-7505466f7/manifest.json) pins RAGFlow [`7505466f7`](https://github.com/infiniflow/ragflow/commit/7505466f705b77d18ec2488adee1dd67ae1ae059) (extraction, consolidation, retrieval, and answer prompts under `internal/service/`). The [MiniMax M3 archive](results/memory/beam/100k/20261223-ragflow-facts-m3/manifest.json) pins RAGFlow `35b5d449491f30740ad620858c994dc0aa645d06`; its manifest is the authoritative source for that run's code baseline and parameters.
- **Judge prompt**: BEAM uses the verbatim AMB `@7ac44ddfb` rubric prompt, also embedded in `benchmark-runner/src/ragflow_benchmark/rejudge.py`.
- **Retrieval**: profiles for the current runner use the read-only `POST /api/v1/memories/{id}/retrieve` endpoint with the query, conversation date anchor, limit, explicit thresholds, and overrides recorded in the run manifest. The manifest pipeline is the authoritative record of each run's request configuration.
- **Ingest prerequisites**: the MiniMax M3 profile and manifest require extraction temperature `0.1` and declare the startup-only environment variables `RAGFLOW_MEMORY_INGEST_WRITE_TOPICS`, `RAGFLOW_MEMORY_INGEST_WRITE_TRANSCRIPT`, and `RAGFLOW_MEMORY_GRAPH_WRITE_LINKS` as `true`. RAGFlow loads Memory deployment settings from `RAGFLOW_MEMORY_*` environment variables at startup; the `memory:` YAML block is no longer used. These settings are not observable over HTTP; the reproduction guide lists them as manual server-host checks and the manifest records the declaration separately from observed request and response evidence.

## 4. Model Versions

Each archive records its own model evidence; no single model-version statement applies across runs.

### DeepSeek V4.1 Flash — `20261221-ragflow-facts-7505466f7`

- **Extraction and consolidation** share a RAGFlow memory binding. Both entries under `pipeline.ingest.models` retain the versioned model ID, with local instance and provider suffixes removed. The published binding was `deepseek-ai/DeepSeek-V4.1-Flash-1214`.
- **Answer and judge** have independent model records. `canonical_model` identifies the family, `model_version` identifies the release and `model_snapshot` records the most frequent model ID returned by the endpoint. Both stages reported `deepseek-v4-1-flash-261017` (release `1017`) for this run.
- For DeepSeek V4.1 Flash, the runner uses a dated response when available, then a dated request ID. If the version cannot be determined or the responses include multiple releases, `model_version` is `null`. The profile alone does not pin an endpoint alias.

### MiniMax M3 — `20261223-ragflow-facts-m3`

- **Extraction, consolidation, answer, and judge** record canonical model `MiniMax-M3`, with `model_snapshot` `MiniMax-M3` and `model_version` `null` in the manifest.
- **Answer parameters**: temperature `0.0`, `thinking={"type":"adaptive"}`, `reasoning_effort="max"`, streaming enabled, and no output `max_tokens`.
- **Judge parameters**: temperature `0.1`, `thinking` omitted, `reasoning_effort="max"`, non-streaming, and `max_tokens=8192`.
- **Embedding and reranking**: `Alibaba/text-embedding-v4` and `Qwen/Qwen3-Reranker`; extraction temperature is `0.1`. Model parameters are recorded per role in the [run manifest](results/memory/beam/100k/20261223-ragflow-facts-m3/manifest.json) and [profile](benchmark-runner/profiles/ragflow/memory/beam-100k-retrieve-m3-v1.yaml).

## 5. Verification & External References

- Archived runs under `results/` are immutable; official pointers live in `results/baselines.json`. Historical baseline keys are preserved, and each entry is cross-checked against the referenced run's `run_path`, `run_id`, and manifest; consumers should use those fields rather than parsing key names.
- Offline verification (`uv run ragflow-bench verify`) checks schemas, run file hashes, canonical question hashes, prompt hashes, normalized profile parity with the manifest pipeline for current profiles, metric recomputation, baseline coordinates, and sanitization. `uv run ragflow-bench rejudge` independently re-grades archived answers with another LLM without calling RAGFlow.
- External results under `results/external/` come from published papers or AMB and use different models, prompts, and scoring setups; they are listed for reference rather than controlled head-to-head ranking.
