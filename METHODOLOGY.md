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

## 3. Code & Prompts

- **Client-side prompts** live under `prompts/<track>/<dataset>/` as immutable versioned files (e.g. [`prompts/memory/beam/facts-answer-v1.txt`](prompts/memory/beam/facts-answer-v1.txt)). Prompt updates add a new version file (`-v2.txt`) rather than editing existing files in place.
- **RAGFlow server-side prompts** live in `infiniflow/ragflow` at the pinned commit ([`7505466f7`](https://github.com/infiniflow/ragflow/commit/7505466f705b77d18ec2488adee1dd67ae1ae059)):
  - Extraction: [`internal/service/memory_extractor.go`](https://github.com/infiniflow/ragflow/blob/7505466f705b77d18ec2488adee1dd67ae1ae059/internal/service/memory_extractor.go)
  - Consolidation: [`internal/service/memory_consolidation_prompt.go`](https://github.com/infiniflow/ragflow/blob/7505466f705b77d18ec2488adee1dd67ae1ae059/internal/service/memory_consolidation_prompt.go)
  - Retrieval: [`internal/service/memory_retrieval.go`](https://github.com/infiniflow/ragflow/blob/7505466f705b77d18ec2488adee1dd67ae1ae059/internal/service/memory_retrieval.go)
  - AnswerMemory: [`internal/service/memory_answer.go`](https://github.com/infiniflow/ragflow/blob/7505466f705b77d18ec2488adee1dd67ae1ae059/internal/service/memory_answer.go)
- **Judge prompt**: BEAM uses the verbatim AMB `@7ac44ddfb` rubric prompt, also embedded in `benchmark-runner/src/ragflow_benchmark/rejudge.py`.

## 4. Model versions

The [BEAM profile](benchmark-runner/profiles/ragflow/memory/beam-100k-facts.yaml) specifies the intended releases. The [run manifest](results/memory/beam/100k/20261221-ragflow-facts-7505466f7/manifest.json) records the evidence for each stage.

- **Extraction and consolidation** share a RAGFlow memory binding. Both entries under `pipeline.ingest.models` retain the versioned model ID, with local instance and provider suffixes removed. The published binding was `deepseek-ai/DeepSeek-V4.1-Flash-1214`.
- **Answer and judge** have independent model records. `canonical_model` identifies the family, `model_version` identifies the release and `model_snapshot` records the most frequent model ID returned by the endpoint. Both stages reported `deepseek-v4-1-flash-261017` (release `1017`) for the published run.
- For DeepSeek V4.1 Flash, the runner uses a dated response when available, then a dated request ID. If the version cannot be determined or the responses include multiple releases, `model_version` is `null`. The profile alone does not pin an endpoint alias.

## 5. Verification & External References

- Archived runs under `results/` are immutable; official pointers live in `results/baselines.json`.
- Anyone can verify all published scores offline (`uv run ragflow-bench verify`) or independently re-judge the archived answers with another LLM (`uv run ragflow-bench rejudge`).
- External results under `results/external/` come from published papers or AMB and use different models, prompts, and scoring setups; they are listed for reference rather than controlled head-to-head ranking.
