"""BEAM rubric judge engine (aligned with AMB @7ac44ddfb) and standalone re-judger."""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from . import __version__
from .metrics import load_questions_jsonl_gz
from .model_metadata import completion_model


def completion_headers(api_key: str) -> dict[str, str]:
    """Identify the benchmark client consistently to OpenAI-compatible providers."""
    return {
        "User-Agent": f"ragflow-benchmark/{__version__}",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }


AMB_PINNED_COMMIT = "7ac44ddfbbcafffab39af736cc91b40be33dc17c"
DEFAULT_JUDGE_MAX_TOKENS = 8192
JSON_SUFFIX = (
    '\n\nReturn only one valid JSON object. Required keys and types: '
    '{"score": "number", "reason": "string"}'
)

# Verbatim BEAM rubric prompt from hindsightai/agent-memory-benchmark @7ac44ddfb
# (src/memory_bench/dataset/beam.py).
BEAM_RUBRIC_PROMPT = """Evaluate whether the following LLM response demonstrates compliance with the specified RUBRIC CRITERION.

QUESTION:
{query}

LLM RESPONSE:
{answer}

RUBRIC CRITERION:
{rubric_item}

SCORING GUIDELINES:

First, determine whether the rubric criterion is a POSITIVE requirement (the response SHOULD include something) or a NEGATIVE constraint (the response SHOULD NOT include something).

**For POSITIVE requirements** (response should contain, mention, or demonstrate something):
- **1.0 (Complete Compliance)**: The required element is present, accurate, and complete.
- **0.5 (Partial Compliance)**: The required element is partially present, has minor inaccuracies, or is incomplete.
- **0.0 (No Compliance)**: The required element is missing, incorrect, or the response is entirely off-topic / non-responsive.

**For NEGATIVE constraints** (response should NOT contain or should avoid something):
- **1.0**: The response is responsive AND the prohibited element is absent.
- **0.5**: The response is responsive but contains a borderline or ambiguous reference to the prohibited element.
- **0.0**: The prohibited element is present, OR the response is non-responsive.

**Compound statements** ("and"/commas joining multiple required elements): all present=1.0, some=0.5, none=0.0.

EVALUATION RULES:
1. Semantic tolerance: paraphrases and synonyms are acceptable.
2. Numeric/date equivalence: "$68,000"="68k"="sixty-eight thousand dollars"; "2 years"="24 months".
3. Case/punctuation/whitespace tolerance.
4. Hedging tolerance: do not penalize "I think"/"probably"/passive/verbosity if content satisfies the criterion.
5. Style neutrality: do not penalize tone/format/length unless the criterion requires it.
6. Responsiveness: completely off-topic or refusal = 0.0.
7. Independence: evaluate this criterion in isolation.
8. Specificity: vague generic answers score lower than specific, detailed ones.

Return JSON: {{"score": <0.0 or 0.5 or 1.0>, "reason": "<one concise sentence>"}}"""


class JudgeFatalError(RuntimeError):
    """Non-retryable credential/billing/configuration failure (HTTP 401/402/403)."""


class TruncatedResponseError(RuntimeError):
    """Raised when an LLM response hit max_tokens or finished abnormally."""


def effective_rubric_items(row: dict[str, Any]) -> list[str]:
    """Match AMB BEAMDataset.score_result rubric preparation."""
    cat = str(row.get("category") or "")
    rubric = [str(x) for x in (row.get("rubric") or [])]
    if cat == "event_ordering":
        rubric = [r if "should" in r.lower() else f"LLM response should mention: {r}" for r in rubric]
    if not rubric and row.get("gold_answers"):
        rubric = [f"LLM response should contain: {row['gold_answers'][0]}"]
    return rubric


def build_rubric_prompt(query: str, answer: str, rubric_item: str) -> str:
    return BEAM_RUBRIC_PROMPT.format(query=query, answer=answer, rubric_item=rubric_item) + JSON_SUFFIX


def clamp_rubric_score(raw: float) -> float:
    """Match AMB clamping thresholds onto {0.0, 0.5, 1.0}."""
    if raw >= 0.75:
        return 1.0
    if raw >= 0.25:
        return 0.5
    return 0.0


def parse_judge_json(content: str) -> tuple[float, str]:
    """Strictly extract {"score": number in [0, 1], "reason": str} from model output."""
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(content):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(content[idx:])
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        if "score" not in obj or "reason" not in obj:
            continue
        raw_score = obj["score"]
        # Reject bool explicitly because isinstance(True, int) is True in Python.
        if type(raw_score) not in (int, float) or not math.isfinite(raw_score) or not (0.0 <= raw_score <= 1.0):
            continue
        if not isinstance(obj["reason"], str):
            continue
        return clamp_rubric_score(float(raw_score)), obj["reason"].strip()
    raise ValueError(f"Judge response did not contain a valid rubric JSON object: {content[:200]!r}")


def validate_completion_response(data: dict[str, Any], *, max_tokens: int) -> tuple[str, str | None, dict[str, Any]]:
    """Validate completion response integrity; strictly reject truncated or empty outputs."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("Completion response missing choices")
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    usage = data.get("usage") or {}
    completion_tokens = int(usage.get("completion_tokens") or 0)

    if finish_reason == "length":
        raise TruncatedResponseError("Judge response truncated (finish_reason=length)")
    if finish_reason not in (None, "stop"):
        raise TruncatedResponseError(f"Judge response ended with unexpected finish_reason={finish_reason!r}")
    if max_tokens > 0 and completion_tokens >= max_tokens:
        raise TruncatedResponseError(
            f"Judge response hit completion token cap ({completion_tokens} >= {max_tokens})"
        )

    content = (choice.get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise TruncatedResponseError("Judge response returned empty content")
    return content.strip(), (str(data["model"]) if data.get("model") else None), usage


def build_judge_request_body(
    *,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    thinking: str | None = None,
    reasoning_effort: str | None = None,
    json_mode: bool = False,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if thinking and thinking != "omit":
        body["thinking"] = {"type": thinking}
    if reasoning_effort and reasoning_effort != "omit":
        body["reasoning_effort"] = reasoning_effort
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if extra_body:
        body.update(extra_body)
    return body


def call_judge_criterion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float = 0.1,
    max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS,
    thinking: str | None = None,
    reasoning_effort: str | None = None,
    json_mode: bool = False,
    extra_body: dict[str, Any] | None = None,
    timeout_s: float = 180.0,
    retries: int = 6,
) -> tuple[float, str, str | None, dict[str, Any]]:
    """Grade one rubric criterion with strict truncation rejection and categorized retries."""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    body = build_judge_request_body(
        model=model,
        prompt=prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        json_mode=json_mode,
        extra_body=extra_body,
    )
    raw_body = json.dumps(body).encode("utf-8")
    headers = completion_headers(api_key)

    last_err: Exception | None = None
    for attempt in range(max(1, retries)):
        req = urllib.request.Request(endpoint, data=raw_body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content, reported_model, usage = validate_completion_response(data, max_tokens=max_tokens)
            score, reason = parse_judge_json(content)
            return score, reason, reported_model, usage
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            if exc.code in (401, 402, 403):
                raise JudgeFatalError(f"Judge HTTP {exc.code}: {err_body}") from exc
            if exc.code == 400:
                raise JudgeFatalError(f"Judge HTTP 400 (check model/thinking/reasoning_effort params): {err_body}") from exc
            last_err = RuntimeError(f"Judge HTTP {exc.code}: {err_body}")
        except (
            urllib.error.URLError,
            TimeoutError,
            TruncatedResponseError,
            ValueError,
            KeyError,
            IndexError,
            json.JSONDecodeError,
        ) as exc:
            last_err = exc

        if attempt + 1 < retries:
            time.sleep(min(2**attempt, 30))
    raise RuntimeError(f"Judge call failed after {retries} attempts: {last_err}")


def grade_beam_question(
    row: dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float = 0.1,
    max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS,
    thinking: str | None = None,
    reasoning_effort: str | None = None,
    json_mode: bool = False,
    extra_body: dict[str, Any] | None = None,
    timeout_s: float = 180.0,
    retries: int = 6,
) -> dict[str, Any]:
    """Grade all rubric criteria for one BEAM question."""
    items = effective_rubric_items(row)
    criteria: list[dict[str, Any]] = []
    observed_models: set[str] = set()
    usage_totals = {"calls": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    for item in items:
        prompt = build_rubric_prompt(row["query"], row["answer"], item)
        score, reason, reported, usage = call_judge_criterion(
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            json_mode=json_mode,
            extra_body=extra_body,
            timeout_s=timeout_s,
            retries=retries,
        )
        if reported:
            observed_models.add(reported)
        usage_totals["calls"] += 1
        usage_totals["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        usage_totals["cached_tokens"] += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        usage_totals["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        usage_totals["reasoning_tokens"] += int(
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        )
        criteria.append({"score": score, "reason": reason})

    mean_score = sum(c["score"] for c in criteria) / len(criteria) if criteria else 0.0
    return {
        "score": mean_score,
        "criteria": criteria,
        "observed_models": sorted(observed_models),
        "usage": usage_totals,
    }


def rejudge_run(
    run_dir: Path,
    *,
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS,
    thinking: str | None = None,
    reasoning_effort: str | None = None,
    json_mode: bool = False,
    extra_body: dict[str, Any] | None = None,
    concurrency: int = 8,
    limit: int | None = None,
    categories: list[str] | None = None,
    timeout_s: float = 180.0,
    retries: int = 6,
) -> dict[str, Any]:
    """Re-judge archived answers from questions.jsonl.gz using an independent judge model.

    Per-question failures are captured in ``errors`` instead of discarding completed results.
    """
    resolved_url = (base_url or os.environ.get("JUDGE_BASE_URL") or "").strip()
    resolved_key = (api_key or os.environ.get("JUDGE_API_KEY") or "").strip()
    if not resolved_url or not resolved_key:
        raise ValueError("JUDGE_BASE_URL and JUDGE_API_KEY (or --base-url / --api-key) must be set")

    rows = load_questions_jsonl_gz(run_dir / "questions.jsonl.gz")
    if categories:
        allowed = set(categories)
        rows = [r for r in rows if r["category"] in allowed]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("No questions matched the specified filters")

    def worker(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        try:
            graded = grade_beam_question(
                row,
                base_url=resolved_url,
                api_key=resolved_key,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                thinking=thinking,
                reasoning_effort=reasoning_effort,
                json_mode=json_mode,
                extra_body=extra_body,
                timeout_s=timeout_s,
                retries=retries,
            )
            old_score = float(row["score"])
            new_score = float(graded["score"])
            return (
                "ok",
                {
                    "query_id": row["query_id"],
                    "category": row["category"],
                    "original_score": old_score,
                    "rejudged_score": new_score,
                    "delta": new_score - old_score,
                    "observed_models": graded["observed_models"],
                    "criteria": graded["criteria"],
                    "usage": graded["usage"],
                },
            )
        except Exception as exc:
            return (
                "error",
                {
                    "query_id": row["query_id"],
                    "category": row["category"],
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )

    graded_ok: list[dict[str, Any]] = []
    graded_err: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = [pool.submit(worker, r) for r in rows]
        for fut in as_completed(futs):
            status, payload = fut.result()
            if status == "ok":
                graded_ok.append(payload)
            else:
                graded_err.append(payload)

    graded_ok.sort(key=lambda x: str(x["query_id"]))
    graded_err.sort(key=lambda x: str(x["query_id"]))

    orig_mean = sum(g["original_score"] for g in graded_ok) / len(graded_ok) if graded_ok else None
    new_mean = sum(g["rejudged_score"] for g in graded_ok) / len(graded_ok) if graded_ok else None

    by_cat_orig: dict[str, list[float]] = defaultdict(list)
    by_cat_new: dict[str, list[float]] = defaultdict(list)
    for g in graded_ok:
        by_cat_orig[g["category"]].append(g["original_score"])
        by_cat_new[g["category"]].append(g["rejudged_score"])

    by_category = {
        cat: {
            "count": len(by_cat_new[cat]),
            "original_mean": sum(by_cat_orig[cat]) / len(by_cat_orig[cat]),
            "rejudged_mean": sum(by_cat_new[cat]) / len(by_cat_new[cat]),
            "delta": (sum(by_cat_new[cat]) - sum(by_cat_orig[cat])) / len(by_cat_new[cat]),
        }
        for cat in sorted(by_cat_new)
    }

    return {
        "amb_judge_commit": AMB_PINNED_COMMIT,
        "judge_model_requested": model,
        "judge_model": completion_model(model, Counter(s for g in graded_ok for s in g["observed_models"])),
        "params": {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "thinking": thinking,
            "reasoning_effort": reasoning_effort,
            "json_mode": json_mode,
        },
        "questions_planned": len(rows),
        "questions_evaluated": len(graded_ok),
        "questions_failed": len(graded_err),
        "original_mean": orig_mean,
        "rejudged_mean": new_mean,
        "delta": (new_mean - orig_mean) if (orig_mean is not None and new_mean is not None) else None,
        "by_category": by_category,
        "results": graded_ok,
        "errors": graded_err,
    }
