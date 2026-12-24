"""Configuration resolution: .env loading, YAML profile inheritance (`extends`), and CLI precedence."""

from __future__ import annotations

import json
import math
import os
import urllib.parse
from pathlib import Path
from typing import Any

import yaml

from .model_metadata import canonicalize_model
from .paths import repo_root, runner_dir
from .rejudge import DEFAULT_JUDGE_MAX_TOKENS
from .run_beam import DEFAULT_MEMORY_SYSTEM_PROMPT

DEFAULT_PROFILE_REF = "profiles/ragflow/memory/beam-100k-retrieve-m3-v1.yaml"
LEGACY_PROFILE_REF = "profiles/ragflow/memory/beam-100k-facts.yaml"
RETRIEVE_ENDPOINT = "POST /api/v1/memories/{id}/retrieve"

REQUIRED_INGEST_SERVER_REQUIREMENTS = {
    "RAGFLOW_MEMORY_INGEST_WRITE_TOPICS": True,
    "RAGFLOW_MEMORY_INGEST_WRITE_TRANSCRIPT": True,
    "RAGFLOW_MEMORY_GRAPH_WRITE_LINKS": True,
}
INGEST_EXTRACTION_TEMPERATURE = 0.1

_RETRIEVE_OVERRIDE_STRING_KEYS = {"arms", "boosts"}
_RETRIEVE_OVERRIDE_ENUM_KEYS = {
    "fusion": {"rrf", "weighted_sum"},
    "superseded_last": {"on", "off"},
}
_RETRIEVE_OVERRIDE_INT_KEYS = {"topic_quota", "overview_quota", "entity_quota", "raw_quota"}
_RETRIEVE_OVERRIDE_RATIO_KEYS = {"observation_quota", "evidence_floor"}
_MEMORY_MESSAGE_TYPES = {
    "raw",
    "memory_facts",
    "observation",
    "memory_topics",
    "memory_transcript",
    "entity",
    "link",
}
_THINKING_VALUES = {"enabled", "disabled", "adaptive"}
_REASONING_EFFORT_VALUES = {"low", "medium", "high", "xhigh", "max"}


def _parse_dotenv_line(line: str) -> tuple[str, str] | None:
    s = line.strip()
    if not s or s.startswith("#"):
        return None
    if s.startswith("export "):
        s = s[len("export ") :].strip()
    if "=" not in s:
        return None
    key, val = s.split("=", 1)
    key = key.strip()
    val = val.strip()
    if not key:
        return None
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        val = val[1:-1]
    return key, val


def load_dotenv_files(root: Path | None = None) -> list[Path]:
    """Load benchmark-runner/.env (and CWD .env if present) without overriding existing env vars."""
    root = root or repo_root()
    candidates = [Path.cwd() / ".env", runner_dir(root) / ".env"]
    loaded: list[Path] = []
    seen: set[Path] = set()
    for p in candidates:
        rp = p.resolve()
        if rp in seen or not rp.is_file():
            continue
        seen.add(rp)
        for line in rp.read_text(encoding="utf-8").splitlines():
            parsed = _parse_dotenv_line(line)
            if parsed is not None:
                k, v = parsed
                os.environ.setdefault(k, v)
        loaded.append(rp)
    return loaded


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if key == "extends":
            continue
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def resolve_profile_path(profile_ref: str | Path, root: Path | None = None) -> Path:
    root = root or repo_root()
    ref = Path(profile_ref)
    candidates = [
        ref,
        runner_dir(root) / ref,
        runner_dir(root) / "profiles" / ref,
        root / ref,
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(f"Profile YAML not found: {profile_ref}")


def load_profile(profile_ref: str | Path, root: Path | None = None) -> tuple[dict[str, Any], str]:
    """Load a profile YAML with recursive `extends:` inheritance and deep-merge."""
    root = root or repo_root()
    rdir = runner_dir(root).resolve()

    def _load(path: Path, stack: list[Path]) -> dict[str, Any]:
        rp = path.resolve()
        if rp in stack:
            chain = " -> ".join(p.name for p in [*stack, rp])
            raise ValueError(f"Cyclic profile inheritance detected: {chain}")
        raw = yaml.safe_load(rp.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Profile {rp} must be a YAML mapping")
        parent_ref = raw.get("extends")
        if not parent_ref:
            return {k: v for k, v in raw.items() if k != "extends"}
        parent_path = (rp.parent / str(parent_ref)).resolve()
        if not parent_path.is_file():
            parent_path = resolve_profile_path(str(parent_ref), root)
        parent = _load(parent_path, [*stack, rp])
        return _deep_merge(parent, raw)

    resolved_path = resolve_profile_path(profile_ref, root)
    data = _load(resolved_path, [])
    try:
        norm_ref = resolved_path.relative_to(rdir).as_posix()
    except ValueError:
        norm_ref = resolved_path.as_posix()
    return data, norm_ref


def _normalize_optional_toggle(value: str | None) -> str | None:
    if value is None or value == "omit":
        return None
    return value


def _pick(cli_val: Any, profile_val: Any, fallback: Any) -> Any:
    if cli_val is not None:
        return cli_val
    if profile_val is not None:
        return profile_val
    return fallback


def _parse_extra_body(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    val = json.loads(raw)
    if not isinstance(val, dict):
        raise ValueError("extra_body must be a JSON object")
    return val


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_non_negative_int(name: str, value: Any) -> int:
    if not _is_int(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _require_unit_interval(name: str, value: Any) -> float:
    if not _is_number(value) or not (0.0 <= float(value) <= 1.0):
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    return float(value)


def validate_retrieve_overrides(raw: Any, *, prefix: str = "retrieve.overrides") -> dict[str, Any] | None:
    """Validate the public Retrieve `overrides` whitelist without dropping explicit zeroes."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{prefix} must be a mapping")
    result: dict[str, Any] = {}
    for key in sorted(raw):
        if not isinstance(key, str):
            raise ValueError(f"{prefix} keys must be strings")
        value = raw[key]
        if key in _RETRIEVE_OVERRIDE_STRING_KEYS:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{prefix}.{key} must be a non-empty string")
            result[key] = value.strip()
        elif key in _RETRIEVE_OVERRIDE_ENUM_KEYS:
            if not isinstance(value, str):
                raise ValueError(f"{prefix}.{key} must be a string")
            normalized = value.strip().lower()
            choices = _RETRIEVE_OVERRIDE_ENUM_KEYS[key]
            if normalized not in choices:
                raise ValueError(f"{prefix}.{key} must be one of {', '.join(sorted(choices))}")
            result[key] = normalized
        elif key in _RETRIEVE_OVERRIDE_INT_KEYS:
            result[key] = _require_non_negative_int(f"{prefix}.{key}", value)
        elif key in _RETRIEVE_OVERRIDE_RATIO_KEYS:
            result[key] = _require_unit_interval(f"{prefix}.{key}", value)
        else:
            raise ValueError(f"{prefix}.{key} is not a supported override")
    return result


def validate_retrieve_types(raw: Any, *, prefix: str = "retrieve.types") -> list[str] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise ValueError(f"{prefix} must be a list of memory message type strings")
    if not raw:
        return None
    seen: set[str] = set()
    result: list[str] = []
    for item in raw:
        if item not in _MEMORY_MESSAGE_TYPES:
            raise ValueError(f"{prefix} contains unsupported memory type: {item!r}")
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def validate_server_requirements(raw: Any) -> dict[str, bool]:
    if not isinstance(raw, dict):
        raise ValueError("pipeline.ingest.server_requirements must be a mapping")
    if set(raw.keys()) != set(REQUIRED_INGEST_SERVER_REQUIREMENTS.keys()):
        raise ValueError(
            "pipeline.ingest.server_requirements must declare exactly: "
            + ", ".join(sorted(REQUIRED_INGEST_SERVER_REQUIREMENTS))
        )
    result: dict[str, bool] = {}
    for key in sorted(REQUIRED_INGEST_SERVER_REQUIREMENTS):
        value = raw[key]
        if value is not True:
            raise ValueError(f"pipeline.ingest.server_requirements.{key} must be true")
        result[key] = True
    return result


def normalize_profile_config(profile: dict[str, Any]) -> dict[str, Any]:
    """Normalize a profile into the exact pipeline shape recorded in manifests."""
    pipe = profile.get("pipeline") or {}
    ing = pipe.get("ingest") or {}
    ret = pipe.get("retrieve") or {}
    ans = pipe.get("answer") or {}
    jdg = pipe.get("judge") or {}

    if "extra" in ret:
        raise ValueError("pipeline.retrieve.extra is no longer supported; use the explicit retrieve.overrides whitelist")

    memory_types_raw = ing.get("memory_types", ["memory_facts"])
    if not isinstance(memory_types_raw, list) or any(not isinstance(mt, str) for mt in memory_types_raw):
        raise ValueError("pipeline.ingest.memory_types must be a list of strings")
    temperature = ing.get("temperature")
    if not _is_number(temperature) or abs(float(temperature) - INGEST_EXTRACTION_TEMPERATURE) > 1e-12:
        raise ValueError(f"pipeline.ingest.temperature must be {INGEST_EXTRACTION_TEMPERATURE}")
    batch_chars = _require_non_negative_int("pipeline.ingest.batch_chars", ing.get("batch_chars", 0))
    system_prompt = str(ing.get("system_prompt") or DEFAULT_MEMORY_SYSTEM_PROMPT).strip()
    ingest_models = ing.get("models") or {}
    ingest = {
        "strategy": str(ing.get("strategy") or "full_session"),
        "batch_chars": batch_chars,
        "isolation": str(ing.get("isolation") or "one_memory_per_conversation"),
        "memory_types": list(memory_types_raw),
        "system_prompt": system_prompt,
        "temperature": float(temperature),
        "server_requirements": validate_server_requirements(ing.get("server_requirements")),
        "models": {
            "extract": canonicalize_model(ingest_models.get("extract")),
            "consolidate": canonicalize_model(ingest_models.get("consolidate")),
            "embedding": canonicalize_model(ingest_models.get("embedding")),
        },
    }

    endpoint = ret.get("endpoint")
    if endpoint != RETRIEVE_ENDPOINT:
        raise ValueError(f"pipeline.retrieve.endpoint must be {RETRIEVE_ENDPOINT!r}")
    top_n = ret.get("top_n", 60)
    if not _is_int(top_n) or top_n <= 0:
        raise ValueError("pipeline.retrieve.top_n must be a positive integer")
    similarity = ret.get("similarity_threshold")
    if similarity is not None:
        similarity = _require_unit_interval("pipeline.retrieve.similarity_threshold", similarity)
    keyword_weight = ret.get("keyword_weight")
    if keyword_weight is not None:
        keyword_weight = _require_unit_interval("pipeline.retrieve.keyword_weight", keyword_weight)
    raw_limit = ret.get("raw_agent_char_limit")
    if raw_limit is not None:
        raw_limit = _require_non_negative_int("pipeline.retrieve.raw_agent_char_limit", raw_limit)
    context_limit = ret.get("context_token_limit")
    if context_limit is not None:
        context_limit = _require_non_negative_int("pipeline.retrieve.context_token_limit", context_limit)
    overrides = validate_retrieve_overrides(ret.get("overrides")) if "overrides" in ret else None
    types = validate_retrieve_types(ret.get("types")) if "types" in ret else None
    retrieve: dict[str, Any] = {
        "endpoint": endpoint,
        "top_n": top_n,
        "similarity_threshold": similarity,
        "keyword_weight": keyword_weight,
        "raw_agent_char_limit": raw_limit,
        "context_token_limit": context_limit,
        "rerank_model": canonicalize_model(ret.get("rerank_model")),
        "decision_model": canonicalize_model(ret.get("decision_model")),
        "query_date_policy": str(ret.get("query_date_policy") or "last_time_anchor_midnight"),
        "token_counter": str(ret.get("token_counter") or "cl100k_base"),
    }
    if overrides is not None:
        retrieve["overrides"] = overrides
    if types is not None:
        retrieve["types"] = types

    def _completion_stage(stage: dict[str, Any], *, require_stream: bool) -> dict[str, Any]:
        model = stage.get("model") or {}
        params = stage.get("params") or {}
        if not model.get("canonical_model"):
            raise ValueError("completion stage model.canonical_model is required")
        temperature_raw = params.get("temperature")
        if temperature_raw is None or not _is_number(temperature_raw):
            raise ValueError("completion stage temperature must be a number")
        temperature_val = _require_unit_interval("completion stage temperature", temperature_raw)
        thinking = _normalize_optional_toggle(params.get("thinking"))
        if thinking is not None and thinking not in _THINKING_VALUES:
            raise ValueError(f"unsupported thinking value: {thinking!r}")
        effort = _normalize_optional_toggle(params.get("reasoning_effort"))
        if effort is not None and effort not in _REASONING_EFFORT_VALUES:
            raise ValueError(f"unsupported reasoning_effort value: {effort!r}")
        stream_raw = params.get("stream", False)
        if not isinstance(stream_raw, bool):
            raise ValueError("completion stage stream must be a boolean")
        if require_stream and stream_raw is not True:
            raise ValueError("answer params.stream must be true")
        output_max = params.get("output_max_tokens")
        if output_max is not None:
            output_max = _require_non_negative_int("completion stage output_max_tokens", output_max)
        return {
            "model": {
                "canonical_model": str(model.get("canonical_model")),
                "model_version": model.get("model_version"),
                "protocol": str(model.get("protocol") or "openai-compatible"),
            },
            "params": {
                "temperature": temperature_val,
                "thinking": thinking,
                "reasoning_effort": effort,
                "stream": stream_raw,
                "output_max_tokens": output_max,
            },
        }

    answer_stage = _completion_stage(ans, require_stream=True)
    answer = {
        "prompt_path": ans.get("prompt_path"),
        "prompt_sha256": ans.get("prompt_sha256"),
        "append_memory_system_prompt": bool(ans.get("append_memory_system_prompt", True)),
        **answer_stage,
    }
    judge_stage = _completion_stage(jdg, require_stream=False)
    judge = {
        "evaluator": str(jdg.get("evaluator") or "amb"),
        "evaluator_repo": jdg.get("evaluator_repo"),
        "evaluator_commit": jdg.get("evaluator_commit"),
        "algorithm": str(jdg.get("algorithm") or "amb_beam_rubric_v1"),
        **judge_stage,
    }
    suite = str(profile.get("suite") or "memory/beam#100k")
    suite_ref = f"suites/{suite.split('#', 1)[0]}.yaml"
    return {
        "system": str(profile.get("system") or "ragflow"),
        "mode": str(profile.get("mode") or "facts"),
        "suite_ref": suite_ref,
        "ingest": ingest,
        "retrieve": retrieve,
        "answer": answer,
        "judge": judge,
    }


def resolve_rejudge_config(args: Any, root: Path | None = None) -> dict[str, Any]:
    """Resolve effective rejudge configuration (CLI > Env > --profile YAML > safe defaults)."""
    root = root or repo_root()
    profile: dict[str, Any] = {}
    profile_ref: str | None = None
    if getattr(args, "profile", None):
        profile, profile_ref = load_profile(args.profile, root)

    jdg = (profile.get("pipeline") or {}).get("judge") or {}
    jdg_model_cfg = jdg.get("model") or {}
    jdg_params = jdg.get("params") or {}

    base_url_env = jdg_model_cfg.get("base_url_env") or "JUDGE_BASE_URL"
    api_key_env = jdg_model_cfg.get("api_key_env") or "JUDGE_API_KEY"

    model = _pick(args.judge_model, jdg_model_cfg.get("canonical_model"), None)
    if not model:
        raise ValueError("--judge-model is required (or supply --profile defining pipeline.judge.model)")

    thinking_raw = _pick(args.thinking, jdg_params.get("thinking"), None)
    effort_raw = _pick(args.reasoning_effort, jdg_params.get("reasoning_effort"), None)

    return {
        "profile_ref": profile_ref,
        "model": model,
        "base_url": _pick(args.base_url, os.environ.get(base_url_env) or os.environ.get("JUDGE_BASE_URL"), None),
        "api_key": _pick(args.api_key, os.environ.get(api_key_env) or os.environ.get("JUDGE_API_KEY"), None),
        "temperature": float(_pick(args.temperature, jdg_params.get("temperature"), 0.1)),
        "max_tokens": int(_pick(args.max_tokens, jdg_params.get("output_max_tokens"), DEFAULT_JUDGE_MAX_TOKENS)),
        "thinking": _normalize_optional_toggle(thinking_raw),
        "reasoning_effort": _normalize_optional_toggle(effort_raw),
        "json_mode": bool(_pick(args.json_mode, jdg_params.get("json_mode"), False)),
        "extra_body": _parse_extra_body(args.extra_body) or jdg_params.get("extra_body"),
        "concurrency": int(args.concurrency),
        "timeout_s": float(args.timeout),
        "retries": int(args.retries),
    }


def _canonical_base_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url.strip())
    return urllib.parse.urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), parts.query, "")
    )


def resolve_run_beam_config(args: Any, root: Path | None = None) -> dict[str, Any]:
    """Resolve effective run-beam configuration (CLI > Env > --profile YAML > safe defaults)."""
    root = root or repo_root()
    requested_profile = getattr(args, "profile", None)
    if requested_profile:
        profile, profile_ref = load_profile(requested_profile, root)
    else:
        profile, profile_ref = load_profile(DEFAULT_PROFILE_REF, root)

    pipe = profile.get("pipeline") or {}
    ing = pipe.get("ingest") or {}
    ret = pipe.get("retrieve") or {}
    ans = pipe.get("answer") or {}
    jdg = pipe.get("judge") or {}

    raw_endpoint = str(ret.get("endpoint") or "").strip()
    if (
        profile_ref == LEGACY_PROFILE_REF
        or raw_endpoint.upper().startswith("GET ")
        or "/facts" in raw_endpoint
    ):
        raise ValueError(
            "Legacy profile "
            f"{profile_ref!r} is retained for historical archives only. "
            "Online reproduction of the legacy benchmark uses the pinned Git guide at "
            "commit be2e417ef4d05ee01621e594f3c5ad937928b742 (see results/memory/beam/README.md); "
            f"use {DEFAULT_PROFILE_REF} for the current runner."
        )

    normalized = normalize_profile_config(profile)
    normalized_ingest = normalized["ingest"]
    normalized_retrieve = normalized["retrieve"]
    normalized_answer = normalized["answer"]
    normalized_judge = normalized["judge"]

    ans_model_cfg = ans.get("model") or {}
    ans_params = ans.get("params") or {}
    jdg_model_cfg = jdg.get("model") or {}
    jdg_params = jdg.get("params") or {}

    ans_url_env = ans_model_cfg.get("base_url_env") or "ANSWER_BASE_URL"
    ans_key_env = ans_model_cfg.get("api_key_env") or "ANSWER_API_KEY"
    jdg_url_env = jdg_model_cfg.get("base_url_env") or "JUDGE_BASE_URL"
    jdg_key_env = jdg_model_cfg.get("api_key_env") or "JUDGE_API_KEY"

    answer_base_url = (args.answer_base_url or os.environ.get(ans_url_env) or os.environ.get("ANSWER_BASE_URL") or "").strip()
    answer_api_key = (args.answer_api_key or os.environ.get(ans_key_env) or os.environ.get("ANSWER_API_KEY") or "").strip()
    explicit_judge_url = (args.judge_base_url or os.environ.get(jdg_url_env) or os.environ.get("JUDGE_BASE_URL") or "").strip()
    judge_base_url = explicit_judge_url or answer_base_url
    same_endpoint = bool(answer_base_url) and (
        _canonical_base_url(judge_base_url) == _canonical_base_url(answer_base_url)
    )
    explicit_judge_key = (args.judge_api_key or os.environ.get(jdg_key_env) or os.environ.get("JUDGE_API_KEY") or "").strip()
    # Never send answer provider's API key to a different judge service URL.
    judge_api_key = explicit_judge_key or (answer_api_key if same_endpoint else "")

    answer_model = _pick(args.answer_model, ans_model_cfg.get("canonical_model"), None)
    if not answer_model:
        raise ValueError("--answer-model is required (or supply --profile defining pipeline.answer.model)")
    judge_model = _pick(args.judge_model, jdg_model_cfg.get("canonical_model"), answer_model)

    top_n = _pick(args.top_n, normalized_retrieve["top_n"], 60)
    if not _is_int(top_n) or top_n <= 0:
        raise ValueError("top_n must be a positive integer")
    ctx_limit_raw = normalized_retrieve.get("context_token_limit")
    max_tokens = _pick(args.max_tokens, 0 if ctx_limit_raw is None else ctx_limit_raw, 0)
    if not _is_int(max_tokens) or max_tokens < 0:
        raise ValueError("max_tokens must be a non-negative integer (0 = unlimited)")
    raw_limit_raw = normalized_retrieve.get("raw_agent_char_limit")
    raw_agent_chars = _pick(args.raw_agent_chars, 0 if raw_limit_raw is None else raw_limit_raw, 0)
    if not _is_int(raw_agent_chars) or raw_agent_chars < 0:
        raise ValueError("raw_agent_chars must be a non-negative integer (0 = unabridged)")

    similarity = _pick(args.similarity_threshold, normalized_retrieve.get("similarity_threshold"), None)
    if similarity is not None:
        similarity = _require_unit_interval("similarity_threshold", similarity)
    keywords_weight = _pick(args.keywords_similarity_weight, normalized_retrieve.get("keyword_weight"), None)
    if keywords_weight is not None:
        keywords_weight = _require_unit_interval("keywords_similarity_weight", keywords_weight)

    cli_overrides = getattr(args, "retrieve_overrides", None)
    if cli_overrides is not None:
        try:
            parsed_overrides = json.loads(cli_overrides) if isinstance(cli_overrides, str) else cli_overrides
        except json.JSONDecodeError as exc:
            raise ValueError(f"--retrieve-overrides must be valid JSON: {exc}") from exc
        retrieve_overrides = validate_retrieve_overrides(parsed_overrides, prefix="--retrieve-overrides")
    else:
        retrieve_overrides = normalized_retrieve.get("overrides")
    retrieve_types = normalized_retrieve.get("types")

    stream_val = normalized_answer["params"]["stream"]
    if args.stream is not None:
        stream_val = bool(args.stream)
    thinking_val = normalized_answer["params"]["thinking"]
    if args.answer_thinking is not None:
        thinking_val = _normalize_optional_toggle(args.answer_thinking)
    effort_val = normalized_answer["params"]["reasoning_effort"]
    if args.answer_reasoning_effort is not None:
        effort_val = _normalize_optional_toggle(args.answer_reasoning_effort)
    answer_max_tokens = _pick(args.answer_max_tokens, normalized_answer["params"]["output_max_tokens"], None)
    if answer_max_tokens is not None:
        answer_max_tokens = _require_non_negative_int("answer_max_tokens", answer_max_tokens)

    judge_thinking_val = normalized_judge["params"]["thinking"]
    if args.judge_thinking is not None:
        judge_thinking_val = _normalize_optional_toggle(args.judge_thinking)
    judge_effort_val = normalized_judge["params"]["reasoning_effort"]
    if args.judge_reasoning_effort is not None:
        judge_effort_val = _normalize_optional_toggle(args.judge_reasoning_effort)
    judge_max_tokens = int(_pick(args.judge_max_tokens, normalized_judge["params"]["output_max_tokens"], DEFAULT_JUDGE_MAX_TOKENS))
    if judge_max_tokens <= 0:
        raise ValueError("judge_max_tokens must be a positive integer")

    batch_chars = _pick(args.batch_chars, normalized_ingest["batch_chars"], 0)
    batch_chars = _require_non_negative_int("batch_chars", batch_chars)

    return {
        "profile_ref": profile_ref,
        "profile_ingest_models": dict(normalized_ingest["models"]),
        "profile_memory_types": list(normalized_ingest["memory_types"]),
        "profile_rerank_model": normalized_retrieve["rerank_model"],
        "profile_decision_model": normalized_retrieve["decision_model"],
        "ragflow_base_url": (args.ragflow_url or os.environ.get("RAGFLOW_BASE_URL") or "").strip(),
        "ragflow_api_key": (args.ragflow_api_key or os.environ.get("RAGFLOW_API_KEY") or "").strip(),
        "llm_id": args.llm_id or os.environ.get("RAGFLOW_LLM_ID") or None,
        "embd_id": args.embd_id or os.environ.get("RAGFLOW_EMBD_ID") or None,
        "rerank_id": args.rerank_id or os.environ.get("RAGFLOW_RERANK_ID") or None,
        "decision_id": args.decision_id or None,
        "memory_system_prompt": normalized_ingest["system_prompt"],
        "batch_chars": batch_chars,
        "ingest_temperature": normalized_ingest["temperature"],
        "server_requirements": dict(normalized_ingest["server_requirements"]),
        "retrieve_endpoint": normalized_retrieve["endpoint"],
        "retrieve_overrides": retrieve_overrides,
        "retrieve_types": retrieve_types,
        "top_n": top_n,
        "max_tokens": max_tokens,
        "raw_agent_chars": raw_agent_chars,
        "similarity_threshold": similarity,
        "keywords_similarity_weight": keywords_weight,
        "prompt_path": _pick(args.prompt_path, normalized_answer.get("prompt_path"), "prompts/memory/beam/facts-answer-v1.txt"),
        "answer_base_url": answer_base_url,
        "answer_api_key": answer_api_key,
        "answer_model": answer_model,
        "answer_temperature": float(_pick(args.answer_temperature, normalized_answer["params"]["temperature"], 0.0)),
        "answer_stream": stream_val,
        "answer_max_tokens": answer_max_tokens,
        "answer_thinking": thinking_val,
        "answer_reasoning_effort": effort_val,
        "answer_extra_body": _parse_extra_body(args.answer_extra_body) or ans_params.get("extra_body"),
        "judge_base_url": judge_base_url,
        "judge_api_key": judge_api_key,
        "judge_model": judge_model,
        "judge_temperature": float(_pick(args.judge_temperature, normalized_judge["params"]["temperature"], 0.1)),
        "judge_max_tokens": judge_max_tokens,
        "judge_thinking": judge_thinking_val,
        "judge_reasoning_effort": judge_effort_val,
        "judge_json_mode": bool(_pick(args.judge_json_mode, jdg_params.get("json_mode"), False)),
        "judge_extra_body": _parse_extra_body(args.judge_extra_body) or jdg_params.get("extra_body"),
    }
