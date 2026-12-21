"""Configuration resolution: .env loading, YAML profile inheritance (`extends`), and CLI precedence."""

from __future__ import annotations

import json
import os
import urllib.parse
from pathlib import Path
from typing import Any

import yaml

from .paths import repo_root, runner_dir
from .rejudge import DEFAULT_JUDGE_MAX_TOKENS
from .run_beam import DEFAULT_MEMORY_SYSTEM_PROMPT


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
    profile: dict[str, Any] = {}
    profile_ref = "profiles/ragflow/memory/beam-100k-facts.yaml"
    if getattr(args, "profile", None):
        profile, profile_ref = load_profile(args.profile, root)

    pipe = profile.get("pipeline") or {}
    ing = pipe.get("ingest") or {}
    ret = pipe.get("retrieve") or {}
    ans = pipe.get("answer") or {}
    jdg = pipe.get("judge") or {}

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

    ctx_limit_from_profile = ret.get("context_token_limit")
    raw_limit_from_profile = ret.get("raw_agent_char_limit")

    stream_val = True
    if args.stream is not None:
        stream_val = bool(args.stream)
    elif ans_params.get("stream") is not None:
        stream_val = bool(ans_params["stream"])

    return {
        "profile_ref": profile_ref,
        "ragflow_base_url": (args.ragflow_url or os.environ.get("RAGFLOW_BASE_URL") or "").strip(),
        "ragflow_api_key": (args.ragflow_api_key or os.environ.get("RAGFLOW_API_KEY") or "").strip(),
        "llm_id": args.llm_id or os.environ.get("RAGFLOW_LLM_ID") or None,
        "embd_id": args.embd_id or os.environ.get("RAGFLOW_EMBD_ID") or None,
        "rerank_id": args.rerank_id or os.environ.get("RAGFLOW_RERANK_ID") or None,
        "profile_rerank_model": ret.get("rerank_model"),
        "decision_id": args.decision_id or None,
        "memory_system_prompt": _pick(None, ing.get("system_prompt"), DEFAULT_MEMORY_SYSTEM_PROMPT),
        "batch_chars": int(_pick(args.batch_chars, ing.get("batch_chars"), 0)),
        "top_n": int(_pick(args.top_n, ret.get("top_n"), 60)),
        "max_tokens": int(_pick(args.max_tokens, 0 if ctx_limit_from_profile is None else ctx_limit_from_profile, 0)),
        "raw_agent_chars": int(
            _pick(args.raw_agent_chars, 0 if raw_limit_from_profile is None else raw_limit_from_profile, 0)
        ),
        "similarity_threshold": _pick(args.similarity_threshold, ret.get("similarity_threshold"), None),
        "keywords_similarity_weight": _pick(args.keywords_similarity_weight, ret.get("keyword_weight"), None),
        "extra_query_params": dict(ret.get("extra") or {}),
        "prompt_path": _pick(args.prompt_path, ans.get("prompt_path"), "prompts/memory/beam/facts-answer-v1.txt"),
        "answer_base_url": answer_base_url,
        "answer_api_key": answer_api_key,
        "answer_model": answer_model,
        "answer_temperature": float(_pick(args.answer_temperature, ans_params.get("temperature"), 0.0)),
        "answer_stream": stream_val,
        "answer_max_tokens": _pick(args.answer_max_tokens, ans_params.get("output_max_tokens"), None),
        "answer_thinking": _normalize_optional_toggle(_pick(args.answer_thinking, ans_params.get("thinking"), None)),
        "answer_reasoning_effort": _normalize_optional_toggle(
            _pick(args.answer_reasoning_effort, ans_params.get("reasoning_effort"), None)
        ),
        "answer_extra_body": _parse_extra_body(args.answer_extra_body) or ans_params.get("extra_body"),
        "judge_base_url": judge_base_url,
        "judge_api_key": judge_api_key,
        "judge_model": judge_model,
        "judge_temperature": float(_pick(args.judge_temperature, jdg_params.get("temperature"), 0.1)),
        "judge_max_tokens": int(_pick(args.judge_max_tokens, jdg_params.get("output_max_tokens"), DEFAULT_JUDGE_MAX_TOKENS)),
        "judge_thinking": _normalize_optional_toggle(_pick(args.judge_thinking, jdg_params.get("thinking"), None)),
        "judge_reasoning_effort": _normalize_optional_toggle(
            _pick(args.judge_reasoning_effort, jdg_params.get("reasoning_effort"), None)
        ),
        "judge_json_mode": bool(_pick(args.judge_json_mode, jdg_params.get("json_mode"), False)),
        "judge_extra_body": _parse_extra_body(args.judge_extra_body) or jdg_params.get("extra_body"),
    }
