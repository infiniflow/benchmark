"""Public model labels for archives. Never use them to rewrite API requests."""

from __future__ import annotations

import re
from collections import Counter

_FLASH = "deepseek-ai/DeepSeek-V4.1-Flash"
_FLASH_ID = re.compile(
    r"(?:deepseek-ai/)?deepseek-v4[.-]1-flash(?:-(?:26)?([0-9]{4}))?", re.IGNORECASE
)
_ALIASES = {
    "text-embedding-v4": "Alibaba/text-embedding-v4",
    "qwen3-rerank": "Qwen/Qwen3-Reranker",
}


def model_parts(raw: str | None) -> tuple[str | None, str | None]:
    """Split a model ID into its public name and a recognized release, if present."""
    name = (raw or "").split("@", 1)[0].strip()
    match = _FLASH_ID.fullmatch(name)
    if match:
        return _FLASH, match.group(1)
    return name or None, None


def canonicalize_model(raw: str | None) -> str | None:
    """Keep the release on a RAGFlow binding while removing its local instance."""
    name, version = model_parts(raw)
    if version:
        return f"{name}-{version}"
    return _ALIASES.get(name, name) if name else None


def completion_model(requested: str | None, snapshots: Counter[str]) -> dict[str, str | None]:
    """Resolve a release per role. Dated responses take priority over the request."""
    name, version = model_parts(requested)
    snapshot = snapshots.most_common(1)[0][0] if snapshots else None
    if name == _FLASH:
        observed = {v for model in snapshots if (v := model_parts(model)[1])}
        if observed:
            version = next(iter(observed)) if len(observed) == 1 else None
    return {
        "canonical_model": name,
        "model_version": version,
        "model_snapshot": snapshot,
        "protocol": "openai-compatible",
    }
