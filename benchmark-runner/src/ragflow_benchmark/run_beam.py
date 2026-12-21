"""Self-contained end-to-end BEAM-100K Facts runner for RAGFlow.

Executes the complete pipeline against any RAGFlow server and OpenAI-compatible LLMs:
  1. Load BEAM-100K conversations (local JSON or Hugging Face parquet) and filter
     conversations to only those referenced by the selected queries
  2. Create per-conversation RAGFlow Memories and submit ALL session batches first
     so backend extraction/consolidation workers run concurrently across memories
     (or validate and reuse existing IDs via --reuse-memory)
  3. Wait for all memories to finish extraction and consolidation (`failed_rows == 0`)
  4. Recall -> Answer -> Judge concurrently, persisting each stage independently to
     `checkpoints.sqlite3` so interrupted runs resume without losing completed work
  5. Write verifiable manifest.json, summary.json, and questions.jsonl.gz
"""

from __future__ import annotations

import ast
import calendar
import hashlib
import json
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .metrics import (
    canonical_questions_sha256,
    percentile,
    prompt_sha256,
    recompute_beam_metrics,
    sha256_file,
    write_questions_jsonl_gz,
)
from .model_metadata import canonicalize_model, completion_model
from .paths import repo_root
from .rejudge import (
    AMB_PINNED_COMMIT,
    DEFAULT_JUDGE_MAX_TOKENS,
    JudgeFatalError,
    TruncatedResponseError,
    completion_headers,
    grade_beam_question,
    validate_completion_response,
)

HF_BEAM_100K_PARQUET = (
    "https://huggingface.co/datasets/Mohammadta/BEAM/resolve/main/data/100K-00000-of-00001.parquet"
)
DEFAULT_MEMORY_SYSTEM_PROMPT = (
    "Long-term conversational memory storing factual knowledge, timelines, and "
    "preferences from user-assistant sessions."
)
ANSWER_FIELDS = ("ideal_response", "answer", "expected_answer", "expected", "gold_answer", "reference")
DEFAULT_WAIT_TIMEOUT_S = 21_600.0
DEFAULT_LLM_TIMEOUT_S = 540.0

# ── Lazy tokenizer (never touches network during module import / offline verify) ──

_ENCODER_LOCK = threading.Lock()
_ENCODER_INITIALIZED = False
_ENCODER: Any = None
_TOKEN_COUNTER_NAME = "cl100k_base"


def _ensure_encoder() -> tuple[Any, str]:
    global _ENCODER_INITIALIZED, _ENCODER, _TOKEN_COUNTER_NAME
    if _ENCODER_INITIALIZED:
        return _ENCODER, _TOKEN_COUNTER_NAME
    with _ENCODER_LOCK:
        if _ENCODER_INITIALIZED:
            return _ENCODER, _TOKEN_COUNTER_NAME
        try:
            import tiktoken

            _ENCODER = tiktoken.get_encoding("cl100k_base")
            _TOKEN_COUNTER_NAME = "cl100k_base"
        except Exception:
            _ENCODER = None
            _TOKEN_COUNTER_NAME = "chars_div_4"
        _ENCODER_INITIALIZED = True
        return _ENCODER, _TOKEN_COUNTER_NAME


def count_tokens(text: str) -> int:
    enc, _ = _ensure_encoder()
    if enc is not None:
        return len(enc.encode(text or ""))
    return len(text or "") // 4


def active_token_counter() -> str:
    _, name = _ensure_encoder()
    return name


# ── Staged SQLite checkpoint store (gitignored; enables lossless resume) ───────

class RunCheckpointStore:
    """Thread-safe SQLite checkpoint store persisting ingest, retrieval, answer, and judgment stages."""

    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30.0)
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS stage_cache ("
                "stage TEXT NOT NULL, item_key TEXT NOT NULL, fingerprint TEXT NOT NULL, "
                "payload TEXT NOT NULL, PRIMARY KEY (stage, item_key))"
            )

    def get(self, stage: str, item_key: str, *, fingerprint: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT fingerprint, payload FROM stage_cache WHERE stage=? AND item_key=?",
                (stage, item_key),
            ).fetchone()
        if not row:
            return None
        if fingerprint is not None and row[0] != fingerprint:
            return None
        return json.loads(row[1])

    def put(self, stage: str, item_key: str, payload: dict[str, Any], *, fingerprint: str = "") -> None:
        blob = json.dumps(payload, ensure_ascii=False)
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO stage_cache (stage, item_key, fingerprint, payload) VALUES (?, ?, ?, ?)",
                (stage, item_key, fingerprint, blob),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _fingerprint(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


# ── BEAM date parsing & dataset helpers ────────────────────────────────────────

_MONTHS = {calendar.month_abbr[i].lower(): i for i in range(1, 13)}
_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})(?:[ t]\d{1,2}:\d{2}(?::\d{2})?)?")
_MD = re.compile(r"\b([a-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b", re.I)
_DM = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]{3,9})\.?(?:,?\s+(\d{4}))?\b", re.I)
_RANGE = re.compile(r"\s+(?:to|through|until)\s+|–|—|\s+-\s+")
_DAY = re.compile(r"^(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?$", re.I)
_PREFIX = (
    "the week of", "week of", "by", "on", "before", "after",
    "from", "starting", "due", "around", "during", "in", "at",
)
_FMT = "%Y-%m-%d %H:%M:%S"


def parse_time_anchor(anchor: Any) -> datetime:
    normalized = re.sub(
        r"\s+", " ", str(anchor or "").strip().replace("_", " ").replace("-", " ").replace(",", " ")
    )
    for fmt in ("%B %d %Y", "%b %d %Y", "%Y %m %d", "%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(normalized, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    raise ValueError(f"Unrecognized BEAM time_anchor: {anchor!r}")


def last_beam_query_date(conversation_row: dict[str, Any]) -> str:
    """Return the last valid session time_anchor formatted as YYYY-MM-DD 00:00:00."""
    for session in reversed(conversation_row.get("chat") or []):
        for turn in session:
            anchor = (turn or {}).get("time_anchor")
            if not anchor or str(anchor).strip().lower() == "none":
                continue
            try:
                return parse_time_anchor(anchor).strftime("%Y-%m-%d 00:00:00")
            except ValueError:
                continue
    return ""


def prepare_session_batches(
    conversation_row: dict[str, Any], *, batch_chars: int = 0
) -> tuple[list[tuple[int, int, list[dict[str, str]]]], int]:
    """Convert a BEAM conversation into session-aligned POST /messages payloads."""
    batches: list[tuple[int, int, list[dict[str, str]]]] = []
    total_pairs = 0
    for session_idx, session in enumerate(conversation_row.get("chat") or [], 1):
        first_anchor = next(
            (
                t.get("time_anchor")
                for t in session
                if (t or {}).get("time_anchor") and str(t.get("time_anchor")) != "None"
            ),
            None,
        )
        turns: list[dict[str, str]] = []
        for offset in range(0, len(session), 2):
            pair = session[offset : offset + 2]
            if len(pair) != 2:
                raise ValueError(f"Odd turn count in session {session_idx} at offset {offset}")
            u, a = pair
            if (u.get("role"), a.get("role")) != ("user", "assistant"):
                raise ValueError(f"Unexpected turn pair roles at session {session_idx}, offset {offset}")
            turn_anchor = parse_time_anchor(u.get("time_anchor") or first_anchor)
            turns.append(
                {
                    "user_input": str(u["content"]),
                    "agent_response": str(a["content"]),
                    "conversation_at": (turn_anchor + timedelta(seconds=offset)).isoformat(),
                }
            )
            total_pairs += 1
        if batch_chars <= 0:
            if turns:
                batches.append((session_idx, 1, turns))
            continue
        batch: list[dict[str, str]] = []
        size = 0
        batch_idx = 0
        for pair_msg in turns:
            cost = len(pair_msg["user_input"]) + len(pair_msg["agent_response"]) + 64
            if batch and size + cost > batch_chars:
                batch_idx += 1
                batches.append((session_idx, batch_idx, batch))
                batch, size = [], 0
            batch.append(pair_msg)
            size += cost
        if batch:
            batches.append((session_idx, batch_idx + 1, batch))
    return batches, total_pairs


def _parse_rubric(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except (ValueError, SyntaxError):
            pass
        return [raw]
    return []


def extract_beam_queries(
    conversations: list[dict[str, Any]],
    *,
    categories: list[str] | None = None,
    max_questions_per_conv: int | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Extract BEAM probing questions matching AMB query_id, gold_answers, and rubric conventions."""
    allowed = set(categories) if categories else None
    out: list[dict[str, Any]] = []
    for conv in conversations:
        cid = str(conv["conversation_id"])
        probing = conv.get("probing_questions") or {}
        if isinstance(probing, str):
            probing = ast.literal_eval(probing)
        conv_count = 0
        for cat, items in probing.items():
            if allowed is not None and cat not in allowed:
                continue
            for idx, q in enumerate(items or []):
                if max_questions_per_conv is not None and conv_count >= max_questions_per_conv:
                    break
                gold = []
                for field in ANSWER_FIELDS:
                    val = q.get(field)
                    if val is not None and str(val).strip():
                        gold = [str(val)] if not isinstance(val, list) else [str(v) for v in val]
                        break
                entry: dict[str, Any] = {
                    "query_id": f"{cid}_{cat}_{idx}",
                    "conversation_id": cid,
                    "category": str(cat),
                    "query": str(q["question"]),
                    "gold_answers": gold,
                    "rubric": _parse_rubric(q.get("rubric")),
                }
                if q.get("why_unanswerable"):
                    entry["why_unanswerable"] = str(q["why_unanswerable"])
                out.append(entry)
                conv_count += 1
    if limit is not None:
        out = out[:limit]
    return out


def filter_needed_conversations(
    conversations: list[dict[str, Any]], queries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return only conversations referenced by the filtered query list (preserving order)."""
    needed = {str(q["conversation_id"]) for q in queries}
    return [c for c in conversations if str(c["conversation_id"]) in needed]


def load_beam_conversations(
    source_path: Path | None, *, max_conversations: int | None = None
) -> tuple[list[dict[str, Any]], str | None]:
    """Load BEAM-100K conversations from local JSON/parquet or auto-download HF parquet."""
    if source_path is None:
        try:
            import io
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError(
                "Pass --source <beam-100k.json> or install the optional parquet extra (`uv sync --extra parquet`) "
                "to auto-download BEAM-100K from Hugging Face."
            ) from exc
        with urllib.request.urlopen(HF_BEAM_100K_PARQUET, timeout=120) as resp:
            raw = resp.read()
        rows = pq.read_table(io.BytesIO(raw)).to_pylist()
        source_sha = hashlib.sha256(raw).hexdigest()
    elif source_path.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError("Install optional extra `parquet` (`uv sync --extra parquet`) to read .parquet files") from exc
        raw = source_path.read_bytes()
        rows = pq.read_table(source_path).to_pylist()
        source_sha = hashlib.sha256(raw).hexdigest()
    else:
        raw = source_path.read_bytes()
        payload = json.loads(raw)
        if isinstance(payload, dict) and "rows" in payload:
            rows = []
            for entry in payload["rows"]:
                if entry.get("truncated_cells"):
                    raise RuntimeError(f"BEAM source {source_path} contains truncated cells")
                rows.append(entry["row"])
        elif isinstance(payload, list):
            rows = payload
        else:
            raise RuntimeError(f"Unsupported BEAM source JSON structure in {source_path}")
        source_sha = hashlib.sha256(raw).hexdigest()

    if max_conversations is not None:
        rows = rows[:max_conversations]
    if not rows:
        raise RuntimeError("No BEAM conversations loaded")
    return rows, source_sha


# ── Row rendering (matches RAGFlow Facts protocol + `(stated)` date extraction) ──

def _day(year: Any, month: Any, day: Any) -> datetime | None:
    try:
        return datetime(int(year), int(month), int(day))
    except ValueError:
        return None


def _parse_date(value: str, anchor: datetime) -> datetime | None:
    text = value.strip().lower().removesuffix(".")
    m = _ISO.search(text)
    if m:
        return _day(*m.groups())
    m = _MD.search(text)
    if m:
        name, day, year = m.groups()
    else:
        m = _DM.search(text)
        if not m:
            return None
        day, name, year = m.groups()
    month = _MONTHS.get(name[:3])
    if not month:
        return None
    if year:
        return _day(year, month, day)
    candidates = [c for y in (anchor.year - 1, anchor.year, anchor.year + 1) if (c := _day(y, month, day)) is not None]
    return min(candidates, key=lambda x: abs(x - anchor)) if candidates else None


def _stated_window(row: dict[str, Any]) -> tuple[str, str]:
    content = str(row.get("content") or "")
    marker = " | When: "
    if marker not in content:
        return "", ""
    text = content.split(marker, 1)[1].split(" | ", 1)[0].lower().strip()
    anchor = None
    for field in ("mentioned_at", "valid_at"):
        try:
            anchor = datetime.strptime(str(row.get(field) or "").strip(), _FMT)
            break
        except ValueError:
            pass
    if not anchor or text in ("", "n/a", "-", "none"):
        return "", ""
    while True:
        old = text
        for prefix in _PREFIX:
            if text.startswith(prefix + " "):
                text = text[len(prefix) :].strip().removeprefix(",").strip()
        if text == old:
            break
    parts = _RANGE.split(text, maxsplit=1)
    if len(parts) == 2:
        left, right = (x.strip() for x in parts)
        m = _DAY.fullmatch(right)
        if m:
            start = _parse_date(left, anchor)
            try:
                end = (
                    datetime(int(m.group(2) or start.year), start.month, 1) + timedelta(days=int(m.group(1)) - 1)
                    if start
                    else None
                )
            except (ValueError, OverflowError):
                end = None
        else:
            end = _parse_date(right, anchor)
            start = _parse_date(left, end) if end else None
            if start and end and start > end:
                start = datetime(start.year - 1, start.month, 1) + timedelta(days=start.day - 1)
        if start and end and start <= end:
            return start.strftime(_FMT), end.strftime(_FMT)
    day = _parse_date(text, anchor)
    return (day.strftime(_FMT), day.strftime(_FMT)) if day else ("", "")


def render_rows(rows: list[dict[str, Any]], max_tokens: int = 0) -> tuple[str, int]:
    """Render GET /facts rows: memory_facts -> observation -> other, with `(stated)` dates."""
    groups: tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]] = ([], [], [])
    for row in rows:
        kind = str(row.get("message_type") or "").lower()
        groups[0 if kind == "memory_facts" else 1 if kind == "observation" else 2].append(row)

    budget = max_tokens * 4 if max_tokens and max_tokens > 0 else None
    used, blocks = 0, []
    for group in groups:
        for row in group:
            content = str(row.get("content") or "").strip()
            if not content:
                continue
            rank = len(blocks) + 1
            line = f"[{rank}] {content}\n"
            start = str(row.get("occurred_start") or "").strip()
            end = str(row.get("occurred_end") or "").strip()
            suffix = ""
            if not start and not end:
                start, end = _stated_window(row)
                suffix = " (stated)" if start else ""
            if start or end:
                span = f"{start} to {end}" if start and end and start != end else (start or end)
                line += f"Occurred: {span}{suffix}\n"
            mentioned = str(row.get("mentioned_at") or "").strip()
            if mentioned and str(row.get("message_type") or "").lower() != "observation":
                line += f"Said: {mentioned}\n"
            session = str(row.get("session_id") or "").strip()
            if session:
                line += f"Session: {session}\n"
            kind = str(row.get("message_type") or "").strip()
            if kind:
                line += f"Type: {kind}\n"
            line += "\n"
            size = len(line.encode("utf-8"))
            if budget is not None and used + size > budget:
                continue
            used += size
            blocks.append(line)
    return "".join(blocks).strip(), len(blocks)


# ── RAGFlow HTTP Client (loopback proxy-free, remote proxy-aware) ──────────────

class RAGFlowClient:
    """Minimal stdlib HTTP client for RAGFlow /api/v1."""

    def __init__(self, base_url: str, api_key: str, *, timeout_s: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.timeout_s = timeout_s
        host = urllib.parse.urlsplit(self.base_url).hostname or ""
        if host in {"127.0.0.1", "localhost", "::1"}:
            self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        else:
            self._opener = urllib.request.build_opener()

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        url = self.base_url + "/api/v1" + path
        if params:
            qs = urllib.parse.urlencode([(k, v) for k, v in params.items() if v is not None and v != ""])
            if qs:
                url = f"{url}?{qs}"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = None
        if json_body is not None:
            data = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"RAGFlow {method} {path} HTTP {exc.code}: {body}") from exc
        if payload.get("code") != 0:
            raise RuntimeError(f"RAGFlow {method} {path} error code={payload.get('code')}: {payload.get('message')}")
        return payload.get("data")

    def get(self, path: str, *, params: dict[str, Any] | None = None) -> Any:
        return self.request("GET", path, params=params)

    def get_with_retry(self, path: str, *, params: dict[str, Any] | None = None, retries: int = 4) -> Any:
        """Retry read-only GET calls on transient network/5xx/timeout errors."""
        last_err: Exception | None = None
        for attempt in range(max(1, retries)):
            try:
                return self.get(path, params=params)
            except Exception as exc:
                msg = str(exc)
                if any(f"HTTP {code}" in msg for code in (400, 401, 403, 404)):
                    raise
                last_err = exc
                if attempt + 1 < retries:
                    time.sleep(min(2**attempt, 16))
        raise RuntimeError(f"RAGFlow GET {path} failed after {retries} attempts: {last_err}")

    def post(self, path: str, *, json_body: dict[str, Any]) -> Any:
        return self.request("POST", path, json_body=json_body)

    def put(self, path: str, *, json_body: dict[str, Any]) -> Any:
        return self.request("PUT", path, json_body=json_body)


def validate_reused_memory_config(
    mem_id: str,
    actual_cfg: dict[str, Any],
    *,
    llm_id: str | None = None,
    embd_id: str | None = None,
    rerank_id: str | None = None,
    decision_id: str | None = None,
) -> dict[str, str]:
    """Verify reused memory bindings match any explicitly requested model IDs."""
    checks = [
        ("llm_id", llm_id),
        ("embd_id", embd_id),
        ("rerank_id", rerank_id),
        ("decision_id", decision_id),
    ]
    mismatches = []
    for field, requested in checks:
        if requested:
            actual = str(actual_cfg.get(field) or "")
            if actual != requested:
                mismatches.append(f"{field}: expected {requested!r}, memory has {actual!r}")
    if mismatches:
        raise ValueError(
            f"Reused memory {mem_id} model configuration does not match requested parameters: "
            + "; ".join(mismatches)
        )
    return {
        "llm_id": str(actual_cfg.get("llm_id") or ""),
        "embd_id": str(actual_cfg.get("embd_id") or ""),
        "rerank_id": str(actual_cfg.get("rerank_id") or ""),
        "decision_id": str(actual_cfg.get("decision_id") or ""),
        "system_prompt": str(actual_cfg.get("system_prompt") or "").strip(),
    }


def submit_memory_ingestion(
    client: RAGFlowClient,
    conv: dict[str, Any],
    *,
    run_slug: str,
    llm_id: str,
    embd_id: str,
    rerank_id: str | None,
    decision_id: str | None,
    system_prompt: str,
    batch_chars: int = 0,
    store: RunCheckpointStore | None = None,
) -> tuple[str, int]:
    """Create memory (if not checkpointed) and submit session batches without waiting for extraction."""
    cid = str(conv["conversation_id"])
    batches, _ = prepare_session_batches(conv, batch_chars=batch_chars)
    saved = store.get("ingest", cid) if store else None

    if saved and saved.get("memory_id"):
        if int(saved.get("expected_batches") or 0) != len(batches):
            raise ValueError(
                f"Checkpoint for conversation {cid} expects {saved.get('expected_batches')} batch(es), "
                f"but current --batch-chars={batch_chars} produces {len(batches)}. "
                "Resume with the original --batch-chars or start a new --output directory."
            )
        mem_id = str(saved["memory_id"])
        accepted = {(int(b[0]), int(b[1])) for b in saved.get("accepted_batches") or []}
    else:
        seed = conv.get("conversation_seed") or {}
        parts = [p for p in (str(seed.get("title") or "").strip(), str(seed.get("category") or "").strip()) if p]
        description = f"BEAM conversation {cid}: " + " — ".join(parts) if parts else f"BEAM conversation {cid}"
        payload: dict[str, Any] = {
            "name": f"BEAM-{run_slug}-c{cid}-facts",
            "memory_type": ["memory_facts"],
            "llm_id": llm_id,
            "embd_id": embd_id,
        }
        if decision_id:
            payload["decision_id"] = decision_id
        if rerank_id:
            payload["rerank_id"] = rerank_id

        created = client.post("/memories", json_body=payload)
        mem_id = str(created["id"])
        client.put(f"/memories/{mem_id}", json_body={"description": description, "system_prompt": system_prompt})
        accepted = set()
        if store:
            store.put(
                "ingest",
                cid,
                {"memory_id": mem_id, "expected_batches": len(batches), "accepted_batches": [], "complete": False},
            )

    for sid, batch_idx, messages in batches:
        if (sid, batch_idx) in accepted:
            continue
        client.post(
            "/messages",
            json_body={
                "memory_id": [mem_id],
                "agent_id": f"beam-{run_slug}-c{cid}",
                "user_id": f"beam-{run_slug}-user-{cid}",
                "session_id": f"beam-{run_slug}-c{cid}-s{sid}",
                "messages": messages,
            },
        )
        accepted.add((sid, batch_idx))
        if store:
            store.put(
                "ingest",
                cid,
                {
                    "memory_id": mem_id,
                    "expected_batches": len(batches),
                    "accepted_batches": sorted(list(x) for x in accepted),
                    "complete": len(accepted) == len(batches),
                },
            )

    return mem_id, len(batches)


def _check_memory_ready_once(client: Any, memory_id: str, expected_batches: int | None) -> dict[str, Any] | None:
    """Return ready state dict if extraction and consolidation succeeded cleanly, else None."""
    page_size = max(100, expected_batches) if expected_batches is not None else 100
    state = client.get(f"/memories/{memory_id}", params={"page": 1, "page_size": page_size})
    messages = state["messages"]
    total_count = int(messages["total_count"])
    rows = messages["message_list"]
    if total_count > len(rows):
        state = client.get(f"/memories/{memory_id}", params={"page": 1, "page_size": total_count})
        messages = state["messages"]
        total_count = int(messages["total_count"])
        rows = messages["message_list"]
    tasks = [r.get("task") or {} for r in rows]
    failed = [t for t in tasks if float(t.get("progress", 0)) < 0]
    if failed:
        raise RuntimeError(f"Memory {memory_id} extraction failed: {failed[0].get('progress_msg')}")
    complete = sum(float(t.get("progress", 0)) >= 1 for t in tasks)
    outstanding = int(state["tasks"]["outstanding"])
    consol = client.get(f"/memories/{memory_id}/consolidation")
    cons_status = str(consol.get("status") or "").lower()
    failed_rows = int(consol.get("failed_rows") or 0)

    target_batches = expected_batches if expected_batches is not None else total_count
    batches_ready = (
        total_count > 0
        and total_count == target_batches
        and complete == target_batches
        and outstanding == 0
    )
    if batches_ready:
        if cons_status == "failed":
            raise RuntimeError(f"Memory {memory_id} consolidation failed: {consol.get('last_error')}")
        if cons_status not in {"pending", "running"}:
            if failed_rows > 0:
                raise RuntimeError(
                    f"Memory {memory_id} consolidation finished with failed_rows={failed_rows}: "
                    f"{consol.get('last_error')}"
                )
            return {"state": state, "consolidation": consol}
    return None


def await_memory_ready(
    client: Any,
    memory_id: str,
    expected_batches: int | None,
    *,
    wait_timeout: float = DEFAULT_WAIT_TIMEOUT_S,
    poll_interval: float = 15.0,
) -> dict[str, Any]:
    """Wait until one memory finishes extraction and consolidation with failed_rows == 0."""
    return await_all_memories_ready(
        client,
        [(memory_id, expected_batches)],
        wait_timeout=wait_timeout,
        poll_interval=poll_interval,
    )[memory_id]


def await_all_memories_ready(
    client: Any,
    memory_targets: list[tuple[str, int | None]],
    *,
    wait_timeout: float = DEFAULT_WAIT_TIMEOUT_S,
    poll_interval: float = 15.0,
) -> dict[str, dict[str, Any]]:
    """Poll all submitted memories together so backend extraction and consolidation run in parallel."""
    deadline = time.monotonic() + wait_timeout
    pending = dict(memory_targets)
    settled: dict[str, dict[str, Any]] = {}
    while pending:
        for mem_id, expected_batches in list(pending.items()):
            ready = _check_memory_ready_once(client, mem_id, expected_batches)
            if ready is not None:
                settled[mem_id] = ready
                pending.pop(mem_id)
        if not pending:
            return settled
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out after {wait_timeout}s waiting for {len(pending)} memory(ies): {sorted(pending)}"
            )
        time.sleep(poll_interval)
    return settled


# ── OpenAI-compatible answer generation (streaming & non-streaming) ────────────

def call_answer_llm(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    stream: bool = True,
    max_tokens: int | None = None,
    thinking: str | None = None,
    reasoning_effort: str | None = None,
    extra_body: dict[str, Any] | None = None,
    timeout_s: float = DEFAULT_LLM_TIMEOUT_S,
    stream_deadline_s: float = 900.0,
    retries: int = 6,
) -> tuple[str, str | None, dict[str, Any]]:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if thinking and thinking != "omit":
        body["thinking"] = {"type": thinking}
    if reasoning_effort and reasoning_effort != "omit":
        body["reasoning_effort"] = reasoning_effort
    if extra_body:
        body.update(extra_body)

    raw_body = json.dumps(body).encode("utf-8")
    headers = completion_headers(api_key)

    last_err: Exception | None = None
    for attempt in range(max(1, retries)):
        req = urllib.request.Request(endpoint, data=raw_body, headers=headers, method="POST")
        try:
            if stream:
                pieces: list[str] = []
                finish_reason: str | None = None
                reported_model: str | None = None
                usage: dict[str, Any] = {}
                deadline = time.monotonic() + stream_deadline_s
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    for raw_line in resp:
                        if time.monotonic() > deadline:
                            raise TimeoutError(f"Answer stream exceeded {stream_deadline_s}s deadline")
                        line = raw_line.strip()
                        if not line or not line.startswith(b"data:"):
                            continue
                        payload = line.removeprefix(b"data:").strip()
                        if payload == b"[DONE]":
                            break
                        event = json.loads(payload.decode("utf-8"))
                        if event.get("error"):
                            raise RuntimeError(f"Answer stream error: {event['error']}")
                        if event.get("model") and not reported_model:
                            reported_model = str(event["model"])
                        if event.get("usage") is not None:
                            usage = event["usage"]
                        for choice in event.get("choices") or []:
                            delta = (choice.get("delta") or {}).get("content")
                            if isinstance(delta, str):
                                pieces.append(delta)
                            if choice.get("finish_reason"):
                                finish_reason = str(choice["finish_reason"])
                text = "".join(pieces).strip()
                if not text or finish_reason != "stop":
                    raise TruncatedResponseError(f"Answer stream empty or incomplete (finish_reason={finish_reason!r})")
                return text, reported_model, usage
            else:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return validate_completion_response(data, max_tokens=max_tokens or 0)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code in (400, 401, 402, 403):
                raise JudgeFatalError(f"Answer LLM HTTP {exc.code}: {err_body}") from exc
            last_err = RuntimeError(f"Answer LLM HTTP {exc.code}: {err_body}")
        except (
            urllib.error.URLError,
            TimeoutError,
            TruncatedResponseError,
            ValueError,
            KeyError,
            RuntimeError,
            json.JSONDecodeError,
        ) as exc:
            last_err = exc

        if attempt + 1 < retries:
            time.sleep(min(2**attempt, 30))
    raise RuntimeError(f"Answer generation failed after {retries} attempts: {last_err}")


def _extract_usage(u: dict[str, Any] | None) -> dict[str, int]:
    u = u or {}
    return {
        "prompt_tokens": int(u.get("prompt_tokens") or 0),
        "cached_tokens": int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        "completion_tokens": int(u.get("completion_tokens") or 0),
        "reasoning_tokens": int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
    }


def _resolve_reuse_map(
    all_conversations: list[dict[str, Any]],
    needed_conversations: list[dict[str, Any]],
    reuse_memories: list[str],
) -> dict[str, str]:
    if len(reuse_memories) == len(needed_conversations):
        return {str(c["conversation_id"]): m for c, m in zip(needed_conversations, reuse_memories)}
    if len(reuse_memories) == len(all_conversations):
        full = {str(c["conversation_id"]): m for c, m in zip(all_conversations, reuse_memories)}
        return {str(c["conversation_id"]): full[str(c["conversation_id"])] for c in needed_conversations}
    raise ValueError(
        f"--reuse-memory provided {len(reuse_memories)} ID(s) for {len(needed_conversations)} needed "
        f"conversation(s) ({len(all_conversations)} loaded)"
    )


def run_beam_benchmark(
    *,
    output_dir: Path,
    run_id: str | None,
    ragflow_base_url: str,
    ragflow_api_key: str,
    answer_base_url: str,
    answer_api_key: str,
    answer_model: str,
    judge_base_url: str,
    judge_api_key: str,
    judge_model: str,
    profile_ref: str = "profiles/ragflow/memory/beam-100k-facts.yaml",
    ragflow_commit: str | None = None,
    source_path: Path | None = None,
    prompt_path: str = "prompts/memory/beam/facts-answer-v1.txt",
    memory_system_prompt: str = DEFAULT_MEMORY_SYSTEM_PROMPT,
    llm_id: str | None = None,
    embd_id: str | None = None,
    rerank_id: str | None = None,
    decision_id: str | None = None,
    reuse_memories: list[str] | None = None,
    max_conversations: int | None = None,
    categories: list[str] | None = None,
    limit: int | None = None,
    top_n: int = 60,
    max_tokens: int = 0,
    raw_agent_chars: int = 0,
    similarity_threshold: float | None = None,
    keywords_similarity_weight: float | None = None,
    extra_query_params: dict[str, Any] | None = None,
    batch_chars: int = 0,
    answer_temperature: float = 0.0,
    answer_stream: bool = True,
    answer_max_tokens: int | None = None,
    answer_thinking: str | None = None,
    answer_reasoning_effort: str | None = None,
    answer_extra_body: dict[str, Any] | None = None,
    judge_temperature: float = 0.1,
    judge_max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS,
    judge_thinking: str | None = None,
    judge_reasoning_effort: str | None = None,
    judge_json_mode: bool = False,
    judge_extra_body: dict[str, Any] | None = None,
    concurrency: int = 8,
    ragflow_timeout_s: float = 300.0,
    llm_timeout_s: float = DEFAULT_LLM_TIMEOUT_S,
    wait_timeout_s: float = DEFAULT_WAIT_TIMEOUT_S,
    poll_interval_s: float = 15.0,
    resume: bool = False,
    skip_preflight: bool = False,
    root: Path | None = None,
    _client: Any = None,
) -> Path:
    """Execute end-to-end BEAM-100K Facts benchmark with staged SQLite resume checkpoints."""
    root = root or repo_root()
    prompt_file = root / prompt_path
    if not prompt_file.is_file():
        raise FileNotFoundError(f"Answer prompt file not found: {prompt_file}")
    prompt_text = prompt_file.read_text(encoding="utf-8").strip()
    p_sha = prompt_sha256(prompt_text)

    all_conversations, source_sha = load_beam_conversations(source_path, max_conversations=max_conversations)
    queries = extract_beam_queries(all_conversations, categories=categories, limit=limit)
    if not queries:
        raise ValueError("No BEAM questions matched the specified filters")
    conversations = filter_needed_conversations(all_conversations, queries)

    reuse_map = _resolve_reuse_map(all_conversations, conversations, reuse_memories) if reuse_memories else None
    if reuse_map is None and (not llm_id or not embd_id):
        raise ValueError("From-scratch ingestion requires --llm-id and --embd-id (or use --reuse-memory)")

    checkpoint_db = output_dir / "checkpoints.sqlite3"
    if checkpoint_db.exists() and not resume:
        raise FileExistsError(
            f"{checkpoint_db} already exists. Pass --resume to continue this run or choose a new --output directory."
        )

    client = _client or RAGFlowClient(ragflow_base_url, ragflow_api_key, timeout_s=ragflow_timeout_s)
    rf_version = str((client.get("/system/version") or {}).get("version") or "")

    if not skip_preflight:
        seen_preflight: set[tuple[str, str, str]] = set()
        for role_url, role_key, role_model in (
            (answer_base_url, answer_api_key, answer_model),
            (judge_base_url, judge_api_key, judge_model),
        ):
            target = (role_url, role_key, role_model)
            if target in seen_preflight:
                continue
            seen_preflight.add(target)
            call_answer_llm(
                base_url=role_url,
                api_key=role_key,
                model=role_model,
                system_prompt="Reply concisely.",
                user_prompt="Reply with the single word: ok",
                temperature=0.0,
                stream=False,
                max_tokens=1024,
                timeout_s=60.0,
                retries=2,
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    store = RunCheckpointStore(checkpoint_db)

    try:
        # An interruption can precede the first manifest. Older checkpoints
        # only stored the run ID, so recover missing fields independently.
        if resume:
            identity = store.get("run", "identity") or {}
            run_id = run_id or identity.get("run_id")
            ragflow_commit = ragflow_commit or identity.get("ragflow_commit")
            manifest_path = output_dir / "manifest.json"
            if (not run_id or not ragflow_commit) and manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                run_id = run_id or manifest.get("run_id")
                ragflow_commit = ragflow_commit or manifest.get("code_baselines", {}).get("ragflow", {}).get("commit")
        run_id = run_id or output_dir.resolve().name
        store.put("run", "identity", {"run_id": run_id, "ragflow_commit": ragflow_commit})

        # Phase 1A: Submit ALL needed memories/sessions first (or validate reused configs)
        memory_map: dict[str, dict[str, str]] = {}
        query_dates: dict[str, str] = {}
        wait_targets: list[tuple[str, int | None]] = []
        effective_ingest_models = {
            "llm_id": llm_id or "",
            "embd_id": embd_id or "",
            "rerank_id": rerank_id or "",
            "decision_id": decision_id or "",
        }
        reused_baseline_models: dict[str, str] | None = None

        for conv in conversations:
            cid = str(conv["conversation_id"])
            query_dates[cid] = last_beam_query_date(conv)
            if reuse_map is not None:
                mem_id = reuse_map[cid]
                actual_cfg = client.get(f"/memories/{mem_id}/config") or {}
                validated = validate_reused_memory_config(
                    mem_id,
                    actual_cfg,
                    llm_id=llm_id,
                    embd_id=embd_id,
                    rerank_id=rerank_id,
                    decision_id=decision_id,
                )
                bound = {k: validated[k] for k in ("llm_id", "embd_id", "rerank_id", "decision_id")}
                if reused_baseline_models is None:
                    reused_baseline_models = bound
                    effective_ingest_models = dict(bound)
                elif bound != reused_baseline_models:
                    raise ValueError(
                        f"Reused memory {mem_id} has inconsistent model bindings {bound} "
                        f"compared to earlier reused memory {reused_baseline_models}"
                    )
                wait_targets.append((mem_id, None))
                memory_map[cid] = {
                    "id": mem_id,
                    "system_prompt": validated["system_prompt"] or memory_system_prompt,
                }
            else:
                mem_id, n_batches = submit_memory_ingestion(
                    client,
                    conv,
                    run_slug=run_id,
                    llm_id=llm_id or "",
                    embd_id=embd_id or "",
                    rerank_id=rerank_id,
                    decision_id=decision_id,
                    system_prompt=memory_system_prompt,
                    batch_chars=batch_chars,
                    store=store,
                )
                wait_targets.append((mem_id, n_batches))
                memory_map[cid] = {"id": mem_id, "system_prompt": memory_system_prompt}

        # Phase 1B: Wait for ALL submitted memories to finish extraction & consolidation in parallel
        await_all_memories_ready(client, wait_targets, wait_timeout=wait_timeout_s, poll_interval=poll_interval_s)

        # Stage fingerprints prevent reusing stale caches when parameters change across resumes
        retrieval_fp_base = {
            "top_n": top_n,
            "max_tokens": max_tokens,
            "raw_agent_chars": raw_agent_chars,
            "similarity_threshold": similarity_threshold,
            "keywords_similarity_weight": keywords_similarity_weight,
            "extra_query_params": extra_query_params or {},
        }
        answer_fp_base = {
            "prompt_sha256": p_sha,
            "model": answer_model,
            "temperature": answer_temperature,
            "max_tokens": answer_max_tokens,
            "thinking": answer_thinking,
            "reasoning_effort": answer_reasoning_effort,
            "extra_body": answer_extra_body,
        }
        judge_fp_base = {
            "amb_commit": AMB_PINNED_COMMIT,
            "model": judge_model,
            "temperature": judge_temperature,
            "max_tokens": judge_max_tokens,
            "thinking": judge_thinking,
            "reasoning_effort": judge_reasoning_effort,
            "json_mode": judge_json_mode,
            "extra_body": judge_extra_body,
        }

        # Phase 2: Staged Retrieve -> Answer -> Judge with per-stage SQLite persistence
        def run_one(q: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
            qid = str(q["query_id"])
            cid = str(q["conversation_id"])
            mem = memory_map[cid]
            qdate = query_dates[cid]

            # Stage 1: Recall (/facts)
            ret_fp = _fingerprint({**retrieval_fp_base, "memory_id": mem["id"], "query_date": qdate})
            ret_cached = store.get("retrieval", qid, fingerprint=ret_fp)
            if ret_cached is None:
                params: dict[str, Any] = {"query": q["query"], "limit": top_n, "raw_agent_chars": raw_agent_chars}
                if qdate:
                    params["query_date"] = qdate
                if similarity_threshold is not None:
                    params["similarity_threshold"] = similarity_threshold
                if keywords_similarity_weight is not None:
                    params["keywords_similarity_weight"] = keywords_similarity_weight
                if extra_query_params:
                    params.update({k: v for k, v in extra_query_params.items() if v is not None and v != ""})
                try:
                    t0 = time.monotonic()
                    rows = client.get_with_retry(f"/memories/{mem['id']}/facts", params=params) or []
                    retrieve_ms = round((time.monotonic() - t0) * 1000.0, 3)
                except Exception as exc:
                    record = {
                        **q,
                        "answer": "",
                        "score": 0.0,
                        "grading": {"criteria": [{"score": 0.0, "reason": f"Retrieval error: {exc}"}]},
                        "context_tokens": 0,
                        "retrieve_time_ms": 0.0,
                        "tokens": {"answer": _extract_usage(None)},
                    }
                    return record, {
                        "gen_err": 1,
                        "judge_err": 0,
                        "ans_called": 0,
                        "ans_snap": None,
                        "jdg_snaps": [],
                        "jdg_usage": None,
                    }
                context, hit_count = render_rows(rows, max_tokens=max_tokens)
                ctx_tokens = count_tokens(context)
                ret_cached = {
                    "context": context,
                    "hit_count": hit_count,
                    "context_tokens": ctx_tokens,
                    "retrieve_time_ms": retrieve_ms,
                }
                store.put("retrieval", qid, ret_cached, fingerprint=ret_fp)

            context = ret_cached["context"]
            hit_count = int(ret_cached["hit_count"])
            ctx_tokens = int(ret_cached["context_tokens"])
            retrieve_ms = float(ret_cached["retrieve_time_ms"])

            # Empty context short-circuit: record 0.0 directly without calling judge
            if hit_count == 0 or not context.strip():
                empty_answer = "The memory does not record anything relevant to this question."
                criteria = [
                    {"score": 0.0, "reason": "Empty retrieved context; scored 0.0 without judge call."}
                    for _ in (q["rubric"] or ["n/a"])
                ]
                record = {
                    **q,
                    "answer": empty_answer,
                    "score": 0.0,
                    "grading": {"criteria": criteria},
                    "context_tokens": 0,
                    "retrieve_time_ms": retrieve_ms,
                    "tokens": {"answer": _extract_usage(None)},
                }
                return record, {
                    "gen_err": 0,
                    "judge_err": 0,
                    "ans_called": 0,
                    "ans_snap": None,
                    "jdg_snaps": [],
                    "jdg_usage": None,
                }

            # Stage 2: Answer generation
            ctx_hash = hashlib.sha256(context.encode("utf-8")).hexdigest()
            ans_fp = _fingerprint({**answer_fp_base, "context_sha256": ctx_hash, "system_prompt": mem["system_prompt"]})
            ans_cached = store.get("answer", qid, fingerprint=ans_fp)
            if ans_cached is None:
                full_system = prompt_text
                if mem["system_prompt"]:
                    full_system += "\n\nWhat this memory is for:\n" + mem["system_prompt"]
                user_msg = f"Question date: {qdate}\n\nMemory rows:\n{context}\n\nQuestion: {q['query']}"
                try:
                    answer_text, ans_snap, ans_usage_raw = call_answer_llm(
                        base_url=answer_base_url,
                        api_key=answer_api_key,
                        model=answer_model,
                        system_prompt=full_system,
                        user_prompt=user_msg,
                        temperature=answer_temperature,
                        stream=answer_stream,
                        max_tokens=answer_max_tokens,
                        thinking=answer_thinking,
                        reasoning_effort=answer_reasoning_effort,
                        extra_body=answer_extra_body,
                        timeout_s=llm_timeout_s,
                    )
                except Exception as exc:
                    record = {
                        **q,
                        "answer": "",
                        "score": 0.0,
                        "grading": {"criteria": [{"score": 0.0, "reason": f"Generation error: {exc}"}]},
                        "context_tokens": ctx_tokens,
                        "retrieve_time_ms": retrieve_ms,
                        "tokens": {"answer": _extract_usage(None)},
                    }
                    return record, {
                        "gen_err": 1,
                        "judge_err": 0,
                        "ans_called": 0,
                        "ans_snap": None,
                        "jdg_snaps": [],
                        "jdg_usage": None,
                    }
                ans_cached = {
                    "answer": answer_text,
                    "ans_snap": ans_snap,
                    "usage": _extract_usage(ans_usage_raw),
                }
                store.put("answer", qid, ans_cached, fingerprint=ans_fp)

            answer_text = ans_cached["answer"]
            ans_snap = ans_cached["ans_snap"]
            ans_usage = ans_cached["usage"]

            # Stage 3: Rubric judging
            ans_hash = hashlib.sha256(answer_text.encode("utf-8")).hexdigest()
            jdg_fp = _fingerprint({**judge_fp_base, "answer_sha256": ans_hash})
            jdg_cached = store.get("judgment", qid, fingerprint=jdg_fp)
            if jdg_cached is None:
                try:
                    graded = grade_beam_question(
                        {**q, "answer": answer_text},
                        base_url=judge_base_url,
                        api_key=judge_api_key,
                        model=judge_model,
                        temperature=judge_temperature,
                        max_tokens=judge_max_tokens,
                        thinking=judge_thinking,
                        reasoning_effort=judge_reasoning_effort,
                        json_mode=judge_json_mode,
                        extra_body=judge_extra_body,
                        timeout_s=llm_timeout_s,
                    )
                except Exception as exc:
                    record = {
                        **q,
                        "answer": answer_text,
                        "score": 0.0,
                        "grading": {"criteria": [{"score": 0.0, "reason": f"Judge error: {exc}"}]},
                        "context_tokens": ctx_tokens,
                        "retrieve_time_ms": retrieve_ms,
                        "tokens": {"answer": ans_usage},
                    }
                    return record, {
                        "gen_err": 0,
                        "judge_err": 1,
                        "ans_called": 1,
                        "ans_snap": ans_snap,
                        "jdg_snaps": [],
                        "jdg_usage": None,
                    }
                jdg_cached = {
                    "score": float(graded["score"]),
                    "criteria": graded["criteria"],
                    "observed_models": graded["observed_models"],
                    "usage": graded["usage"],
                }
                store.put("judgment", qid, jdg_cached, fingerprint=jdg_fp)

            record = {
                **q,
                "answer": answer_text,
                "score": float(jdg_cached["score"]),
                "grading": {"criteria": jdg_cached["criteria"]},
                "context_tokens": ctx_tokens,
                "retrieve_time_ms": retrieve_ms,
                "tokens": {"answer": ans_usage},
            }
            return record, {
                "gen_err": 0,
                "judge_err": 0,
                "ans_called": 1,
                "ans_snap": ans_snap,
                "jdg_snaps": jdg_cached["observed_models"],
                "jdg_usage": jdg_cached["usage"],
            }

        records: list[dict[str, Any]] = []
        gen_errors = 0
        judge_errors = 0
        ans_calls = 0
        ans_snaps: Counter[str] = Counter()
        jdg_snaps: Counter[str] = Counter()
        ans_tokens = Counter()
        jdg_tokens = Counter()

        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futs = [pool.submit(run_one, q) for q in queries]
            for fut in as_completed(futs):
                rec, meta = fut.result()
                records.append(rec)
                gen_errors += meta["gen_err"]
                judge_errors += meta["judge_err"]
                ans_calls += meta["ans_called"]
                if meta["ans_snap"]:
                    ans_snaps[meta["ans_snap"]] += 1
                for s in meta["jdg_snaps"]:
                    jdg_snaps[s] += 1
                for k, v in rec["tokens"]["answer"].items():
                    ans_tokens[k] += v
                if meta["jdg_usage"]:
                    for k, v in meta["jdg_usage"].items():
                        jdg_tokens[k] += v
    finally:
        store.close()

    records.sort(key=lambda r: str(r["query_id"]))
    recomputed = recompute_beam_metrics(records)
    canon_sha = canonical_questions_sha256(records)
    latencies = [float(r["retrieve_time_ms"]) for r in records]
    ctx_list = [float(r["context_tokens"]) for r in records]
    tok_counter = active_token_counter()

    is_full = (
        max_conversations is None
        and categories is None
        and limit is None
        and len(records) == 400
        and gen_errors == 0
        and judge_errors == 0
    )

    questions_path = output_dir / "questions.jsonl.gz"
    write_questions_jsonl_gz(questions_path, records)

    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "track": "memory",
        "dataset": "beam",
        "split": "100k",
        "system": "ragflow",
        "mode": "facts",
        "run_kind": "official" if is_full else "diagnostic",
        "status": "complete" if (gen_errors == 0 and judge_errors == 0) else "partial",
        "publish_to_leaderboard": is_full,
        "retraction_reason": None,
        "parent_run_id": None,
        "changed_vars": [],
        "suite_ref": "suites/memory/beam.yaml",
        "profile_ref": profile_ref,
        "questions_sha256": sha256_file(questions_path),
        "dataset_info": {
            "split": "100k",
            "categories": categories or "all",
            "conversation_ids": [str(c["conversation_id"]) for c in conversations],
            "question_count": len(records),
            "source_dataset_sha256": source_sha,
            "canonical_questions_sha256": canon_sha,
        },
        "code_baselines": {
            "ragflow": {
                "repo": "https://github.com/infiniflow/ragflow",
                "commit": ragflow_commit or ("0" * 40),
                "version": rf_version or None,
                "merged_pr": None,
                "main_merge_commit": None,
            },
            "evaluator": {
                "name": "agent-memory-benchmark",
                "repo": "https://github.com/hindsightai/agent-memory-benchmark",
                "commit": AMB_PINNED_COMMIT,
            },
        },
        "pipeline": {
            "ingest": {
                "strategy": "full_session" if batch_chars <= 0 else f"batch_{batch_chars}",
                "batch_chars": batch_chars,
                "isolation": "one_memory_per_conversation",
                "memory_types": ["memory_facts"],
                "system_prompt": memory_system_prompt,
                "models": {
                    "extract": canonicalize_model(effective_ingest_models["llm_id"]),
                    "consolidate": canonicalize_model(effective_ingest_models["llm_id"]),
                    "embedding": canonicalize_model(effective_ingest_models["embd_id"]),
                },
            },
            "retrieve": {
                "endpoint": "GET /api/v1/memories/{id}/facts",
                "top_n": top_n,
                "fusion": "rrf",
                "similarity_threshold": 0.2 if similarity_threshold is None else similarity_threshold,
                "keyword_weight": 0.7 if keywords_similarity_weight is None else keywords_similarity_weight,
                "rerank_model": canonicalize_model(effective_ingest_models["rerank_id"]),
                "decision_model": canonicalize_model(effective_ingest_models["decision_id"]),
                "context_token_limit": None if max_tokens <= 0 else max_tokens,
                "raw_agent_char_limit": None if raw_agent_chars <= 0 else raw_agent_chars,
                "query_date_policy": "last_time_anchor_midnight",
                "token_counter": tok_counter,
            },
            "answer": {
                "prompt_path": prompt_path,
                "prompt_sha256": p_sha,
                "append_memory_system_prompt": True,
                "model": completion_model(answer_model, ans_snaps),
                "params": {
                    "temperature": answer_temperature,
                    "thinking": answer_thinking,
                    "reasoning_effort": answer_reasoning_effort,
                    "stream": answer_stream,
                    "output_max_tokens": answer_max_tokens,
                },
            },
            "judge": {
                "evaluator": "amb",
                "algorithm": "amb_beam_rubric_v1",
                "model": completion_model(judge_model, jdg_snaps),
                "params": {
                    "temperature": judge_temperature,
                    "thinking": judge_thinking,
                    "reasoning_effort": judge_reasoning_effort,
                    "stream": False,
                    "output_max_tokens": judge_max_tokens,
                },
            },
        },
    }

    summary = {
        "schema_version": 1,
        "run_id": run_id,
        "track": "memory",
        "dataset": "beam",
        "split": "100k",
        "system": "ragflow",
        "mode": "facts",
        "coverage": {"planned": len(queries), "scored": len(records)},
        "primary_metric": {
            "key": "rubric_mean",
            "label": "Rubric Mean",
            "value": recomputed["rubric_mean"],
            "unit": "ratio",
        },
        "metrics": {
            "rubric_mean": recomputed["rubric_mean"],
            "fully_correct_rate": recomputed["fully_correct_rate"],
            "at_least_half_rate": recomputed["at_least_half_rate"],
            "zero_rate": recomputed["zero_rate"],
        },
        "distributions": {
            "fully_correct": recomputed["fully_correct"],
            "at_least_half": recomputed["at_least_half"],
            "zero": recomputed["zero"],
            "total": recomputed["total"],
        },
        "breakdowns": {"by_category": recomputed["by_category"]},
        "latency": {
            "avg_retrieve_time_ms": round(sum(latencies) / len(latencies), 1),
            "p50_retrieve_time_ms": round(percentile(latencies, 50) or 0.0, 1),
            "p95_retrieve_time_ms": round(percentile(latencies, 95) or 0.0, 1),
        },
        "context": {
            "token_counter": tok_counter,
            "avg_context_tokens": round(sum(ctx_list) / len(ctx_list), 1),
            "p50_context_tokens": round(percentile(ctx_list, 50) or 0.0, 1),
            "p95_context_tokens": round(percentile(ctx_list, 95) or 0.0, 1),
        },
        "tokens": {
            "completion_includes_reasoning": True,
            "answer": {
                "calls": ans_calls,
                "prompt_tokens": ans_tokens["prompt_tokens"],
                "cached_tokens": ans_tokens["cached_tokens"],
                "completion_tokens": ans_tokens["completion_tokens"],
                "reasoning_tokens": ans_tokens["reasoning_tokens"],
            },
            "judge": {
                "calls": jdg_tokens["calls"],
                "prompt_tokens": jdg_tokens["prompt_tokens"],
                "cached_tokens": jdg_tokens["cached_tokens"],
                "completion_tokens": jdg_tokens["completion_tokens"],
                "reasoning_tokens": jdg_tokens["reasoning_tokens"],
            },
        },
        "errors": {"generation": gen_errors, "judge": judge_errors},
    }

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return output_dir
