"""
CPA (CLI Proxy API) — DeepSeek ↔ OpenAI Responses API adapter for Codex CLI.

Translates between OpenAI Responses API (/v1/responses) that Codex expects
and DeepSeek Chat Completions API (/v1/chat/completions).
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from collections import OrderedDict
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_APP_DIR = Path(__file__).resolve().parent
_DOTENV_PATH = _APP_DIR / ".env"


def _load_dotenv(path: Path) -> dict[str, str]:
    """Load a minimal KEY=VALUE .env file without mutating os.environ."""
    if not path.exists():
        return {}

    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value
    return values


_DOTENV = _load_dotenv(_DOTENV_PATH)


def _config(name: str, default: str = "") -> str:
    """Read config from process environment first, then .env, then default.

    Process environment takes precedence so callers can override .env values
    without editing the file (e.g. CPA_DISABLE_THINKING=1 python cpa.py).
    """
    if name in os.environ:
        return os.environ[name]
    if name in _DOTENV:
        return _DOTENV[name]
    return default


DEEPSEEK_BASE = _config("DEEPSEEK_BASE", "https://api.deepseek.com/v1")
CPA_HOST = _config("CPA_HOST", "0.0.0.0")
CPA_PORT = int(_config("CPA_PORT", "8080"))
CPA_DISABLE_THINKING = _config("CPA_DISABLE_THINKING", "").lower() in ("1", "true", "yes")

THINKING_MODE_FORBIDDEN = {"logprobs", "top_logprobs"}
THINKING_MODE_IGNORED = {"temperature", "top_p", "presence_penalty", "frequency_penalty"}

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

_DEEPSEEK_MODELS = {
    "deepseek-v4-pro": {
        "id": "deepseek-v4-pro",
        "object": "model",
        "created": 1743012345,
        "owned_by": "deepseek",
        "context_window": 1_000_000,
        "max_output": 8192,
    },
    "deepseek-v4-flash": {
        "id": "deepseek-v4-flash",
        "object": "model",
        "created": 1743012345,
        "owned_by": "deepseek",
        "context_window": 1_000_000,
        "max_output": 8192,
    },
}

_TOOL_REASONING_CACHE_LIMIT = 256
_tool_reasoning_cache: "OrderedDict[str, str]" = OrderedDict()
_MESSAGE_REASONING_CACHE_LIMIT = 256
_message_reasoning_cache: "OrderedDict[str, str]" = OrderedDict()
CPA_STATE_PATH = Path(_config("CPA_STATE_PATH", ".cpa_state.json"))

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _log(msg: str):
    """Print a timestamped log line to stderr (visible in uvicorn output)."""
    print(f"[CPA] {msg}", flush=True)


def _get_headers() -> dict:
    api_key = _config("DEEPSEEK_API_BALANCE_KEY", "")
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def _thinking_enabled(body: dict) -> bool:
    effort = (body.get("reasoning") or {}).get("effort", "")
    return effort in ("low", "medium", "high", "max")


def sanitize_for_thinking(payload: dict) -> dict:
    for key in THINKING_MODE_FORBIDDEN | THINKING_MODE_IGNORED:
        payload.pop(key, None)
    return payload


def _convert_tool(t: dict) -> dict | None:
    """
    OpenAI v2 → DeepSeek v1 tool format.

    Codex sends:    {"type":"function","name":"x","description":"y","parameters":{}}
    DeepSeek needs: {"type":"function","function":{"name":"x","description":"y","parameters":{}}}

    Returns None for non-function tools (e.g. web_search, code_interpreter)
    or malformed entries that should be skipped.
    """
    # Non-function tools (built-in Codex tools like web_search) — skip
    if t.get("type") != "function":
        return None

    # Already in v1 format with function wrapper
    if "function" in t:
        func = t["function"]
        if isinstance(func, dict) and func.get("name"):
            return t
        # Function wrapper exists but missing name — rebuild
        name = func.get("name") or t.get("name")
        if not name:
            return None
        return {"type": "function", "function": {**func, "name": name}}

    # v2 format — wrap in function
    name = t.get("name")
    if not name:
        return None
    func = {k: t[k] for k in ("name", "description", "parameters") if k in t}
    if "strict" in t:
        func["strict"] = t["strict"]
    return {"type": "function", "function": func}


# ---------------------------------------------------------------------------
# Request conversion
# ---------------------------------------------------------------------------


def _extract_text(content: Any) -> str:
    """Extract plain text from content that may be a string or an array of content parts.

    DeepSeek only accepts plain string content, but Codex may send the newer
    OpenAI format with structured content parts like:
        [{"type": "input_text", "text": "..."}]
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "input_text":
                    parts.append(part.get("text", ""))
                elif part.get("type") == "text":
                    parts.append(part.get("text", ""))
                elif "text" in part:
                    parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts)
    return str(content) if content else ""


def _stringify_json(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _normalize_session_id(session_id: str | None) -> str:
    return str(session_id or "").strip() or "global"


def _cache_key(session_id: str | None, key: str) -> str:
    return f"{_normalize_session_id(session_id)}::{key}"


def _extract_session_id(request: Request) -> str:
    direct = request.headers.get("session_id")
    if direct:
        return direct
    metadata = request.headers.get("x-codex-turn-metadata", "")
    if metadata:
        try:
            parsed = json.loads(metadata)
        except json.JSONDecodeError:
            parsed = {}
        session_id = parsed.get("session_id")
        if session_id:
            return str(session_id)
    return "global"


def _convert_assistant_tool_call(tc: dict) -> dict | None:
    """Responses/OpenAI tool call item -> DeepSeek chat tool_call."""
    if not isinstance(tc, dict):
        return None

    if tc.get("type") == "function":
        func = tc.get("function") or {}
        name = func.get("name")
        if not name:
            return None
        return {
            "id": tc.get("id") or tc.get("call_id") or _generate_id("call"),
            "type": "function",
            "function": {
                "name": name,
                "arguments": _stringify_json(func.get("arguments", "")),
            },
        }

    name = tc.get("name")
    if not name:
        return None
    return {
        "id": tc.get("call_id") or tc.get("id") or _generate_id("call"),
        "type": "function",
        "function": {
            "name": name,
            "arguments": _stringify_json(tc.get("arguments", "")),
        },
    }


def responses_to_chat(body: dict, session_id: str = "global") -> dict:
    """OpenAI Responses API request → DeepSeek Chat Completions request."""
    messages: list[dict[str, Any]] = []
    pending_tool_calls: list[dict[str, Any]] = []
    pending_reasoning_content: str = ""

    if instructions := body.get("instructions"):
        messages.append({"role": "system", "content": instructions})

    input_items: list[dict] = body.get("input", [])

    def flush_pending_tool_calls():
        nonlocal pending_tool_calls, pending_reasoning_content
        if pending_tool_calls:
            call_ids = [tc.get("id", "") for tc in pending_tool_calls]
            msg: dict[str, Any] = {"role": "assistant", "content": "", "tool_calls": pending_tool_calls}
            reasoning_to_attach = (
                pending_reasoning_content
                or _lookup_cached_reasoning(session_id, call_ids)
            )
            if reasoning_to_attach:
                msg["reasoning_content"] = reasoning_to_attach
                pending_reasoning_content = ""
            else:
                # Fallback: scan existing messages for the most recent assistant
                # reasoning_content (important when cache misses).
                for m in reversed(messages):
                    if m.get("role") == "assistant" and m.get("reasoning_content"):
                        if not msg.get("reasoning_content"):
                            msg["reasoning_content"] = m["reasoning_content"]
                        break
                if not msg.get("reasoning_content"):
                    _log(
                        f"WARNING: no reasoning_content for tool_calls "
                        f"call_ids={call_ids} pending_reasoning_empty={not pending_reasoning_content} "
                        f"session={_normalize_session_id(session_id)}"
                    )
            messages.append(msg)
            pending_tool_calls = []

    def _extract_item_reasoning(item: dict, *, is_reasoning_type: bool = False) -> str:
        """Extract reasoning text from an input item.

        For reasoning-type items (type == "reasoning"), also checks "content" and
        "summary" fields since Codex may serialize reasoning text there.
        For assistant message items, only checks "reasoning_content".
        """
        rc = item.get("reasoning_content") or ""
        if rc:
            return rc
        # Only check content/summary fallbacks for reasoning-type items
        if not is_reasoning_type:
            return ""
        content = item.get("content")
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "summary_text":
                        parts.append(part.get("text", ""))
                    elif "text" in part:
                        parts.append(part["text"])
            return "\n".join(parts)
        summary = item.get("summary")
        if isinstance(summary, list):
            parts = [p.get("text", "") for p in summary if isinstance(p, dict)]
            return "\n".join(parts)
        return ""

    for i, item in enumerate(input_items):
        item_type = item.get("type")
        role = item.get("role", "user")

        # ── reasoning items: buffer content, skip as message ──
        if item_type == "reasoning":
            item_reasoning = _extract_item_reasoning(item, is_reasoning_type=True)
            if item_reasoning:
                pending_reasoning_content = item_reasoning
            else:
                # Log keys to understand what fields Codex uses for reasoning items
                _log(f"DEBUG reasoning item without extractable content: keys={list(item.keys())} "
                     f"has_rc={'reasoning_content' in item} rc_len={len(str(item.get('reasoning_content', '')))} "
                     f"content_type={type(item.get('content')).__name__} "
                     f"summary_type={type(item.get('summary')).__name__}")
            continue

        if item_type == "function_call":
            tc = _convert_assistant_tool_call(item)
            if tc:
                pending_tool_calls.append(tc)
            continue

        if item_type == "function_call_output":
            flush_pending_tool_calls()
            tool_call_id = item.get("call_id") or item.get("tool_call_id") or item.get("id", "")
            messages.append({
                "role": "tool",
                "content": _stringify_json(item.get("output", item.get("content"))),
                "tool_call_id": tool_call_id,
            })
            continue

        if role == "assistant":
            item_reasoning = _extract_item_reasoning(item)
            if item_reasoning:
                pending_reasoning_content = item_reasoning
            content_text = _extract_text(item.get("content"))
            next_item = input_items[i + 1] if i + 1 < len(input_items) else None
            next_type = next_item.get("type") if isinstance(next_item, dict) else None

            # Codex may serialize a tool turn as:
            #   assistant(reasoning only) -> function_call -> function_call_output
            # Keep the reasoning buffered so we can attach it to the assistant
            # tool_calls message that DeepSeek expects.
            if item_reasoning and not content_text and next_type == "function_call" and not item.get("tool_calls"):
                continue

            flush_pending_tool_calls()
            msg: dict[str, Any] = {"role": "assistant", "content": content_text}
            reasoning_to_attach = item_reasoning or _lookup_cached_message_reasoning(session_id, content_text) or pending_reasoning_content
            if reasoning_to_attach:
                msg["reasoning_content"] = reasoning_to_attach
                # Don't clear pending_reasoning_content — subsequent tool_calls
                # in the same logical turn may need the same reasoning as fallback.
            if tool_calls := item.get("tool_calls"):
                converted_tool_calls = [
                    converted for tc in tool_calls
                    if (converted := _convert_assistant_tool_call(tc)) is not None
                ]
                if converted_tool_calls:
                    msg["tool_calls"] = converted_tool_calls
            messages.append(msg)
        elif role == "tool":
            flush_pending_tool_calls()
            messages.append({"role": "tool", "content": _extract_text(item.get("content")), "tool_call_id": item.get("tool_call_id", "")})
        else:
            flush_pending_tool_calls()
            # DeepSeek doesn't support "developer" role (OpenAI-specific).
            deepseek_role = "system" if role == "developer" else role
            messages.append({"role": deepseek_role, "content": _extract_text(item.get("content"))})

    flush_pending_tool_calls()

    thinking = _thinking_enabled(body) and not CPA_DISABLE_THINKING

    if CPA_DISABLE_THINKING:
        # Strip all reasoning_content from messages — with thinking disabled,
        # DeepSeek still requires reasoning_content for tool-call turns if present,
        # so we remove it entirely to avoid the validation error.
        for m in messages:
            m.pop("reasoning_content", None)

    payload: dict[str, Any] = {
        "model": body.get("model", "deepseek-v4-pro"),
        "messages": messages,
        "stream": body.get("stream", False),
    }

    if "max_output_tokens" in body:
        payload["max_tokens"] = body["max_output_tokens"]

    if thinking:
        effort = (body.get("reasoning") or {}).get("effort", "medium")
        budget_map = {"low": 2048, "medium": 4096, "high": 8000, "max": 32000}
        payload["thinking"] = {"type": "enabled"}
        payload["thinking_budget_tokens"] = budget_map.get(effort, 4096)
        payload["max_tokens"] = max(payload.get("max_tokens", 32000), 32000)
        sanitize_for_thinking(payload)
    else:
        if CPA_DISABLE_THINKING:
            # DeepSeek defaults thinking to enabled, so we must explicitly disable it
            payload["thinking"] = {"type": "disabled"}
        for param in ("temperature", "top_p"):
            if param in body:
                payload[param] = body[param]

    if raw_tools := body.get("tools"):
        converted = [_convert_tool(t) for t in raw_tools]
        valid = [t for t in converted if t is not None]
        skipped = len(converted) - len(valid)
        if skipped:
            _log(f"Skipped {skipped}/{len(converted)} non-function tools")
        if valid:
            payload["tools"] = valid
        elif skipped == len(converted):
            pass  # all tools were non-function, don't send tools at all

    return payload


def _generate_id(prefix: str = "resp") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _sse(event_type: str, data: dict) -> str:
    return f"data: {json.dumps({'type': event_type, **data}, ensure_ascii=False)}\n\n"


def _summarize_input_item(item: dict) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "type": item.get("type"),
        "role": item.get("role"),
    }
    if item.get("id"):
        summary["id"] = item.get("id")
    if item.get("call_id"):
        summary["call_id"] = item.get("call_id")
    if item.get("tool_call_id"):
        summary["tool_call_id"] = item.get("tool_call_id")
    if item.get("name"):
        summary["name"] = item.get("name")
    if item.get("reasoning_content"):
        summary["reasoning_chars"] = len(str(item.get("reasoning_content", "")))
    content = item.get("content")
    if isinstance(content, str):
        summary["content_chars"] = len(content)
    elif isinstance(content, list):
        summary["content_parts"] = [part.get("type") if isinstance(part, dict) else type(part).__name__ for part in content]
    if item.get("output") is not None:
        output = item.get("output")
        if isinstance(output, str):
            summary["output_chars"] = len(output)
        else:
            summary["output_type"] = type(output).__name__
    return summary


def _summarize_input_ids(input_items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "item_ids": [str(item.get("id")) for item in input_items if item.get("id")],
        "call_ids": [
            str(item.get("call_id") or item.get("tool_call_id"))
            for item in input_items
            if item.get("call_id") or item.get("tool_call_id")
        ],
        "previous_response_id": input_items[0].get("response_id") if input_items and isinstance(input_items[0], dict) else None,
    }


def _summarize_output_ids(output_items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "message_ids": [
            str(item.get("id"))
            for item in output_items
            if item.get("type") == "message" and item.get("id")
        ],
        "function_call_ids": [
            str(item.get("call_id") or item.get("id"))
            for item in output_items
            if item.get("type") == "function_call" and (item.get("call_id") or item.get("id"))
        ],
    }


def _trim_ordered_cache(cache: "OrderedDict[str, str]", limit: int):
    while len(cache) > limit:
        cache.popitem(last=False)


def _save_state():
    state = {
        "tool_reasoning_cache": list(_tool_reasoning_cache.items()),
        "message_reasoning_cache": list(_message_reasoning_cache.items()),
    }
    tmp_path = CPA_STATE_PATH.with_suffix(f"{CPA_STATE_PATH.suffix}.tmp")
    try:
        if CPA_STATE_PATH.parent and not CPA_STATE_PATH.parent.exists():
            CPA_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(CPA_STATE_PATH)
    except OSError as exc:
        _log(f"WARNING: failed to persist state to {CPA_STATE_PATH}: {exc}")


def _load_state():
    if not CPA_STATE_PATH.exists():
        return
    try:
        raw = json.loads(CPA_STATE_PATH.read_text(encoding="utf-8"))
        _tool_reasoning_cache.clear()
        _message_reasoning_cache.clear()
        for key, value in raw.get("tool_reasoning_cache", []):
            if key and value:
                _tool_reasoning_cache[str(key)] = str(value)
        for key, value in raw.get("message_reasoning_cache", []):
            if key and value:
                _message_reasoning_cache[str(key)] = str(value)
        _trim_ordered_cache(_tool_reasoning_cache, _TOOL_REASONING_CACHE_LIMIT)
        _trim_ordered_cache(_message_reasoning_cache, _MESSAGE_REASONING_CACHE_LIMIT)
        _log(
            f"Loaded state from {CPA_STATE_PATH} "
            f"(tool_cache={len(_tool_reasoning_cache)} message_cache={len(_message_reasoning_cache)})"
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        _log(f"WARNING: failed to load state from {CPA_STATE_PATH}: {exc}")


def _remember_tool_reasoning(session_id: str, call_id: str, reasoning_content: str):
    if not call_id or not reasoning_content:
        return
    cache_key = _cache_key(session_id, call_id)
    _tool_reasoning_cache[cache_key] = reasoning_content
    _tool_reasoning_cache.move_to_end(cache_key)
    _trim_ordered_cache(_tool_reasoning_cache, _TOOL_REASONING_CACHE_LIMIT)
    _save_state()


def _remember_message_reasoning(session_id: str, content_text: str, reasoning_content: str):
    if not content_text or not reasoning_content:
        return
    cache_key = _cache_key(session_id, content_text)
    _message_reasoning_cache[cache_key] = reasoning_content
    _message_reasoning_cache.move_to_end(cache_key)
    _trim_ordered_cache(_message_reasoning_cache, _MESSAGE_REASONING_CACHE_LIMIT)
    _save_state()


def _lookup_cached_reasoning(session_id: str, call_ids: list[str]) -> str:
    for call_id in call_ids:
        if not call_id:
            continue
        cache_key = _cache_key(session_id, call_id)
        reasoning = _tool_reasoning_cache.get(cache_key, "")
        if reasoning:
            _tool_reasoning_cache.move_to_end(cache_key)
            return reasoning
    return ""


def _lookup_cached_message_reasoning(session_id: str, content_text: str) -> str:
    if not content_text:
        return ""
    cache_key = _cache_key(session_id, content_text)
    reasoning = _message_reasoning_cache.get(cache_key, "")
    if reasoning:
        _message_reasoning_cache.move_to_end(cache_key)
    return reasoning


# ---------------------------------------------------------------------------
# Streaming adapter
# ---------------------------------------------------------------------------


async def stream_adapter(client: httpx.AsyncClient, payload: dict, session_id: str):
    """POST to DeepSeek with streaming; convert every SSE chunk → Responses API SSE."""
    response_id = _generate_id()
    t0 = time.time()
    upstream_response_id: str | None = None

    # Track output items that have been opened
    msg_is_open = False
    part_is_open = False
    current_msg_id: str | None = None
    full_text = ""
    full_reasoning = ""

    # Tool call state per index (DeepSeek sends tool_calls with index field)
    pending_tool_calls: dict[int, dict] = {}
    # each entry: { id, name, arguments, item_open, delta_open }
    #   item_open  = output_item.added has been emitted for this call
    #   delta_open = function_call_arguments.delta has been sent

    event_counts: dict[str, int] = {}
    debug = _config("CPA_DEBUG", "").lower() in ("1", "true", "yes")

    def emit(etype: str, data: dict) -> str:
        event_counts[etype] = event_counts.get(etype, 0) + 1
        return _sse(etype, data)

    # ── Opening ─────────────────────────────────────────────────────────
    yield emit("response.created", {"response": {"id": response_id, "status": "in_progress"}})

    # ── Stream ──────────────────────────────────────────────────────────
    try:
        async with client.stream(
            "POST", f"{DEEPSEEK_BASE}/chat/completions",
            json=payload, headers=_get_headers(),
        ) as resp:
            if resp.status_code != 200:
                err_body = await resp.aread()
                _log(f"DeepSeek returned {resp.status_code}: {err_body.decode()[:200]}")
                _log(f"  payload_messages={json.dumps(payload.get('messages', []), ensure_ascii=False)[:4000]}")
                yield emit("response.completed", {
                    "response": {"id": response_id, "status": "failed", "error": {"code": resp.status_code, "detail": err_body.decode()[:300]}}
                })
                return

            _log(f"DeepSeek 200 OK — streaming")

            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                raw = line[6:]
                if raw == "[DONE]":
                    break
                try:
                    chunk = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                if not upstream_response_id and chunk.get("id"):
                    upstream_response_id = str(chunk["id"])

                choices = chunk.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                finish_reason = choices[0].get("finish_reason")

                # ── Reasoning ──
                if rc := delta.get("reasoning_content"):
                    full_reasoning += rc
                    if debug:
                        _log(f"  [sse] reasoning.delta ({len(rc)} chars)")
                    yield emit("response.reasoning.delta", {"delta": rc})

                # ── Text content — open message + part on first chunk ──
                if c := delta.get("content"):
                    if not msg_is_open:
                        current_msg_id = _generate_id("msg")
                        msg_is_open = True
                        yield emit("response.output_item.added", {
                            "item": {"type": "message", "id": current_msg_id, "role": "assistant"}
                        })
                    if not part_is_open:
                        part_is_open = True
                        yield emit("response.content_part.added", {
                            "part": {"type": "output_text", "text": ""}
                        })
                    full_text += c
                    if debug:
                        _log(f"  [sse] output_text.delta ({len(c)} chars)")
                    yield emit("response.output_text.delta", {"delta": c})

                # ── Tool calls — emit inline as they arrive ──
                if tc_arr := delta.get("tool_calls"):
                    for tc in tc_arr:
                        idx = tc.get("index", 0)

                        if idx not in pending_tool_calls:
                            tc_id = tc.get("id") or _generate_id("fcall")
                            pending_tool_calls[idx] = {
                                "id": tc_id,
                                "name": "",
                                "arguments": "",
                                "item_open": False,
                                "delta_open": False,
                            }

                        entry = pending_tool_calls[idx]

                        if name := tc.get("function", {}).get("name", ""):
                            entry["name"] += name

                        if args := tc.get("function", {}).get("arguments", ""):
                            if not entry["item_open"]:
                                entry["item_open"] = True
                                if debug:
                                    _log(f"  [sse] output_item.added function_call[{idx}]")
                                # yield emit("response.output_item.added", {
                                #     "item": {"type": "function_call", "id": entry["id"], "status": "in_progress"}
                                # })
                                yield emit("response.output_item.added", {
                                    "item": {
                                        "type": "function_call",
                                        "id": entry["id"],
                                        "call_id": entry["id"],   # ← Codex 用这个字段关联 tool result
                                        "name": entry["name"],    # ← 必须在 added 时就给出
                                        "status": "in_progress",
                                    }
                                })
                            if not entry["delta_open"]:
                                entry["delta_open"] = True
                            entry["arguments"] += args
                            if debug:
                                _log(f"  [sse] function_call_arguments.delta[{idx}] ({len(args)} chars)")
                            yield emit("response.function_call_arguments.delta", {
                                "item_id": entry["id"], "delta": args
                            })

                # ── finish_reason="tool_calls" → close items early ──
                if finish_reason == "tool_calls":
                    if debug:
                        _log(f"  [sse] finish_reason=tool_calls — closing items")
                    # Close text item if it was opened
                    if part_is_open:
                        yield emit("response.output_text.done", {"text": full_text})
                        yield emit("response.content_part.done", {"part": {"type": "output_text", "text": full_text}})
                    if msg_is_open:
                        yield emit("response.output_item.done", {
                            "item": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": full_text}]}
                        })
                    # Close tool call items
                    for idx in sorted(pending_tool_calls.keys()):
                        tc_entry = pending_tool_calls[idx]
                        if full_reasoning:
                            _remember_tool_reasoning(session_id, tc_entry["id"], full_reasoning)
                        if tc_entry["delta_open"]:
                            yield emit("response.function_call_arguments.done", {
                                "item_id": tc_entry["id"], "name": tc_entry["name"], "arguments": tc_entry["arguments"]
                            })
                        if tc_entry["item_open"]:
                            yield emit("response.output_item.done", {
                                "item": {
                                    "type": "function_call",
                                    "id": tc_entry["id"],
                                    "call_id": tc_entry["id"],
                                    "name": tc_entry["name"],
                                    "arguments": tc_entry["arguments"],
                                    "status": "completed",
                                }
                            })
                    # Build final output list
                    if full_text and full_reasoning:
                        _remember_message_reasoning(session_id, full_text, full_reasoning)
                    message_id = current_msg_id or (_generate_id("msg") if full_reasoning else None)
                    all_output = _build_output(
                        msg_is_open, full_text, full_reasoning, pending_tool_calls, message_id=message_id
                    )
                    fr_payload: dict[str, Any] = {
                        "id": response_id, "status": "completed", "output": all_output,
                        "usage": _estimate_usage(payload, full_text, full_reasoning),
                    }
                    if full_reasoning:
                        fr_payload["reasoning_content"] = full_reasoning
                    yield emit("response.completed", {"response": fr_payload})
                    _log(
                        f"  output_ids response_id={response_id} upstream_id={upstream_response_id} "
                        f"{json.dumps(_summarize_output_ids(all_output), ensure_ascii=False)}"
                    )
                    _log(f"Stream finished via finish_reason=tool_calls — tool_calls={len(pending_tool_calls)} text={len(full_text)} reasoning={len(full_reasoning)} output_types={[o.get('type','?') for o in all_output]}")
                    return

    except httpx.TimeoutException:
        _log(f"Timeout after {time.time()-t0:.1f}s waiting for DeepSeek")
        yield emit("response.completed", {
            "response": {"id": response_id, "status": "failed", "error": {"code": 408, "detail": "DeepSeek API timeout"}}
        })
        return
    except httpx.RequestError as exc:
        _log(f"Network error: {exc}")
        yield emit("response.completed", {
            "response": {"id": response_id, "status": "failed", "error": {"code": 502, "detail": f"Network error: {exc}"}}
        })
        return

    elapsed = time.time() - t0
    _log(f"DeepSeek stream done in {elapsed:.1f}s — text={len(full_text)} reasoning={len(full_reasoning)} tool_calls={len(pending_tool_calls)} event_counts={dict(event_counts)}")

    # ── Close any remaining open items (no finish_reason, stream ended with [DONE]) ──

    # Close text items
    if part_is_open:
        yield emit("response.output_text.done", {"text": full_text})
        yield emit("response.content_part.done", {"part": {"type": "output_text", "text": full_text}})
    if msg_is_open:
        yield emit("response.output_item.done", {
            "item": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": full_text}]}
        })

    # Close tool call items
    for idx in sorted(pending_tool_calls.keys()):
        tc_entry = pending_tool_calls[idx]
        if full_reasoning:
            _remember_tool_reasoning(session_id, tc_entry["id"], full_reasoning)
        if tc_entry["delta_open"]:
            yield emit("response.function_call_arguments.done", {
                "item_id": tc_entry["id"], "name": tc_entry["name"], "arguments": tc_entry["arguments"]
            })
        if tc_entry["item_open"]:
            yield emit("response.output_item.done", {
                "item": {
                    "type": "function_call",
                    "id": tc_entry["id"],
                    "call_id": tc_entry["id"],
                    "name": tc_entry["name"],
                    "arguments": tc_entry["arguments"],
                    "status": "completed",
                }
            })

    # Final completed event
    if full_text and full_reasoning:
        _remember_message_reasoning(session_id, full_text, full_reasoning)
    message_id = current_msg_id or (_generate_id("msg") if full_reasoning else None)
    all_output = _build_output(
        msg_is_open, full_text, full_reasoning, pending_tool_calls, message_id=message_id
    )
    usage = _estimate_usage(payload, full_text, full_reasoning)
    completed_payload: dict[str, Any] = {
        "id": response_id,
        "status": "completed",
        "output": all_output,
        "usage": usage,
    }
    if full_reasoning:
        completed_payload["reasoning_content"] = full_reasoning
    yield emit("response.completed", {"response": completed_payload})
    _log(
        f"  output_ids response_id={response_id} upstream_id={upstream_response_id} "
        f"{json.dumps(_summarize_output_ids(all_output), ensure_ascii=False)}"
    )
    _log(f"Response {response_id} completed — {len(all_output)} output items ({[o.get('type','?') for o in all_output]}), estimated usage {usage}")


def _build_output(
    msg_is_open: bool,
    full_text: str,
    full_reasoning: str,
    pending_tool_calls: dict[int, dict],
    message_id: str | None = None,
) -> list[dict]:
    """Build the output array for response.completed in correct order."""
    output: list[dict] = []
    if msg_is_open or full_reasoning:
        message_item: dict[str, Any] = {
            "type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": full_text}],
        }
        if message_id:
            message_item["id"] = message_id
        if full_reasoning:
            message_item["reasoning_content"] = full_reasoning
        output.append(message_item)
    for idx in sorted(pending_tool_calls.keys()):
        tc = pending_tool_calls[idx]
        if tc["item_open"]:
            output.append({
                "type": "function_call",
                "id": tc["id"],
                "call_id": tc["id"],
                "name": tc["name"],
                "arguments": tc["arguments"],
                "status": "completed",
            })
    return output


def _estimate_usage(payload: dict, full_text: str, full_reasoning: str) -> dict:
    inp_tok = max(1, len(str(payload.get("messages", []))) // 4)
    out_tok = max(1, (len(full_text) + len(full_reasoning)) // 4)
    return {"input_tokens": inp_tok, "output_tokens": out_tok, "total_tokens": inp_tok + out_tok}


# ---------------------------------------------------------------------------
# Non-streaming
# ---------------------------------------------------------------------------


def build_responses_response(ds_response: dict, model: str, session_id: str) -> dict:
    choice = ds_response["choices"][0]
    msg = choice["message"]
    reasoning_content: str = msg.get("reasoning_content") or ""
    content_text: str = msg.get("content") or ""
    message_id = _generate_id("msg")

    output: list[dict] = []

    if content_text:
        if reasoning_content:
            _remember_message_reasoning(session_id, content_text, reasoning_content)
        message_item: dict[str, Any] = {
            "type": "message",
            "id": message_id,
            "role": "assistant",
            "content": [{"type": "output_text", "text": content_text}],
        }
        if reasoning_content:
            message_item["reasoning_content"] = reasoning_content
        output.append(message_item)

    for tc in msg.get("tool_calls") or []:
        if reasoning_content:
            _remember_tool_reasoning(session_id, tc["id"], reasoning_content)
        output.append({"type": "function_call", "id": tc["id"], "call_id": tc["id"], "name": tc["function"]["name"], "arguments": tc["function"]["arguments"], "status": "completed"})

    result: dict[str, Any] = {
        "id": _generate_id(),
        "object": "response",
        "status": "completed",
        "model": model,
        "output": output,
        "usage": {"input_tokens": ds_response.get("usage", {}).get("prompt_tokens", 0), "output_tokens": ds_response.get("usage", {}).get("completion_tokens", 0)},
        "reasoning_content": reasoning_content,
    }
    if not reasoning_content:
        result.pop("reasoning_content", None)
    return result


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

_http_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _http_client
    _http_client = httpx.AsyncClient(timeout=120)
    _load_state()
    api_key = _config("DEEPSEEK_API_BALANCE_KEY", "")
    if not api_key:
        _log("WARNING: DEEPSEEK_API_BALANCE_KEY is not set!")
    elif _DOTENV_PATH.exists():
        _log(f"Loaded configuration from {_DOTENV_PATH}")
    yield
    await _http_client.aclose()


def get_client() -> httpx.AsyncClient:
    assert _http_client is not None, "client not initialised"
    return _http_client


app = FastAPI(title="CPA — Codex Proxy Adapter for DeepSeek", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "deepseek_key_set": bool(_config("DEEPSEEK_API_BALANCE_KEY", "")),
        "models": list(_DEEPSEEK_MODELS),
        "state_path": str(CPA_STATE_PATH),
        "tool_reasoning_cache_size": len(_tool_reasoning_cache),
        "message_reasoning_cache_size": len(_message_reasoning_cache),
    }


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{"id": mid, "object": "model", "created": info["created"], "owned_by": info["owned_by"]} for mid, info in _DEEPSEEK_MODELS.items()],
    }


@app.get("/v1/models/{model_id}")
async def get_model(model_id: str):
    if info := _DEEPSEEK_MODELS.get(model_id):
        return info
    return JSONResponse(status_code=404, content={"error": "model not found"})


@app.post("/v1/responses")
async def proxy_responses(request: Request):
    body = await request.json()
    session_id = _extract_session_id(request)
    stream = body.get("stream", False)
    model = str(body.get("model", ""))
    input_items = body.get("input", [])
    n_input = len(input_items)
    n_tools = len(body.get("tools", []))
    has_instructions = "instructions" in body
    reasoning = body.get("reasoning")
    previous_response_id = body.get("previous_response_id")

    _log(f"← {request.client.host if request.client else '?'} "
         f"session={session_id} "
         f"model={model} stream={stream} "
         f"input={n_input} tools={n_tools} instructions={has_instructions} "
         f"reasoning={reasoning}")
    _log(f"  input_summary={json.dumps([_summarize_input_item(item) for item in input_items], ensure_ascii=False)}")
    _log(
        f"  input_ids previous_response_id={previous_response_id} "
        f"{json.dumps(_summarize_input_ids(input_items), ensure_ascii=False)}"
    )

    payload = responses_to_chat(body, session_id=session_id)
    client = get_client()

    if stream:
        return StreamingResponse(
            stream_adapter(client, payload, session_id=session_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # Non-streaming
    t0 = time.time()
    try:
        resp = await client.post(f"{DEEPSEEK_BASE}/chat/completions", json=payload, headers=_get_headers())
    except httpx.TimeoutException:
        _log(f"DeepSeek timeout after {time.time()-t0:.1f}s")
        return JSONResponse(status_code=408, content={"error": "DeepSeek API timeout"})
    except httpx.RequestError as exc:
        _log(f"DeepSeek network error: {exc}")
        return JSONResponse(status_code=502, content={"error": f"Network error: {exc}"})

    if resp.status_code != 200:
        _log(f"DeepSeek returned {resp.status_code}: {resp.text[:200]}")
        _log(f"  payload_messages={json.dumps(payload.get('messages', []), ensure_ascii=False)[:4000]}")
        return JSONResponse(status_code=resp.status_code, content={"error": f"DeepSeek API error {resp.status_code}", "detail": resp.text[:500]})

    ds_data = resp.json()
    _log(f"DeepSeek 200 OK in {time.time()-t0:.1f}s — "
         f"usage={ds_data.get('usage', {})}")
    result = build_responses_response(ds_data, payload["model"], session_id=session_id)
    _log(
        f"  output_ids session={session_id} response_id={result.get('id')} upstream_id={ds_data.get('id')} "
        f"{json.dumps(_summarize_output_ids(result.get('output', [])), ensure_ascii=False)}"
    )
    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    print(f"CPA starting on {CPA_HOST}:{CPA_PORT}")
    print(f"  DeepSeek endpoint: {DEEPSEEK_BASE}")
    print(f"  .env path: {_DOTENV_PATH}")
    print(f"  Key configured: {bool(_config('DEEPSEEK_API_BALANCE_KEY', ''))}")
    print(f"  Models: {', '.join(_DEEPSEEK_MODELS)}")
    uvicorn.run(app, host=CPA_HOST, port=CPA_PORT, log_level="info")
