"""The OpenAI Responses API (``/v1/responses``) with the conversation kept on the server.

With chat completions the whole conversation goes up on every model call. Here the server
stores each response; the next request names it in ``previous_response_id`` and carries only
what was added since. This module turns the agent's messages into Responses input items,
remembers which responses cover which conversations, and reads the Responses event stream
as chat-completion chunks so the one stream reader serves both.

Nothing here assumes the server kept anything: a request names an earlier response only when
the conversation still starts with exactly what that response covered, and the caller sends
everything again when the server no longer knows the id.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

from agentlib.llm.openai_compat import to_openai_messages

# Responses remembered for each (server, model); the oldest are dropped first.
MAX_REMEMBERED = 32


def to_input_items(messages: list) -> list:
    """The conversation as Responses input items.

    A tool call is its own ``function_call`` item and its result a ``function_call_output``
    naming the same ``call_id``; the system prompt stays a message, so it is part of what
    the server stores.
    """
    out: list = []
    for m in to_openai_messages(messages):
        role = m.get("role")
        if role == "tool":
            out.append({"type": "function_call_output", "call_id": m.get("tool_call_id"), "output": m.get("content") or ""})
            continue
        calls = m.get("tool_calls") or []
        text = m.get("content") if isinstance(m.get("content"), str) else str(m.get("content") or "")
        images = m.get("images") or []
        if images and role == "user":
            parts: list = [{"type": "input_text", "text": text}]
            for img in images:
                url = img if str(img).startswith(("data:", "http://", "https://")) else f"data:image/png;base64,{img}"
                parts.append({"type": "input_image", "image_url": url})
            out.append({"role": "user", "content": parts})
        elif text or not calls:
            out.append({"role": role, "content": text})
        for tc in calls:
            fn = tc.get("function") or {}
            out.append({"type": "function_call", "call_id": tc.get("id"), "name": fn.get("name") or "", "arguments": fn.get("arguments") or "{}"})
    return out


def to_tools(native_tools: Optional[list]) -> list:
    """Chat-completion tool definitions in the flat shape the Responses API takes."""
    out = []
    for t in native_tools or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict):
            continue
        row = {"type": "function", "name": fn.get("name") or ""}
        for k in ("description", "parameters"):
            if fn.get(k) is not None:
                row[k] = fn[k]
        out.append(row)
    return out


def reasoning_effort(think_value: Any) -> Optional[str]:
    """The ``thinking`` setting as a Responses ``reasoning.effort``; None sends nothing."""
    if think_value is None:
        return None
    if isinstance(think_value, str) and think_value in ("low", "medium", "high"):
        return think_value
    return "medium" if think_value else "none"


# --- which responses cover which conversations ----------------------------------------------


@dataclass
class _Covered:
    response_id: str
    count: int  # input items the response was given, counting those it took from earlier ones
    digest: str  # of those items and the tool definitions
    calls: List[Tuple[str, str]]  # (call_id, name) of the tool calls in its reply


@dataclass
class Plan:
    """What to send for one model call."""

    items: list  # the whole conversation
    digests: List[str]  # digests[i] covers items[: i + 1]
    previous_id: str = ""
    skip: int = 0  # leading items the server already has

    @property
    def to_send(self) -> list:
        return self.items[self.skip :] if self.previous_id else self.items

    def in_full(self) -> "Plan":
        return Plan(self.items, self.digests)


_lock = threading.Lock()
_remembered: Dict[Tuple[str, str], List[_Covered]] = {}


def _digests(items: list, tools: list) -> List[str]:
    h = hashlib.sha1(json.dumps(tools, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    out = []
    for it in items:
        h.update(b"\x00" + json.dumps(it, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        out.append(h.hexdigest())
    return out


def _is_reply_item(item: dict) -> bool:
    return item.get("type") == "function_call" or item.get("role") == "assistant"


def plan(base_url: str, model: str, tools: list, items: list) -> Plan:
    """Pick the stored response that covers the longest start of ``items``.

    A response is used only if the conversation begins with exactly the items it was given,
    goes on with the reply it produced (the same tool calls), and has something after that.
    Anything else (a compacted or cleared conversation, a reply the agent threw away, other
    tools) gets the whole conversation sent.
    """
    digests = _digests(items, tools)
    best = Plan(items, digests)
    with _lock:
        known = list(_remembered.get((base_url, model), ()))
    for c in known:
        if c.count <= best.skip or c.count >= len(items) or digests[c.count - 1] != c.digest:
            continue
        end = c.count
        while end < len(items) and _is_reply_item(items[end]):
            end += 1
        calls = [(str(i.get("call_id")), str(i.get("name"))) for i in items[c.count : end] if i.get("type") == "function_call"]
        if end == c.count or end >= len(items) or calls != c.calls:
            continue
        best = Plan(items, digests, previous_id=c.response_id, skip=end)
    return best


def remember(base_url: str, model: str, sent: Plan, response_id: str, reply: dict) -> None:
    """Note that ``response_id`` covers the conversation in ``sent`` and produced ``reply``."""
    if not response_id or not sent.items:
        return
    calls = [(str(tc.get("id") or ""), str((tc.get("function") or {}).get("name") or "")) for tc in reply.get("tool_calls") or []]
    row = _Covered(response_id, len(sent.items), sent.digests[-1], calls)
    with _lock:
        rows = _remembered.setdefault((base_url, model), [])
        rows.append(row)
        del rows[:-MAX_REMEMBERED]


def forget(base_url: str, model: str, response_id: str = "") -> None:
    """Drop one stored response, or with no id everything known for the server and model."""
    with _lock:
        if not response_id:
            _remembered.pop((base_url, model), None)
            return
        rows = _remembered.get((base_url, model), [])
        rows[:] = [r for r in rows if r.response_id != response_id]


def forget_all() -> None:
    with _lock:
        _remembered.clear()


# --- the event stream -----------------------------------------------------------------------


def _chat_usage(usage: Any) -> Optional[dict]:
    if not isinstance(usage, dict):
        return None
    out = {"prompt_tokens": usage.get("input_tokens"), "completion_tokens": usage.get("output_tokens")}
    details = usage.get("input_tokens_details")
    if isinstance(details, dict):
        out["prompt_tokens_details"] = {"cached_tokens": details.get("cached_tokens")}
    for k in ("generation_duration", "prompt_eval_duration", "total_time"):
        if usage.get(k) is not None:
            out[k] = usage[k]
    return out


def _error_text(data: dict) -> str:
    resp = data.get("response") if isinstance(data.get("response"), dict) else {}
    err = resp.get("error") or data.get("error") or data
    if isinstance(err, dict):
        return str(err.get("message") or err.get("code") or err)
    return str(err)


def events_as_chat_chunks(events, info: dict) -> Iterator[dict]:
    """Responses stream events as the chat-completion chunks ``merge_hosted_stream_chunks`` reads.

    ``info`` receives the response ``id`` and ``status`` when the stream ends. A failed
    response raises RuntimeError with what the server said.
    """
    n_calls = 0
    for data in events:
        if not isinstance(data, dict):
            continue
        if data.get("_sse_done"):
            break
        kind = str(data.get("type") or "")
        if kind == "response.output_text.delta":
            yield {"choices": [{"delta": {"content": data.get("delta") or ""}}]}
        elif kind in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
            yield {"choices": [{"delta": {"reasoning_content": data.get("delta") or ""}}]}
        elif kind == "response.output_item.done":
            item = data.get("item") if isinstance(data.get("item"), dict) else {}
            if item.get("type") == "function_call":
                call = {"index": n_calls, "id": item.get("call_id") or item.get("id"), "type": "function",
                        "function": {"name": item.get("name") or "", "arguments": item.get("arguments") or ""}}  # fmt: skip
                n_calls += 1
                yield {"choices": [{"delta": {"tool_calls": [call]}}]}
        elif kind in ("response.completed", "response.incomplete"):
            resp = data.get("response") if isinstance(data.get("response"), dict) else {}
            info["id"] = str(resp.get("id") or "")
            info["status"] = str(resp.get("status") or kind.rsplit(".", 1)[-1])
            done = "length" if info["status"] != "completed" else ("tool_calls" if n_calls else "stop")
            yield {"choices": [{"delta": {}, "finish_reason": done}]}
            usage = _chat_usage(resp.get("usage"))
            if usage:
                yield {"choices": [], "usage": usage}
        elif kind in ("response.failed", "error"):
            raise RuntimeError(_error_text(data))
