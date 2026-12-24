"""Servers that speak the OpenAI chat-completions API: omlx, LM Studio, llama.cpp, vLLM,
and the hosted ones.

The agent keeps its conversation in one shape (the one Ollama uses: tool-call arguments as
an object, tool results labelled with the tool's name). This module turns that into what an
OpenAI-style server expects, reads what such a server reports about its models, and finds
the address and key of an omlx server running on this computer.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

OMLX_SETTINGS_PATH = os.path.join("~", ".omlx", "settings.json")
OMLX_DEFAULT_URL = "http://localhost:8000/v1"
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1", "0.0.0.0")

_MODELS_CACHE: Dict[str, List[dict]] = {}
_UNREACHABLE_UNTIL: Dict[str, float] = {}


# --- omlx on this computer ---------------------------------------------------------------


def omlx_local() -> Optional[dict]:
    """``{"base_url", "api_key"}`` of the omlx server configured on this computer, or None."""
    try:
        with open(os.path.expanduser(OMLX_SETTINGS_PATH), "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    server = data.get("server") if isinstance(data.get("server"), dict) else {}
    auth = data.get("auth") if isinstance(data.get("auth"), dict) else {}
    host = str(server.get("host") or "127.0.0.1").strip()
    if host in ("0.0.0.0", "::", "127.0.0.1", "::1"):
        host = "localhost"
    try:
        port = int(server.get("port") or 8000)
    except (TypeError, ValueError):
        port = 8000
    return {"base_url": f"http://{host}:{port}/v1", "api_key": str(auth.get("api_key") or "").strip()}


def _same_server(a: str, b: str) -> bool:
    ua, ub = urlparse(a), urlparse(b)

    def host(u) -> str:
        h = (u.hostname or "").lower()
        return "localhost" if h in _LOCAL_HOSTS else h

    return host(ua) == host(ub) and (ua.port or 80) == (ub.port or 80)


def is_local_omlx(base_url: str) -> bool:
    local = omlx_local()
    return bool(local and base_url and _same_server(base_url, local["base_url"]))


def api_key_for(base_url: str, api_key: str = "") -> str:
    """The key to send: the one given, else ``OMLX_API_KEY``, else the key in omlx's own
    settings when ``base_url`` is the omlx server on this computer. So the key is read where
    omlx keeps it and never has to be copied into the agent's settings."""
    key = (api_key or "").strip()
    if key:
        return key
    local = omlx_local()
    if local and base_url and _same_server(base_url, local["base_url"]):
        return (os.environ.get("OMLX_API_KEY") or "").strip() or local["api_key"]
    return ""


def headers(base_url: str, api_key: str = "") -> Dict[str, str]:
    """Request headers; no Authorization line for a server that needs no key."""
    out = {"Content-Type": "application/json"}
    key = api_key_for(base_url, api_key)
    if key:
        out["Authorization"] = f"Bearer {key}"
    return out


def server_label(base_url: str) -> str:
    """Short name for where a model runs: ``omlx``, or the host."""
    if is_local_omlx(base_url):
        return "omlx"
    u = urlparse(base_url or "")
    return (u.hostname or base_url or "server") + (f":{u.port}" if u.port else "")


def is_private_server(base_url: str) -> bool:
    """True for a server on this computer or the local network (not a public hosted API)."""
    import ipaddress

    host = (urlparse(base_url or "").hostname or "").lower()
    if host in _LOCAL_HOSTS or host.endswith((".local", ".lan", ".home")) or (host and "." not in host):
        return True
    try:
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return False


def apply_thinking(body: dict, base_url: str, think_value: Any) -> None:
    """Carry the ``thinking`` setting to a local server (omlx, vLLM and llama.cpp read
    ``chat_template_kwargs.enable_thinking``; a level also goes as ``reasoning_effort``).

    Nothing is added for a public hosted API, which rejects fields it does not know, or when
    the user already set either field in the generation options.
    """
    if think_value is None or not is_private_server(base_url):
        return
    if "chat_template_kwargs" in body or "reasoning_effort" in body:
        return
    body["chat_template_kwargs"] = {"enable_thinking": bool(think_value)}
    if isinstance(think_value, str) and think_value in ("low", "medium", "high"):
        body["reasoning_effort"] = think_value


# --- what the server says about its models --------------------------------------------------


def list_models(base_url: str, api_key: str = "", *, timeout: float = 5.0, refresh: bool = False) -> List[dict]:
    """The entries of ``GET /models`` (cached per server; raises when it cannot be read)."""
    base = (base_url or "").rstrip("/")
    if refresh or base not in _MODELS_CACHE:
        import requests

        r = requests.get(f"{base}/models", headers=headers(base, api_key), timeout=timeout)
        r.raise_for_status()
        data = r.json()
        rows = data.get("data") if isinstance(data, dict) else data
        _MODELS_CACHE[base] = [m for m in (rows or []) if isinstance(m, dict) and m.get("id")]
    return _MODELS_CACHE[base]


def model_names(base_url: str, api_key: str = "", **kw) -> List[str]:
    return sorted({str(m["id"]) for m in list_models(base_url, api_key, **kw)})


def cached_model_names(base_url: str) -> Optional[List[str]]:
    rows = _MODELS_CACHE.get((base_url or "").rstrip("/"))
    return None if rows is None else sorted({str(m["id"]) for m in rows})


def context_from_model_entry(entry: dict) -> int:
    """A model's context window from its ``/models`` entry; 0 when the server does not say.

    omlx and vLLM use ``max_model_len``; others ``context_length``, ``context_window``,
    ``max_context_length``, or (llama.cpp) ``meta.n_ctx_train``.
    """
    places = [entry, entry.get("meta") if isinstance(entry.get("meta"), dict) else {}]
    for where in places:
        for key in ("max_model_len", "context_length", "context_window", "max_context_length", "n_ctx", "n_ctx_train"):
            try:
                n = int(where.get(key) or 0)
            except (TypeError, ValueError):
                n = 0
            if n > 0:
                return n
    return 0


def model_context(base_url: str, api_key: str, model: str, *, timeout: float = 5.0) -> int:
    """Context window of ``model`` as the server reports it; 0 when unknown or unreachable."""
    import time

    base = (base_url or "").rstrip("/")
    if time.time() < _UNREACHABLE_UNTIL.get(base, 0):
        return 0  # asked a moment ago and got no answer: do not make every turn wait
    try:
        for entry in list_models(base, api_key, timeout=timeout):
            if str(entry.get("id")) == model:
                return context_from_model_entry(entry)
    except Exception:
        _UNREACHABLE_UNTIL[base] = time.time() + 60
    return 0


def context_is_cached(base_url: str) -> bool:
    return (base_url or "").rstrip("/") in _MODELS_CACHE


def omlx_default_model(base_url: str, api_key: str = "", *, timeout: float = 5.0) -> str:
    """The model an omlx server would use by default: the one in memory, else its configured
    default, else the first it lists ("" when the server cannot be reached)."""
    import requests

    base = (base_url or "").rstrip("/")
    hdrs = headers(base, api_key)
    try:
        r = requests.get(f"{base}/models/status", headers=hdrs, timeout=timeout)
        r.raise_for_status()
        loaded = [m.get("id") for m in (r.json().get("models") or []) if isinstance(m, dict) and m.get("loaded")]
        if loaded:
            return str(loaded[0])
    except Exception:
        pass
    try:
        root = base[: -len("/v1")] if base.endswith("/v1") else base
        r = requests.get(f"{root}/health", headers=hdrs, timeout=timeout)
        r.raise_for_status()
        if r.json().get("default_model"):
            return str(r.json()["default_model"])
    except Exception:
        pass
    try:
        names = model_names(base, api_key, timeout=timeout)
        return names[0] if names else ""
    except Exception:
        return ""


# --- message and usage shapes ---------------------------------------------------------------


def current_request_start(messages: list) -> int:
    """Where the request being worked on begins: the index after the last user message.
    A note the user added while the model worked continues the request; it does not start one."""
    from agentlib.steering import is_steer_message

    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], dict) and messages[i].get("role") == "user" and not is_steer_message(messages[i]):
            return i + 1
    return 0


def without_old_reasoning(messages: list, return_reasoning: bool) -> list:
    """``messages`` as an Ollama server is sent them: each assistant message keeps its
    ``thinking`` only when it belongs to the request being worked on, and only when
    reasoning is returned at all."""
    start = current_request_start(messages) if return_reasoning else len(messages)
    out = []
    for i, m in enumerate(messages):
        if isinstance(m, dict) and "thinking" in m and (i < start or m.get("role") != "assistant" or not m.get("thinking")):
            m = {k: v for k, v in m.items() if k != "thinking"}
        out.append(m)
    return out


def image_data_url(image: Any) -> str:
    """An image a message carries (base64 text, or already a URL) as a URL a server can be sent."""
    s = str(image or "").strip()
    if s.startswith(("data:", "http://", "https://")):
        return s
    kind = "jpeg" if s.startswith("/9j/") else "gif" if s.startswith("R0lGOD") else "webp" if s.startswith("UklGR") else "png"
    return f"data:image/{kind};base64,{s}"


def to_openai_messages(messages: list, return_reasoning: bool = False, *, image_parts: bool = True) -> list:
    """The conversation as an OpenAI-style server expects it.

    A user message's ``images`` become ``image_url`` parts of its content; with
    ``image_parts`` off they are left as ``images`` for the caller to place.

    Tool-call arguments become JSON text, every call has an id, and every tool result names
    the id of the call it answers. Fields such servers do not know (``thinking``,
    ``tool_name``) are left out.

    With ``return_reasoning``, an assistant message of the request being worked on (after
    the last user message) carries the reasoning that led to it, as ``reasoning_content``.
    Models that reason are trained to see it there: it holds the plan the tool calls follow.
    """
    reasoning_from = current_request_start(messages) if return_reasoning else len(messages)
    out: list = []
    pending: List[str] = []  # ids of calls not answered yet, oldest first
    serial = 0
    for index, m in enumerate(messages):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        thought = m.get("thinking") if role == "assistant" and index >= reasoning_from else None
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            pending = []
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if not isinstance(fn, dict):
                    continue
                args = fn.get("arguments")
                if not isinstance(args, str):
                    args = json.dumps(args if args is not None else {}, ensure_ascii=False)
                serial += 1
                cid = str(tc.get("id") or "").strip() or f"call_{serial}"
                pending.append(cid)
                calls.append({"id": cid, "type": "function", "function": {"name": str(fn.get("name") or ""), "arguments": args}})
            row: Dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
            if calls:
                row["tool_calls"] = calls
            if thought:
                row["reasoning_content"] = thought
            out.append(row)
        elif role == "tool":
            cid = str(m.get("tool_call_id") or "").strip()
            if cid in pending:
                pending.remove(cid)
            elif pending:
                cid = pending.pop(0)
            if not cid:
                # No call to answer (the call was summarised away): say it as plain text.
                name = str(m.get("tool_name") or "tool")
                out.append({"role": "user", "content": f"[Result of {name}]\n{m.get('content') or ''}"})
                continue
            out.append({"role": "tool", "tool_call_id": cid, "content": str(m.get("content") or "")})
        else:
            row = {"role": role, "content": m.get("content") if m.get("content") is not None else ""}
            if m.get("images") and role == "user" and image_parts:
                row["content"] = [{"type": "text", "text": str(row["content"])}] + [
                    {"type": "image_url", "image_url": {"url": image_data_url(i)}} for i in m["images"]
                ]
            elif m.get("images"):
                row["images"] = m["images"]
            if thought:
                row["reasoning_content"] = thought
            out.append(row)
    return out


def normalise_reply(msg: dict) -> Tuple[dict, str]:
    """A reply from an OpenAI-style server in the agent's own shape.

    Tool-call arguments arrive as JSON text and are stored as objects. Returns
    ``(message, error)``; ``error`` is set when a call's arguments are not complete JSON,
    which is what a reply cut off by the context window or the output limit looks like.
    """
    calls = msg.get("tool_calls")
    if not calls:
        return msg, ""
    fixed = []
    for tc in calls:
        if not isinstance(tc, dict):
            continue
        fn = dict(tc.get("function") or {})
        args = fn.get("arguments")
        if isinstance(args, str):
            text = args.strip()
            try:
                parsed = json.loads(text) if text else {}
            except json.JSONDecodeError as e:
                return msg, f'invalid tool call arguments for "{fn.get("name")}": {e.msg} (the reply was cut off)'
            fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
        row = {"function": fn}
        if tc.get("id"):
            row["id"] = tc["id"]
        fixed.append(row)
    return {**msg, "tool_calls": fixed}, ""


def usage_in_agent_shape(usage: Any) -> Optional[dict]:
    """OpenAI-style ``usage`` with the field names the rest of the agent reads
    (``prompt_eval_count``, ``eval_count``, durations in nanoseconds)."""
    if not isinstance(usage, dict):
        return None
    try:
        prompt = int(usage.get("prompt_tokens") if usage.get("prompt_tokens") is not None else usage.get("input_tokens"))
        made = int(usage.get("completion_tokens") if usage.get("completion_tokens") is not None else usage.get("output_tokens") or 0)
    except (TypeError, ValueError):
        return None
    out: Dict[str, Any] = {"prompt_eval_count": prompt, "eval_count": made}
    for src, dst in (("generation_duration", "eval_duration"), ("prompt_eval_duration", "prompt_eval_duration"), ("total_time", "total_duration")):
        try:
            if usage.get(src) is not None:
                out[dst] = int(float(usage[src]) * 1e9)  # omlx reports seconds
        except (TypeError, ValueError):
            pass
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        out["cached_tokens"] = details["cached_tokens"]
    return out
