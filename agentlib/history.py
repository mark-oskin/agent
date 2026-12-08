"""Reading an agent's history: the full record of a conversation, which compaction never shortens.

Used by the ``history`` toolset (so a model can look up what a summary dropped) and by the
``/history`` command. Entries are the message dicts of ``AgentSession.history``; entry numbers
shown to models and users start at 1.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from typing import Any, List, Optional, Tuple

_WHO = {"user": "User", "assistant": "Assistant", "tool": "Tool result", "system": "System", "note": "Note"}


def calls_text(entry: dict) -> str:
    """The tool calls of an assistant entry, one per line: ``called read_file(path="a.py")``."""
    out = []
    for call in entry.get("tool_calls") or []:
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict):
            continue
        args = fn.get("arguments")
        if isinstance(args, str):
            shown = args
        else:
            try:
                shown = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in (args or {}).items())
            except Exception:
                shown = str(args)
        out.append(f"called {fn.get('name')}({shown})")
    return "\n".join(out)


def entry_text(entry: dict) -> str:
    """Everything in an entry that can be read or searched."""
    content = entry.get("content")
    parts = [content.strip()] if isinstance(content, str) and content.strip() else []
    calls = calls_text(entry)
    if calls:
        parts.append(calls)
    return "\n".join(parts)


def who(entry: dict) -> str:
    label = _WHO.get(str(entry.get("role") or ""), str(entry.get("role") or "?"))
    if entry.get("role") == "tool" and entry.get("tool_name"):
        label += f" ({entry['tool_name']})"
    return label


def when(entry: dict) -> str:
    try:
        return _dt.datetime.fromtimestamp(float(entry["time"])).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return ""


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f" … [{len(text) - limit} more characters]"


def render(index: int, entry: dict, max_chars: int = 2000) -> str:
    """One entry, headed by its number: ``[12] Assistant, 2026-12-08 09:14``."""
    stamp = when(entry)
    head = f"[{index + 1}] {who(entry)}" + (f", {stamp}" if stamp else "")
    return f"{head}\n{_clip(entry_text(entry), max_chars)}"


def _words(query: str) -> List[str]:
    return [w for w in re.findall(r"[^\s\"']+", (query or "").lower()) if w]


def _snippet(text: str, words: List[str], width: int) -> str:
    low = text.lower()
    hits = [low.find(w) for w in words if w in low]
    at = min(hits) if hits else 0
    start = max(0, at - width // 3)
    piece = text[start : start + width].replace("\n", " ")
    return ("… " if start > 0 else "") + piece.strip() + (" …" if start + width < len(text) else "")


def search(history: list, query: str, limit: int = 8) -> List[Tuple[int, dict]]:
    """Entries that contain the query, newest first.

    An entry with the whole phrase ranks first, then one with every word, then, only when
    nothing has every word, the entries with the most of them.
    """
    phrase = " ".join((query or "").lower().split())
    words = _words(query)
    if not words:
        return []
    scored = []
    for i, e in enumerate(history):
        if not isinstance(e, dict) or e.get("role") == "note":
            continue
        low = entry_text(e).lower()
        if not low:
            continue
        found = sum(1 for w in words if w in low)
        if not found:
            continue
        rank = 3 if phrase in low else (2 if found == len(words) else 1)
        scored.append((rank, found, i, e))
    if not scored:
        return []
    best = max(r for r, _f, _i, _e in scored)
    keep = [s for s in scored if s[0] == best] if best > 1 else scored
    keep.sort(key=lambda s: (s[0], s[1], s[2]), reverse=True)
    return [(i, e) for _r, _f, i, e in keep[: max(1, int(limit))]]


def search_report(history: list, query: str, limit: int = 8, width: int = 300) -> str:
    hits = search(history, query, limit)
    if not hits:
        return f"Nothing in the history contains {query!r}. The history has {len(history)} entries."
    words = _words(query)
    lines = [f"{len(hits)} match{'' if len(hits) == 1 else 'es'} for {query!r}, newest first:"]
    for i, e in hits:
        stamp = when(e)
        lines.append(f"[{i + 1}] {who(e)}" + (f", {stamp}" if stamp else "") + f": {_snippet(entry_text(e), words, width)}")
    return "\n".join(lines)


def read_report(history: list, first: int, count: int = 5, max_chars: int = 4000) -> str:
    """Entries ``first`` .. ``first + count - 1`` (numbered from 1) in full."""
    n = len(history)
    if n == 0:
        return "The history is empty."
    first = max(1, min(int(first), n))
    count = max(1, min(int(count), 20))
    chosen = range(first - 1, min(n, first - 1 + count))
    body = "\n\n".join(render(i, history[i], max_chars) for i in chosen)
    return f"History entries {first} to {chosen[-1] + 1} of {n}:\n\n{body}"


def export_markdown(history: list, title: str = "Conversation") -> str:
    out = [f"# {title}", ""]
    for e in history:
        if not isinstance(e, dict):
            continue
        text = entry_text(e)
        if not text:
            continue
        stamp = when(e)
        if e.get("role") == "note":
            out += [f"*{text}*", ""]
            continue
        out += [f"## {who(e)}" + (f" ({stamp})" if stamp else ""), "", text, ""]
    return "\n".join(out)


def session_history(session: Any) -> Optional[list]:
    """The session's history, brought up to date with what was said in the turn so far."""
    if session is None:
        return None
    try:
        session.history_sync()
    except Exception:
        pass
    return session.history
