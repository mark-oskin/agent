"""History tools: look up what was said earlier in this conversation, word for word.

When a conversation outgrows the model's context window, older messages are replaced by a
summary. The full record is kept (``AgentSession.history``); these tools read it. The toolset
is switched on for a session the first time its context is summarised.
"""

from __future__ import annotations

from typing import Any, Optional


def _history() -> Optional[list]:
    from agentlib.history import session_history
    from agentlib.session_context import current_session

    return session_history(current_session())


def _first(params: dict, *keys: str) -> Optional[object]:
    for k in keys:
        v = (params or {}).get(k)
        if v is not None and str(v).strip() != "":
            return v
    return None


def _int(value: object, default: int) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def history_search(params: dict) -> str:
    from agentlib import history as H

    hist = _history()
    if hist is None:
        return "history_search error: no session is running this tool."
    query = str(_first(params, "query", "text", "q", "search", "pattern") or "").strip()
    if not query:
        return "history_search error: give the words to look for."
    report = H.search_report(hist, query, _int(_first(params, "limit", "max", "count"), 8))
    if report.startswith("Nothing"):
        return report + " Try fewer or different words."
    return report + "\nhistory_read with one of these numbers shows that entry, and those after it, in full."


def history_read(params: dict) -> str:
    from agentlib import history as H

    hist = _history()
    if hist is None:
        return "history_read error: no session is running this tool."
    first = _first(params, "entry", "from", "number", "start", "index", "id")
    if first is None:
        return "history_read error: give the entry number, as shown in [brackets] by history_search."
    n = _int(first, 0)
    if n < 1:
        return "history_read error: entry is a number, 1 or more."
    return H.read_report(hist, n, _int(_first(params, "count", "limit", "n"), 3))


_TOOLS = [
    {
        "id": "history_search",
        "description": (
            "Search everything said and done earlier in this conversation, including what the "
            "summary of older messages left out. Use it when you need an exact earlier value, "
            "name, path, command, or result and it is not in the messages you can see."
        ),
        "aliases": ("search_history", "recall", "history_find", "conversation_search"),
        "parameters_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Words to look for, e.g. 'MAX_SHELLS' or 'deploy command'."},
                "limit": {"type": "integer", "description": "Most matches to return (default 8)."},
            },
            "required": ["query"],
            "additionalProperties": True,
        },
        "returns": "Text: numbered matching entries, newest first, each with a short excerpt.",
        "handler": history_search,
        "repeatable": True,
    },
    {
        "id": "history_read",
        "description": "Read earlier entries of this conversation in full, starting at an entry number from history_search.",
        "aliases": ("read_history", "history_show", "history_get"),
        "parameters_schema": {
            "type": "object",
            "properties": {
                "entry": {"type": "integer", "description": "The entry number to start at."},
                "count": {"type": "integer", "description": "How many entries to read (default 3, at most 20)."},
            },
            "required": ["entry"],
            "additionalProperties": True,
        },
        "returns": "Text: the entries, each headed by its number, who said it and when.",
        "handler": history_read,
        "repeatable": True,
    },
]

TOOLSET = {
    "name": "history",
    "description": "Look up what was said earlier in this conversation, word for word.",
    "triggers": [],
    "tools": _TOOLS,
}
