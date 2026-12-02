"""
Global in-memory named lists (FIFO) for agents and the REPL.

**LLM tools** (enable the ``queue`` toolset): ``list_add``, ``list_remove``, ``list_peek``,
``list_length``, ``list_clear``, ``list_names``.

**REPL** (after ``/load extensions/queue_control.py``): ``/queue show lists``,
``/queue <name> add …``, ``remove``, ``peek``, ``length``, ``clear``, ``save <file>``, ``load <file>``.

``list_remove`` and ``list_peek`` return the literal ``<empty>`` when the list is missing or empty.
"""

from __future__ import annotations

import json
from collections import deque
from threading import RLock
from typing import Dict, List

from agentlib.coercion import scalar_to_str

_EMPTY = "<empty>"
_LOCK = RLock()
_STORE: Dict[str, deque[str]] = {}


def reset_queues_for_testing() -> None:
    """Clear all lists (for tests only)."""
    with _LOCK:
        _STORE.clear()


def _norm_listname(raw: object) -> str:
    return scalar_to_str(raw, "").strip()


def queue_add(name: str, data: str) -> str:
    name = _norm_listname(name)
    data = scalar_to_str(data, "")
    if not name:
        return "Error: list name is empty."
    if not data:
        return "Error: data is empty."
    with _LOCK:
        d = _STORE.setdefault(name, deque())
        d.append(data)
        n = len(d)
    return f"Added to list {name!r} (length {n})."


def queue_remove(name: str) -> str:
    name = _norm_listname(name)
    if not name:
        return "Error: list name is empty."
    with _LOCK:
        d = _STORE.get(name)
        if not d:
            return _EMPTY
        item = d.popleft()
    return item


def queue_peek(name: str) -> str:
    name = _norm_listname(name)
    if not name:
        return "Error: list name is empty."
    with _LOCK:
        d = _STORE.get(name)
        if not d:
            return _EMPTY
        item = d[0]
    return item


def queue_length(name: str) -> str:
    name = _norm_listname(name)
    if not name:
        return "Error: list name is empty."
    with _LOCK:
        d = _STORE.get(name)
        n = len(d) if d else 0
    return str(n)


def queue_clear(name: str) -> str:
    name = _norm_listname(name)
    if not name:
        return "Error: list name is empty."
    with _LOCK:
        had = name in _STORE and len(_STORE[name]) > 0
        _STORE[name] = deque()
    return f"List {name!r} emptied." if had else f"List {name!r} was already empty."


def queue_all_stats() -> str:
    """Tab-separated ``name<TAB>length`` lines for every list (for ``list_names`` tool)."""
    with _LOCK:
        names = sorted(_STORE.keys())
        rows: List[str] = []
        for nm in names:
            rows.append(f"{nm}\t{len(_STORE[nm])}")
    if not rows:
        return "No lists exist yet."
    return "\n".join(rows)


def format_show_lists() -> str:
    """Human-readable ``/queue show lists`` output."""
    with _LOCK:
        names = sorted(_STORE.keys())
        if not names:
            return "(no lists)"
        lines = [f"  {nm}  ({len(_STORE[nm])} items)" for nm in names]
    return "Lists:\n" + "\n".join(lines)


def queue_save(name: str, path: str) -> str:
    name = _norm_listname(name)
    path = scalar_to_str(path, "").strip()
    if not name:
        return "Error: list name is empty."
    if not path:
        return "Error: filename is empty."
    with _LOCK:
        d = _STORE.get(name)
        items = list(d) if d else []
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=2)
    except OSError as e:
        return f"Error: {e}"
    return f"Wrote {len(items)} item(s) from {name!r} to {path!r}."


def queue_load(name: str, path: str) -> str:
    name = _norm_listname(name)
    path = scalar_to_str(path, "").strip()
    if not name:
        return "Error: list name is empty."
    if not path:
        return "Error: filename is empty."
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except OSError as e:
        return f"Error: could not read file: {e}"
    except json.JSONDecodeError as e:
        return f"Error: invalid JSON: {e}"
    if not isinstance(raw, list):
        return "Error: JSON root must be an array of strings."
    items: List[str] = []
    for i, x in enumerate(raw):
        if isinstance(x, str):
            items.append(x)
        elif isinstance(x, (int, float, bool)):
            items.append(str(x))
        else:
            return f"Error: item at index {i} is not a string."
    with _LOCK:
        _STORE[name] = deque(items)
    return f"Loaded {len(items)} item(s) into {name!r} from {path!r}."


# --- tool handlers (params dict) ---


def _first(params: dict, *keys: str) -> str:
    p = params if isinstance(params, dict) else {}
    for k in keys:
        if p.get(k) is not None:
            return scalar_to_str(p.get(k), "")
    return ""


def _list_name(params: dict) -> str:
    return _first(params, "listname", "name", "list")


def tool_list_add(params: dict) -> str:
    return queue_add(_list_name(params), _first(params, "data", "value", "item", "text"))


def tool_list_remove(params: dict) -> str:
    return queue_remove(_list_name(params))


def tool_list_peek(params: dict) -> str:
    return queue_peek(_list_name(params))


def tool_list_length(params: dict) -> str:
    return queue_length(_list_name(params))


def tool_list_clear(params: dict) -> str:
    return queue_clear(_list_name(params))


def tool_list_names(params: dict) -> str:
    _ = params
    return queue_all_stats()


_NAME_PROP = {"type": "string", "description": "Name of the list."}
_NAME_ONLY_SCHEMA = {
    "type": "object",
    "properties": {"listname": _NAME_PROP},
    "required": ["listname"],
    "additionalProperties": True,
}

TOOLSET = {
    "name": "queue",
    "description": "Named first-in-first-out lists kept in memory, for holding items between steps.",
    "triggers": ["queue", "scratch", "fifo", "named list"],
    "tools": [
        {
            "id": "list_add",
            "description": "Add one text item to the end of a named list. The list is created if it does not exist.",
            "aliases": ("list_put", "queue put", "enqueue"),
            "parameters_schema": {
                "type": "object",
                "properties": {
                    "listname": _NAME_PROP,
                    "data": {"type": "string", "description": "The text to add."},
                },
                "required": ["listname", "data"],
                "additionalProperties": True,
            },
            "returns": "Confirmation with the new length.",
            "handler": tool_list_add,
        },
        {
            "id": "list_remove",
            "description": (
                f"Take the oldest item off a named list and return it. Returns {_EMPTY} when the list is empty."
            ),
            "aliases": ("queue pop", "dequeue"),
            "parameters_schema": _NAME_ONLY_SCHEMA,
            "returns": f"The item text, or {_EMPTY}.",
            "handler": tool_list_remove,
        },
        {
            "id": "list_peek",
            "description": (
                f"Return the oldest item of a named list without removing it. Returns {_EMPTY} when the list is empty."
            ),
            "aliases": ("queue peek",),
            "parameters_schema": _NAME_ONLY_SCHEMA,
            "returns": f"The item text, or {_EMPTY}.",
            "handler": tool_list_peek,
        },
        {
            "id": "list_length",
            "description": "Return how many items a named list holds (0 if it does not exist).",
            "aliases": ("queue length", "list size"),
            "parameters_schema": _NAME_ONLY_SCHEMA,
            "returns": "A number.",
            "handler": tool_list_length,
        },
        {
            "id": "list_clear",
            "description": "Remove every item from a named list.",
            "aliases": ("queue clear", "empty list"),
            "parameters_schema": _NAME_ONLY_SCHEMA,
            "handler": tool_list_clear,
        },
        {
            "id": "list_names",
            "description": "Show every list and how many items it holds. Use it when you do not know the list names.",
            "aliases": ("list_all", "queue list", "show lists"),
            "parameters_schema": {"type": "object", "properties": {}, "additionalProperties": True},
            "returns": "One line per list: the name, a tab, the item count.",
            "handler": tool_list_names,
        },
    ],
}
