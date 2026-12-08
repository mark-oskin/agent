"""The ``/history`` command: read, search and export an agent's full conversation."""

from __future__ import annotations

import os
from typing import Any

from agentlib import history as H

HISTORY_USAGE = (
    "/history — the full conversation, including what was summarised out of the model's context\n\n"
    "  /history [N]              The last N entries (default 10), shortened\n"
    "  /history search WORDS     Entries that contain the words, newest first\n"
    "  /history read N [COUNT]   Entry N in full, and the COUNT - 1 after it (default 1)\n"
    "  /history save FILE        Write the whole conversation to FILE as Markdown\n\n"
    "Entries are numbered from 1. /clear empties the history; /compact and automatic\n"
    "summarising do not."
)


def cmd_history(session: Any, line: str) -> str:
    """Run one ``/history`` line and return the text to show."""
    hist = H.session_history(session) or []
    rest = line.strip().split(None, 1)[1].strip() if len(line.strip().split(None, 1)) > 1 else ""
    words = rest.split()
    verb = words[0].lower() if words else ""
    if verb in ("help", "-h", "--help"):
        return HISTORY_USAGE
    if not hist:
        return "The history is empty."
    in_context = len(session.messages)
    head = f"{len(hist)} entries in the history; the model's context holds {in_context} message{'' if in_context == 1 else 's'}."

    if verb == "search":
        query = rest.split(None, 1)[1].strip() if len(words) > 1 else ""
        if not query:
            return "Usage: /history search WORDS"
        return H.search_report(hist, query, 20)
    if verb == "read":
        try:
            first = int(words[1])
            count = int(words[2]) if len(words) > 2 else 1
        except (IndexError, ValueError):
            return "Usage: /history read N [COUNT]"
        return H.read_report(hist, first, count, max_chars=100000)
    if verb == "save":
        target = rest.split(None, 1)[1].strip() if len(words) > 1 else ""
        if not target:
            return "Usage: /history save FILE"
        path = os.path.expanduser(target)
        if not os.path.isabs(path):
            path = os.path.join(session.session_cwd, path)
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(H.export_markdown(hist))
        except OSError as e:
            return f"/history save: {e}"
        return f"Wrote {len(hist)} entries to {path}."
    if verb and not verb.isdigit():
        return f"/history: unknown subcommand {verb!r}.\n\n{HISTORY_USAGE}"
    n = max(1, int(verb)) if verb else 10
    start = max(0, len(hist) - n)
    body = "\n\n".join(H.render(i, hist[i], 400) for i in range(start, len(hist)))
    return f"{head}\n\n{body}"
