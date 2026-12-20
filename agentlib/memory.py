"""Memory files: facts the agent keeps from one conversation to the next.

A memory file is plain Markdown, one fact to a line, each with the date it was written.
``/memory`` (``extensions/memory.py``) puts such files into the conversation and saves new
facts to one of them; the ``memory_write`` tool (``tools/memory.py``) lets the model add a
fact itself. This module is what the two share: the state kept on a session, and reading,
writing and parsing the files.
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

STATE_ATTR = "_memory_state"
# How a memory file's message in the conversation begins; also how it is told apart.
CONTEXT_MARK = "Memory file "
FACT_CHARS = 400


@dataclass
class MemoryState:
    """What ``/memory`` is doing in one session."""

    file: Optional[Path] = None  # the file facts are saved to; None when not started
    loaded: List[Path] = field(default_factory=list)  # files put into the conversation
    mark: int = 0  # how much of the session's history has been looked through for facts
    checked: int = 0  # how much of it has been read for words like "remember"
    saved: int = 0  # facts saved in this session


def state_of(session, create: bool = False) -> Optional[MemoryState]:
    st = getattr(session, STATE_ATTR, None)
    if st is None and create:
        st = MemoryState()
        setattr(session, STATE_ATTR, st)
    return st


def read_text(path: Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def context_message(path: Path, text: str, cap: int) -> dict:
    """The message that puts a memory file into the conversation."""
    body = (text or "").strip()
    if not body:
        body = "(The file is empty so far.)"
    elif cap > 0 and len(body) > cap:
        body = body[:cap].rstrip() + f"\n[... the file goes on; read the rest of {path} with a file tool if it is needed ...]"
    head = (
        f"{CONTEXT_MARK}{path} (notes kept from earlier conversations with this user; "
        "take them as true unless the user now says otherwise):"
    )
    return {"role": "system", "content": f"{head}\n\n{body}"}


def is_context_message(m: object) -> bool:
    return isinstance(m, dict) and m.get("role") == "system" and str(m.get("content") or "").startswith(CONTEXT_MARK)


_BULLET = r"^\s*(?:[-*•]|\d+[.)])\s+"
_DATE = r"^\d{4}-\d{2}-\d{2}\s*[:—–-]\s*"


def clean_fact(text: str) -> str:
    """One fact as one line: no bullet, no date of its own, no line breaks."""
    t = " ".join(str(text or "").split())
    t = re.sub(_BULLET, "", t)
    t = re.sub(_DATE, "", t).strip()
    return t[:FACT_CHARS].rstrip()


def parse_facts(reply: str, limit: int = 8) -> List[str]:
    """The facts in a model's reply: its bulleted lines. ``NONE``, or no bullets, is no facts."""
    text = (reply or "").strip()
    if not text or re.match(r"(?i)^\W*none\b", text):
        return []
    out: List[str] = []
    for line in text.splitlines():
        if not re.match(_BULLET, line):
            continue
        fact = clean_fact(line)
        if len(fact) >= 8 and not re.fullmatch(r"(?i)none\.?", fact):
            out.append(fact)
    return out[:limit]


def _key(fact: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", clean_fact(fact).lower()).strip()


def facts_in(text: str) -> List[str]:
    """The facts a memory file holds, without their bullets and dates."""
    return [clean_fact(ln) for ln in (text or "").splitlines() if re.match(_BULLET, ln) and clean_fact(ln)]


def append_facts(path: Path, facts: List[str], today: Optional[datetime.date] = None) -> List[str]:
    """Add ``facts`` to the file, each on a dated line. Returns those added: a fact the file
    already holds, word for word, is left out."""
    path = Path(path)
    text = read_text(path)
    have = {_key(f) for f in facts_in(text)}
    day = (today or datetime.date.today()).isoformat()
    added: List[str] = []
    for raw in facts:
        fact = clean_fact(raw)
        if not fact or _key(fact) in have:
            continue
        have.add(_key(fact))
        added.append(fact)
    if not added:
        return []
    path.parent.mkdir(parents=True, exist_ok=True)
    lead = "" if not text or text.endswith("\n") else "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(lead + "".join(f"- {day}: {fact}\n" for fact in added))
    return added
