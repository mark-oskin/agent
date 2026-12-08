"""Heuristics and follow-up copy for written-deliverable (document) tasks."""

from __future__ import annotations

import re
from typing import Callable


_MAKE_A_DOCUMENT_RE = re.compile(
    r"\b(write|draft|compose|produce|prepare|author|create|generate|put\s+together|give\s+me|i\s+need|i\s+want)\b"
    r"(?:\s+(?!and\b|then\b|to\b|that\b|which\b)[\w'-]+){0,4}?\s+"
    r"(?:a|an|the|my|our|this|that|some)\s+(?:(?!and\b|then\b|to\b|that\b|which\b)[\w'-]+\s+){0,4}?"
    r"(document|essay|report|manuscript|white\s*paper|writeup|write-up)\b"
)


def user_wants_written_deliverable(user_query: str) -> bool:
    """Heuristic: user asked for a substantive written artifact (not just Q&A)."""
    q = (user_query or "").strip().lower()
    if not q:
        return False
    if re.search(r"\b(write|draft|compose)\b", q) and re.search(
        r"\b(letter|memo|e-?mail)\b", q
    ):
        return True
    # A piece of writing must be asked FOR: a verb of making, then the thing, a few words apart.
    # The noun alone is not enough ("read the document and tell me...", "report the cat's name").
    if _MAKE_A_DOCUMENT_RE.search(q):
        return True
    if re.search(r"\b(page|pages)\b", q) and re.search(
        r"\b(write|draft|produce|author|compose|deliver)\b", q
    ):
        return True
    if re.search(r"\bwrite\s+the\s+document\b", q) or re.search(r"\bdon't\s+just\s+do\s+the\s+outline\b", q):
        return True
    return False


def deliverable_skip_mandatory_web(user_query: str) -> bool:
    """
    Do not inject router-mandated search_web for written deliverables unless the user asked for
    research, citations, or web-grounded facts. Otherwise models often mirror the whole prompt as
    a search query and loop on identical searches (extra JSON keys also used to bypass dedupe).
    """
    if not user_wants_written_deliverable(user_query):
        return False
    q = (user_query or "").strip().lower()
    if re.search(
        r"\b(sources|citations?|references?|bibliograph(y|ies)|research)\b|"
        r"\blook\s*up\b|\bverify\s+online\b|from\s+(the\s+)?web\b|"
        r"\bfrom\s+news\b|\bwikipedia\b|\binclude\s+urls?\b|"
        r"\bcurrent\s+events\b|\blatest\s+news\b|\baccording\s+to\s+the\b",
        q,
    ):
        return False
    return True


def deliverable_followup_block(path: str, scalar_to_str: Callable, *, native: bool = False) -> str:
    p = scalar_to_str(path, "").strip()
    where = "your reply" if native else "the answer string"
    return (
        "The user asked for a written document, not a summary. "
        f'Read the file you wrote with read_file (path "{p}"), then put the FULL document text in {where}.'
    )


def answer_missing_written_body(answer: str, file_chars: int) -> bool:
    """True if final answer omits most of the written file content."""
    a = (answer or "").strip()
    if file_chars <= 0:
        return False
    if len(a) < int(file_chars * 0.85):
        return True
    return False


def deliverable_first_answer_followup(
    user_query: str, proposed_answer: str, *, native: bool = False
) -> str:
    """Nudge when the user asked for a letter/document and the model answered without tools."""
    how = (
        "Reply in plain text with the complete writing"
        if native
        else 'Reply with {"action":"answer","answer":"..."} holding the complete writing'
    )
    return (
        "The user asked for a finished piece of writing (letter, memo, email, document). "
        "Your reply must be the full text itself, ready to send or publish, from the first line "
        "to the last, with no commentary about it. "
        f"{how}, or save it with write_file, read it back with read_file, and then give the full text."
    )
