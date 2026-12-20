"""
``/explain``: an account of how the last answer was reached, from the record of the run.

Load with ``/load extensions/explain.py`` (from the repo root) or an absolute path.

    /explain              how the last request was handled
    /explain QUESTION     answer a question about it ("why did you skip the tests?")
    /explain fold         add the last explanation to the conversation

The record is what the session kept of the last request: the reasoning of each step, the
tools that were called with what, what they returned, and the answer. The model is given
that record in a request outside the conversation and asked to report on it: what was
done, what was assumed, what was considered and dropped, and where the record does not
explain a step. It is told not to defend the answer.

The explanation is shown and nothing else: it is not added to the conversation, so it
cannot colour later answers. ``/explain fold`` adds it, as a question and its answer, when
it is worth having there.

It explains what the model wrote while it worked. That is good evidence of what was
considered and weaker evidence of why the answer came out as it did.
"""

from __future__ import annotations

import json
from typing import List, Optional, Tuple

from agentlib.context.compaction import context_limit_tokens
from agentlib.llm.profile import effective_ollama_model_from_profile
from agentlib.repl_extensions import ReplExtensionRegistry
from agentlib.session import SessionLineResult
from agentlib.sink import sink_print_compat

USAGE = "Usage: /explain [QUESTION]   or   /explain fold"
_LAST = "_explain_last"

# How much of one step is shown. Reasoning is cut in the middle: it opens with what the
# step set out to do and closes with what it settled on.
REASONING_CHARS = 6000
RESULT_CHARS = 1500
ARG_CHARS = 3000  # room for a script or a file that a step wrote
_MAX_RECORD_CHARS = 60000

GENERAL = (
    "Describe how the answer was reached, for the person who made the request. Cover, briefly: "
    "what was done, in order; the assumptions that were made; the alternatives that were "
    "considered and dropped; anything the reasoning was unsure of; and anything in the record "
    "that the answer does not reflect."
)
PROMPT = (
    "Below is the record of how an AI assistant handled one request: the request, then each "
    "step in order (its reasoning, the tools it called and what they returned), then the answer "
    "it gave.\n\n{task}\n\n"
    "Use only what the record shows. Do not defend the answer, and do not give reasons that are "
    "not in the record: where the record does not explain something, say that it does not. "
    "Refer to steps by their numbers.\n\n{record}\n"
)


def _cut(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half].rstrip() + f"\n[... {len(text) - 2 * half} characters left out ...]\n" + text[-half:].lstrip()


def last_request(history: list, query: Optional[str]) -> List[dict]:
    """The entries of the last request: from the user's message to the end.

    The agent adds user messages of its own while it works (a nudge, a step-limit note), so
    the start is the last user message that holds what the user typed, when that is known.
    """
    entries = [m for m in history or [] if isinstance(m, dict)]
    users = [i for i, m in enumerate(entries) if m.get("role") == "user"]
    if not users:
        return []
    start = users[-1]
    q = (query or "").strip()
    if q:
        for i in reversed(users):
            if q in str(entries[i].get("content") or ""):
                start = i
                break
    return entries[start:]


def record_text(entries: List[dict]) -> Tuple[str, int, int]:
    """The record as text, with how many steps reasoned and how many tools were called."""
    if not entries:
        return "", 0, 0
    lines = ["REQUEST:\n" + _cut(str(entries[0].get("content") or ""), RESULT_CHARS * 2)]
    step = reasoned = called = 0
    answer = ""
    for m in entries[1:]:
        role = m.get("role")
        content = m.get("content")
        content = content.strip() if isinstance(content, str) else ""
        if role == "assistant":
            step += 1
            answer = content
            part = [f"\nSTEP {step}"]
            thinking = m.get("thinking")
            if isinstance(thinking, str) and thinking.strip():
                reasoned += 1
                part.append("Reasoning:\n" + _cut(thinking, REASONING_CHARS))
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if not isinstance(fn, dict):
                    continue
                called += 1
                args = fn.get("arguments")
                shown = json.dumps(args, ensure_ascii=False, default=str) if not isinstance(args, str) else args
                part.append(f"Called {fn.get('name')}: {_cut(shown, ARG_CHARS)}")
            if content:
                part.append("Said:\n" + _cut(content, RESULT_CHARS * 2))
            lines.append("\n".join(part))
        elif role == "tool":
            name = str(m.get("tool_name") or m.get("name") or "tool")
            lines.append(f"Result of {name}:\n" + _cut(content, RESULT_CHARS))
        elif role == "user" and content:
            lines.append("\nNote given to the assistant while it worked:\n" + _cut(content, RESULT_CHARS))
    if answer:
        lines.append("\nANSWER GIVEN:\n" + _cut(answer, RESULT_CHARS * 4))
    return "\n".join(lines), reasoned, called


def _ask(session, prompt: str) -> str:
    """One request to the session's model, outside the conversation: its reply as text."""
    msgs = [
        {"role": "system", "content": "You report on the record of an earlier run of an AI assistant. Output plain text only."},
        {"role": "user", "content": prompt},
    ]
    deps = session._conversation_turn_deps
    prof = session.primary_profile
    if prof is not None and getattr(prof, "backend", "") == "hosted":
        return str(deps.call_hosted_chat_plain(msgs, prof) or "")
    model = effective_ollama_model_from_profile(prof, session.settings.get_str(("ollama", "model"), "qwen3.6:latest"))
    return str(deps.call_ollama_plaintext(msgs, model) or "")


def _fold(session) -> str:
    last = getattr(session, _LAST, None)
    if not last:
        return "/explain fold: there is no explanation to add (run /explain first)."
    asked = last["question"] or "Explain how you reached your last answer."
    session.messages.append({"role": "user", "content": f"[/explain] {asked}"})
    session.messages.append({"role": "assistant", "content": last["text"]})
    setattr(session, _LAST, None)
    return "The explanation is now part of the conversation."


def _cmd_explain(session, rest: str) -> SessionLineResult:
    question = (rest or "").strip()
    if question.lower() == "fold":
        return SessionLineResult(output=_fold(session))
    if question.lower() in ("help", "-h", "--help"):
        return SessionLineResult(output=USAGE)
    session.history_sync()
    entries = [
        m
        for m in last_request(getattr(session, "history", None) or [], getattr(session, "repl_last_user_query", None))
        if m.get("role") in ("user", "assistant", "tool") and not str(m.get("content") or "").startswith("[/explain] ")
    ]
    record, reasoned, called = record_text(entries)
    if len(entries) < 2:
        return SessionLineResult(output="/explain: there is no request in this conversation to explain.")
    if not reasoned and not called:
        return SessionLineResult(
            output="/explain: the last request used no tools and came with no reasoning, so the answer is all the record holds. "
            "(Reasoning is kept when thinking is on: /set thinking on.)"
        )
    limit = context_limit_tokens(session.primary_profile, settings_get_int=session.settings.get_int)
    room = min(_MAX_RECORD_CHARS, int(max(2000, limit) * 3.2 * 0.4))
    if len(record) > room:
        record = record[: room // 3] + "\n[... the middle of the record is left out ...]\n" + record[-(2 * room) // 3 :]
    task = f"Answer this question about the run: {question}" if question else GENERAL
    what = f"{called} tool call{'' if called == 1 else 's'}, reasoning on {reasoned} step{'' if reasoned == 1 else 's'}"
    sink_print_compat(f"Explaining the last request from its record ({what})…")
    try:
        text = _ask(session, PROMPT.format(task=task, record=record)).strip()
    except Exception as e:  # noqa: BLE001
        return SessionLineResult(output=f"/explain: could not ask the model ({type(e).__name__}: {e}).")
    if not text:
        return SessionLineResult(output="/explain: the model returned nothing.")
    setattr(session, _LAST, {"question": question, "text": text})
    return SessionLineResult(output=text + "\n\n(Not added to the conversation. /explain fold adds it.)")


def describe_repl_load_options() -> str:
    return "extensions/explain.py takes no load options."


def register_repl(_session, registry: ReplExtensionRegistry):
    registry.register_help(
        "/explain [QUESTION] — how the last answer was reached, from its reasoning and tool calls; "
        "shown only. /explain fold adds the last explanation to the conversation."
    )
    registry.register_command("explain", _cmd_explain)
    return None
