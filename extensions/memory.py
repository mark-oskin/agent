"""
``/memory``: keep facts from one conversation to the next in a Markdown file.

Load with ``/load extensions/memory.py`` (from the repo root) or an absolute path.

    /memory load FILE            put FILE into the conversation (read only)
    /memory start FILE           the same, and save new facts to FILE from now on
    /memory stop                 save what is left, then stop saving
    /memory save                 look for facts to save now
    /memory cleanup FILE [OUT]   have the model tidy FILE, into OUT or in place
    /memory                      what is loaded and where facts are being saved

Reading asks nothing of the model: the file's text is put into the conversation, and put
back after the context is summarised. ``/clear`` ends all of it, as if the agent had just
been started: what is left is saved, and then no file is loaded or started. Saving is not left to the model either.
While a file is started, the extension asks the model, in a call outside the conversation,
which facts from the recent exchange are worth keeping, and appends them itself. It asks
at these points and not on every turn:

- when the context is about to lose messages (it was summarised, or ``/clear``);
- at ``/memory stop`` and ``/quit``;
- after enough tool calls have gone by (``memory.after_tool_calls``);
- when the user's message reads like something to remember ("from now on", "remember").

The model can also save a fact itself with the ``memory_write`` tool, which exists only
while a file is started.

Settings: ``/set memory.<key> <value>`` (then ``/save``); ``/show memory`` lists them.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import List, Optional

from agentlib import memory as M
from agentlib.context.compaction import context_limit_tokens, format_messages_for_summary
from agentlib.llm.profile import effective_ollama_model_from_profile
from agentlib.repl_extensions import ReplExtensionRegistry
from agentlib.session import SessionLineResult
from agentlib.sink import sink_print_compat

EXTENSION_SETTINGS_ID = "memory"
TOOLSET = "memory"
_DEFAULTS = {"after_tool_calls": 8, "load_chars": 12000}
_SETTINGS_HELP = {
    "after_tool_calls": "Look for facts to save once this many tool calls have gone by since the last look (0: never for that reason).",
    "load_chars": "How much of a memory file is put into the conversation; a longer file is cut there with a note saying where the rest is (0: all of it).",
}
USAGE = "Usage: /memory [load FILE | start FILE | stop | save | cleanup FILE [OUT]]"

# What a user writes when they are telling the assistant something to keep.
_REMEMBER = re.compile(
    r"(?i)\b(remember|from now on|going forward|in future|for next time|next time|keep in mind|"
    r"note that|always|never|i prefer|i'd prefer|i would prefer|don't ever|do not ever)\b"
)
_ENDS_CONTEXT = ("/clear", "/quit", "/exit", "/q")
_MAX_EXCHANGE_CHARS = 60000

EXTRACT = (
    "Below is the memory file an assistant keeps about a user and their work, and then part of a "
    "conversation between the two. List what should be added to the memory file: facts that will "
    "still be useful in a later conversation, when none of this one can be seen.\n\n"
    "Keep: what the user said about themselves, what they prefer and how they want work done; "
    "corrections the user made; decisions and the reason for them; things found out the hard way "
    "that would save time next time (a command that works, where something lives, a way round a "
    "problem).\n"
    "Leave out: what the conversation did step by step, anything the memory file already says, "
    "anything true only for this one task, and anything you are not sure of.\n\n"
    "Write one fact per line, each starting with \"- \" and complete on its own, with exact names, "
    "paths and commands (\"- Tests are run with `uv run pytest`.\", not \"- The test command was "
    "found.\"). Call the user \"the user\". At most {limit} lines. If there is nothing to add, reply "
    "with the single word NONE.\n\n"
    "Memory file now:\n{memory}\n\nConversation:\n{exchange}\n"
)

CLEANUP = (
    "Below is a memory file: notes an assistant keeps about a user and their work, one fact to a "
    "line, each with the date it was written. Rewrite it so that it is clean.\n"
    "- Merge lines that say the same thing into one.\n"
    "- Where two lines disagree, keep the one with the later date and drop the other.\n"
    "- Drop lines that say nothing lasting, such as what a past conversation was doing.\n"
    "- Add nothing that is not in the file. Do not reword a fact more than merging needs: keep "
    "exact names, paths, commands and numbers.\n"
    "- Keep each line's date; a merged line takes the latest of its dates.\n"
    "- Keep the file's headings and any lines that are not facts as they are.\n"
    "Write each fact as \"- YYYY-MM-DD: the fact\". Output the file and nothing else.\n\n"
    "The file:\n{text}\n"
)


def _config(session) -> dict:
    vals = dict(_DEFAULTS)
    st = getattr(session, "settings", None)
    raw = st.get(("extensions", EXTENSION_SETTINGS_ID)) if st is not None else None
    if isinstance(raw, dict):
        for k, default in _DEFAULTS.items():
            try:
                vals[k] = type(default)(raw[k]) if k in raw else default
            except (TypeError, ValueError):
                vals[k] = default
    return vals


def _ask(session, prompt: str) -> str:
    """One request to the session's model, outside the conversation: its reply as text."""
    msgs = [
        {"role": "system", "content": "You keep a memory file for an assistant. Output plain text only."},
        {"role": "user", "content": prompt},
    ]
    deps = session._conversation_turn_deps
    prof = session.primary_profile
    if prof is not None and getattr(prof, "backend", "") == "hosted":
        return str(deps.call_hosted_chat_plain(msgs, prof) or "")
    model = effective_ollama_model_from_profile(prof, session.settings.get_str(("ollama", "model"), "qwen3.6:latest"))
    return str(deps.call_ollama_plaintext(msgs, model) or "")


def _exchange_text(session, entries: list) -> str:
    text = format_messages_for_summary(entries)
    limit = context_limit_tokens(session.primary_profile, settings_get_int=session.settings.get_int)
    room = min(_MAX_EXCHANGE_CHARS, int(max(2000, limit) * 3.2 * 0.4))
    if len(text) > room:
        text = text[: room // 3] + "\n[... the middle is left out ...]\n" + text[-(2 * room) // 3 :]
    return text


def save_new_facts(session, st: M.MemoryState) -> List[str]:
    """Ask the model what the history since the last look holds worth keeping, and append it
    to the started file. Returns the facts added. The look is not repeated: a failed request
    is the exception, and leaves the same stretch to be looked at next time."""
    hist = list(getattr(session, "history", None) or [])
    if st.mark > len(hist):  # the history was replaced or cleared
        st.mark = st.checked = len(hist)
        return []
    new = [m for m in hist[st.mark :] if isinstance(m, dict) and m.get("role") != "note" and not M.is_context_message(m)]
    if st.file is None or not any(m.get("role") == "user" for m in new):
        st.mark = st.checked = len(hist)
        return []
    sink_print_compat("Memory: looking for facts to keep…")
    memory = M.read_text(st.file).strip() or "(empty)"
    try:
        reply = _ask(session, EXTRACT.format(limit=8, memory=memory, exchange=_exchange_text(session, new)))
    except Exception as e:  # noqa: BLE001 - saving is a courtesy; the conversation goes on
        sink_print_compat(f"Memory: could not ask the model ({type(e).__name__}: {e}); nothing was saved.")
        return []
    st.mark = st.checked = len(hist)
    try:
        added = M.append_facts(st.file, M.parse_facts(reply))
    except OSError as e:
        sink_print_compat(f"Memory: could not write {st.file}: {e}")
        return []
    st.saved += len(added)
    for fact in added:
        sink_print_compat(f"Memory: saved '{fact}'")
    if not added:
        sink_print_compat("Memory: nothing new to keep.")
    return added


def put_in_context(session, st: M.MemoryState) -> None:
    """Put every loaded file at the front of the conversation, after the messages that lead
    it (a summary), in place of any copy further down. For a context that was just summarised."""
    msgs = session.messages
    msgs[:] = [m for m in msgs if not M.is_context_message(m)]
    if not st.loaded:
        return
    cap = _config(session)["load_chars"]
    i = 0
    while i < len(msgs) and isinstance(msgs[i], dict) and msgs[i].get("role") == "system":
        i += 1
    msgs[i:i] = [M.context_message(p, M.read_text(p), cap) for p in st.loaded]


# --- what the session tells the extension -----------------------------------------------------


def _first_word(line: str) -> str:
    return ((line or "").strip().split() or [""])[0].lower()


def _on_line_start(session, line: str = "", **_) -> None:
    st = M.state_of(session)
    if st is not None and st.file is not None and _first_word(line) in _ENDS_CONTEXT:
        save_new_facts(session, st)


def _on_compacted(session, **_) -> None:
    st = M.state_of(session)
    if st is None:
        return
    if st.file is not None:
        save_new_facts(session, st)
    put_in_context(session, st)


def _on_line_done(session, line: str = "", result=None, **_) -> None:
    st = M.state_of(session)
    if st is None:
        return
    word = _first_word(line)
    if word == "/clear":
        # A cleared session is a new one: no file loaded, none started, no memory_write.
        if st.file is not None or st.loaded:
            sink_print_compat("Memory: no file is in use any more (/memory start FILE or /memory load FILE to use one).")
        session.enabled_toolsets.discard(TOOLSET)
        setattr(session, M.STATE_ATTR, None)
        return
    if st.file is None or word == "/memory":
        return
    hist = getattr(session, "history", None) or []
    if st.mark > len(hist) or st.checked > len(hist):
        st.mark = st.checked = len(hist)
        return
    unseen = [m for m in hist[st.checked :] if isinstance(m, dict) and not M.is_context_message(m)]
    st.checked = len(hist)
    said = any(m.get("role") == "user" and _REMEMBER.search(str(m.get("content") or "")) for m in unseen)
    wrote = any(
        ((tc.get("function") or {}).get("name") == "memory_write")
        for m in unseen
        for tc in (m.get("tool_calls") or [])
        if isinstance(tc, dict)
    )
    limit = _config(session)["after_tool_calls"]
    tools = sum(1 for m in hist[st.mark :] if isinstance(m, dict) and m.get("role") == "tool")
    if (said and not wrote) or (limit > 0 and tools >= limit):
        save_new_facts(session, st)


# --- the command ------------------------------------------------------------------------------


def _path(session, raw: str) -> Path:
    return Path(session._resolve_session_path(raw)).resolve()


def _load(session, st: M.MemoryState, path: Path) -> str:
    text = M.read_text(path)
    again = path in st.loaded
    if not again:
        st.loaded.append(path)
    session.messages.append(M.context_message(path, text, _config(session)["load_chars"]))
    n = len(M.facts_in(text))
    what = f"{n} fact{'' if n == 1 else 's'}" if text.strip() else "empty so far"
    return f"{path} ({what}) is in the conversation{' again' if again else ''}."


def _stop(session, st: M.MemoryState) -> str:
    if st.file is None:
        return "/memory stop: no file is started."
    save_new_facts(session, st)
    was, st.file = st.file, None
    session.enabled_toolsets.discard(TOOLSET)
    return f"Memory: no longer saving to {was} ({st.saved} fact{'' if st.saved == 1 else 's'} saved in this session)."


def _start(session, st: M.MemoryState, path: Path) -> str:
    out = []
    if st.file is not None and st.file != path:
        out.append(_stop(session, st))
    out.append(_load(session, st, path))
    st.file = path
    # Only what is said from here on is looked through.
    session.history_sync()
    st.mark = st.checked = len(session.history)
    from agentlib.tools.plugins import PLUGIN_TOOLSETS

    if TOOLSET in PLUGIN_TOOLSETS:
        session.enabled_toolsets.add(TOOLSET)
        out.append("New facts will be saved to it; the model can also save one with memory_write.")
    else:
        out.append("New facts will be saved to it. (The memory toolset was not found, so the model has no memory_write tool.)")
    return "\n".join(out)


def _cleanup(session, path: Path, out: Optional[Path]) -> str:
    text = M.read_text(path)
    before = len(M.facts_in(text))
    if not before:
        return f"/memory cleanup: {path} holds no facts."
    sink_print_compat(f"Memory: tidying {path}…")
    try:
        reply = _ask(session, CLEANUP.format(text=text.strip()))
    except Exception as e:  # noqa: BLE001
        return f"/memory cleanup: could not ask the model ({type(e).__name__}: {e}); nothing was changed."
    new = re.sub(r"(?s)^\s*```[a-z]*\n(.*?)\n```\s*$", r"\1", reply.strip()).strip()
    after = len(M.facts_in(new))
    if not after:
        return "/memory cleanup: the model returned no facts; nothing was changed."
    if after > before:
        return f"/memory cleanup: the model returned more facts ({after}) than the file has ({before}); nothing was changed."
    target = out or path
    kept = ""
    try:
        if out is None:
            backup = path.with_name(path.name + ".bak")
            backup.write_text(text, encoding="utf-8")
            kept = f" The earlier version is kept as {backup}."
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(new + "\n", encoding="utf-8")
    except OSError as e:
        return f"/memory cleanup: could not write: {e}"
    st = M.state_of(session)
    stale = " The conversation still holds the earlier text; /memory load it to refresh." if st and target in st.loaded else ""
    return f"Memory: {before} facts tidied into {after}, written to {target}.{kept}{stale}"


def _status(st: Optional[M.MemoryState]) -> str:
    if st is None or (st.file is None and not st.loaded):
        return "No memory file is in use.\n" + USAGE
    lines = [f"Saving new facts to {st.file} ({st.saved} saved in this session)." if st.file else "Not saving new facts."]
    lines += [f"In the conversation: {p}" for p in st.loaded]
    return "\n".join(lines)


def _cmd_memory(session, rest: str) -> SessionLineResult:
    try:
        args = shlex.split(rest or "")
    except ValueError as e:
        return SessionLineResult(output=f"/memory: {e}")
    verb = args[0].lower() if args else ""
    if not verb:
        return SessionLineResult(output=_status(M.state_of(session)))
    st = M.state_of(session, create=True)
    if verb in ("load", "start") and len(args) == 2:
        path = _path(session, args[1])
        if path.is_dir():
            return SessionLineResult(output=f"/memory {verb}: {path} is a directory.")
        if verb == "load" and not path.is_file():
            return SessionLineResult(output=f"/memory load: no such file: {path}")
        return SessionLineResult(output=(_load if verb == "load" else _start)(session, st, path))
    if verb == "stop" and len(args) == 1:
        return SessionLineResult(output=_stop(session, st))
    if verb == "save" and len(args) == 1:
        if st.file is None:
            return SessionLineResult(output="/memory save: no file is started (/memory start FILE).")
        session.history_sync()
        save_new_facts(session, st)
        return SessionLineResult(output="")
    if verb == "cleanup" and len(args) in (2, 3):
        path = _path(session, args[1])
        if not path.is_file():
            return SessionLineResult(output=f"/memory cleanup: no such file: {path}")
        return SessionLineResult(output=_cleanup(session, path, _path(session, args[2]) if len(args) == 3 else None))
    return SessionLineResult(output=USAGE)


def describe_repl_load_options() -> str:
    return "extensions/memory.py takes no load options. Settings: /show memory."


def register_repl(_session, registry: ReplExtensionRegistry):
    registry.register_help(
        "/memory load FILE · start FILE · stop · save · cleanup FILE [OUT] — keep facts between "
        "conversations in a Markdown file: load reads it in, start also saves new facts to it."
    )
    registry.register_command("memory", _cmd_memory)
    registry.register_settings(EXTENSION_SETTINGS_ID, _DEFAULTS, help=_SETTINGS_HELP)
    registry.register_listener("line_start", _on_line_start)
    registry.register_listener("line_done", _on_line_done)
    registry.register_listener("compacted", _on_compacted)
    return None
