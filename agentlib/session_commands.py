"""The ``/session`` command: save and load a whole working session (see ``agentlib/session_file.py``)."""

from __future__ import annotations

import os
import shlex
from typing import Any, List

from agentlib import session_file as SF

SESSION_USAGE = (
    "/session — save and restore everything that is open\n\n"
    "  /session save [NAME]    Save the settings and every open agent: conversation, model, tools,\n"
    "                          skill, directory, shells and schedule\n"
    "  /session load [NAME]    Replace what is open with a saved session\n"
    "  /session list           The saved sessions\n\n"
    f"NAME defaults to the last one used, then '{SF.DEFAULT_NAME}'. Files are kept in {SF.SESSIONS_DIR};\n"
    "a NAME with a slash or ending in .json is used as a path.\n\n"
    "Not saved: API keys and MCP server definitions (the ones in effect are kept), variables set\n"
    "in a shell, the browser's page, and replies that were still being written.\n"
    "Shells opened with /shell are reopened, remote ones reconnected. A connection made by running\n"
    "ssh in the shell is not reopened."
)


def _path(session: Any, args: List[str]) -> str:
    name = args[0] if args else (getattr(session, "_session_file_name", "") or SF.DEFAULT_NAME)
    session._session_file_name = name
    return SF.resolve_path(name, session.session_cwd)


def cmd_session(session: Any, line: str) -> str:
    """Run one ``/session`` line and return the text to show."""
    try:
        toks = shlex.split(line)
    except ValueError as e:
        return f"/session: {e}"
    args = toks[1:]
    verb = args[0].lower() if args else "help"
    rest = args[1:]
    if verb in ("help", "-h", "--help"):
        return SESSION_USAGE
    if verb in ("list", "ls"):
        rows = SF.list_saved()
        if not rows:
            return f"No saved sessions in {SF.SESSIONS_DIR}. /session save NAME makes one."
        return "\n".join(f"{name:<20} {when}  {n} agent{'' if n == 1 else 's'}" for name, when, n in rows)
    if verb not in ("save", "load"):
        return f"/session: unknown subcommand {verb!r}.\n\n{SESSION_USAGE}"
    if len(rest) > 1:
        return f"Usage: /session {verb} [NAME]"
    path = _path(session, rest)
    host = getattr(session, "python_host_command", None)

    if verb == "save":
        if callable(host):
            res = session.host_ctl("session_save", path)
            return str(res.get("text") or res.get("error") or "/session save: no answer from the host")
        data = SF.new_file("repl", SF.snapshot_settings(session._host_app.settings), [SF.snapshot_agent(session, "main")])
        try:
            SF.write_file(path, data)
        except OSError as e:
            return f"/session save: {e}"
        n = len(session.messages)
        return f"Saved this session to {path} ({n} message{'' if n == 1 else 's'})."

    # load
    if getattr(session, "settings_locked", False):
        return "/session load: settings are locked (/lock off first)."
    data, err = SF.read_file(path)
    if data is None:
        return f"/session load: {err}."
    if callable(host):
        res = session.host_ctl("session_load", path)
        if not res.get("ok"):
            return f"/session load: {res.get('error') or 'failed'}."
        lines = [str(res.get("text") or "")]
        # Shells are reopened here, off the UI thread: an ssh connection can take a while.
        for sess, agent, name in res.get("shells") or []:
            for note in SF.restore_extensions(sess, agent) + SF.restore_shells(sess, agent):
                lines.append(f"    {name}: {note}")
        return "\n".join(x for x in lines if x)

    agents = data["agents"]
    first = agents[0]
    unknown = SF.restore_settings(session._host_app.settings, data.get("settings"))
    notes = SF.restore_agent(session, first)
    notes += SF.restore_extensions(session, first)
    notes += SF.restore_shells(session, first)
    lines = [f"Loaded {os.path.basename(path)} (saved {data.get('saved_at') or '?'}).", SF.summary_line(str(first.get("name") or "main"), first, notes)]
    if len(agents) > 1:
        others = ", ".join(str(a.get("name")) for a in agents[1:])
        lines.append(
            f"This file holds {len(agents)} agents. The plain REPL has one, so only the first was loaded "
            f"(not loaded: {others}). Open the file in agent_tui for all of them."
        )
    if unknown:
        lines.append("Settings this version does not have were skipped: " + ", ".join(unknown))
    return "\n".join(lines)
