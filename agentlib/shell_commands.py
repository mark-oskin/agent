"""The ``/shell`` command: the shells a session keeps open (see ``agentlib/shells.py``)."""

from __future__ import annotations

import shlex
from typing import Any

from agentlib import shells as shells_mod

SHELL_USAGE = (
    "/shell — the shells this session keeps open\n\n"
    "Commands run by you (! COMMAND) and by the model (run_command) go to the current shell and\n"
    "it stays open, so cd, export and an activated virtualenv last between commands.\n\n"
    "  /shell                    List the open shells; * marks the current one\n"
    "  /shell ssh [NAME=]HOST    Open a shell on another computer and make it current\n"
    "                            (any ssh options first, e.g. /shell ssh -p 2222 me@host;\n"
    "                            for a password login: /shell ssh --password PW me@host)\n"
    "  /shell new NAME           Open another shell on this computer and make it current\n"
    "  /shell use NAME           Make an open shell the current one (local: this computer)\n"
    "  /shell close [NAME]       Close a shell (default: the current one)\n"
    "  /shell restart            Close the current shell and start it clean\n\n"
    "Remote shells need a key-based login to a host that is already known. File tools\n"
    "(read_file, edit_file, ...) always work on this computer."
)


def cmd_shell(session: Any, line: str) -> str:
    """Run one ``/shell`` line and return the text to show."""
    try:
        toks = shlex.split(line)
    except ValueError as e:
        return f"/shell: {e}"
    args = toks[1:]
    verb = args[0].lower() if args else "list"
    rest = args[1:]
    shells = session.shells

    if verb in ("help", "-h", "--help"):
        return SHELL_USAGE
    if not session._shells_in_use():
        return "/shell: shells that stay open are turned off (/set shell_persistent on)."

    if verb in ("list", "ls", "status"):
        rows = shells.describe()
        if not rows:
            return (
                f"* {shells_mod.MAIN:<14} this computer  {session.session_cwd}  (starts with the first command)\n"
                "No other shells are open. /shell help lists what you can do."
            )
        if shells_mod.MAIN not in shells.shells:
            rows.insert(0, f"  {shells_mod.MAIN:<14} this computer  {session.session_cwd}  (not running)")
        return "\n".join(rows)

    if verb == "ssh":
        password = ""
        if "--password" in rest[:-1]:
            at = rest.index("--password")
            password = rest[at + 1]
            rest = rest[:at] + rest[at + 2 :]
        if not rest:
            return "Usage: /shell ssh [--password PW] [NAME=]HOST   (ssh options may come first)"
        name = ""
        if "=" in rest[-1] and not rest[-1].startswith("-"):
            name, _, host = rest[-1].partition("=")
            rest = [*rest[:-1], host]
        login = shells_mod.parse_ssh_login(shlex.join(["ssh", *rest]))
        if login is None:
            return "/shell ssh: give a host and nothing to run there, e.g. /shell ssh me@host"
        out = session._connect_shell(login, name, managed=True, password=password)
        if not password and "This login needs a password" in out:
            out = out.split("\nThis login needs a password")[0] + (
                "\nThis login needs a password: /shell ssh --password PASSWORD " + shlex.join(rest)
            )
        return out.replace("Command error: ", "/shell ssh: ")

    if verb == "new":
        name = shells_mod.clean_name(rest[0]) if rest else ""
        if not name:
            return "Usage: /shell new NAME"
        err = shells.open_local(name)
        return f"/shell new: {err}" if err else f"Shell {name!r} is open in {session.session_cwd} and is now current."

    if verb == "use":
        if not rest:
            return "Usage: /shell use NAME"
        err = shells.use(rest[0])
        if err:
            return f"/shell use: {err}"
        sh = shells.current_shell()
        return f"Commands now run in {rest[0]!r} ({sh.where() if sh else 'this computer'})."

    if verb == "close":
        name = rest[0] if rest else shells.current
        err = shells.close(name)
        if err:
            return f"/shell close: {err}"
        return f"Closed {name!r}. Commands now run in {shells.current!r}."

    if verb == "restart":
        name = shells.current
        sh = shells.current_shell()
        if sh is None:
            return "Nothing to restart: the shell starts with the first command."
        if sh.remote:
            ssh_args = list(sh.ssh_args or [])
            shells.close(name)
            return session._connect_shell(ssh_args, name, managed=sh.managed, password=sh.password).replace("Command error: ", "/shell restart: ")
        shells.close(name)
        if name != shells_mod.MAIN:
            err = shells.open_local(name)
            if err:
                return f"/shell restart: {err}"
        return f"Shell {name!r} will start clean with the next command."

    return f"/shell: unknown subcommand {verb!r}.\n\n{SHELL_USAGE}"
