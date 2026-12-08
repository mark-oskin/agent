"""Run the whole agent inside a macOS sandbox, so a mistake cannot reach beyond the project.

With ``--sandbox`` (or the ``sandbox`` setting) the program starts itself again under
``sandbox-exec`` with rules the kernel enforces on it and on everything it starts: the shell,
``python -c``, scripts, the browser. Files can be changed only in the directory it was started
in, in temporary directories, and in the few places the agent keeps its own state. Reading and
the network are left open (ssh, curl and web search work).

What this is for: ``rm -rf *`` in the wrong place, a stray ``>`` over a dotfile, a script that
"cleans up" the home directory. What it is not: a wall against a determined attacker. A
program started through the system (``open``) runs outside it, and so does anything done on
another computer over ssh.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from typing import List, Optional, Tuple

ENV_ACTIVE = "AGENT_SANDBOX"
ENV_ROOT = "AGENT_SANDBOX_ROOT"
SANDBOX_EXEC = "/usr/bin/sandbox-exec"

NOT_PERMITTED_NOTE = (
    "(This program runs in a sandbox: files can be changed only inside {root} and in temporary "
    "directories. Work there, or tell the user what needs changing elsewhere.)"
)


def active() -> bool:
    return os.environ.get(ENV_ACTIVE) == "1"


def root() -> str:
    return os.environ.get(ENV_ROOT, "")


def supported() -> bool:
    return sys.platform == "darwin" and os.access(SANDBOX_EXEC, os.X_OK)


def pop_flags(argv: List[str]) -> Tuple[List[str], Optional[bool], List[str]]:
    """Take ``--sandbox``, ``--no-sandbox`` and ``--sandbox-allow PATH`` out of ``argv``.

    Returns ``(remaining, choice, extra_paths)``; ``choice`` is None when neither flag is given.
    """
    rest: List[str] = []
    choice: Optional[bool] = None
    extra: List[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--sandbox":
            choice = True
        elif a in ("--no-sandbox", "--no_sandbox"):
            choice = False
        elif a in ("--sandbox-allow", "--sandbox_allow") and i + 1 < len(argv):
            extra.append(argv[i + 1])
            i += 1
        elif isinstance(a, str) and a.startswith("--sandbox-allow="):
            extra.append(a.split("=", 1)[1])
        else:
            rest.append(a)
        i += 1
    return rest, choice, extra


def _q(path: str) -> str:
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _rx(text: str) -> str:
    return re.escape(text).replace('"', '\\"')


def _real(path: str) -> str:
    return os.path.realpath(os.path.expanduser(path))


def writable_paths(cwd: str, extra: Optional[List[str]] = None) -> List[str]:
    """Directories the sandboxed program may change."""
    home = os.path.expanduser("~")
    paths = [
        cwd,
        "/private/tmp",
        "/private/var/folders",
        "/private/var/tmp",
        "/dev",  # the terminal, /dev/null, pseudo-terminals for shells
        os.path.join(home, ".agent_sessions"),
        # Caches that tools run by the agent write to; nothing in them is the user's work.
        os.path.join(home, "Library", "Caches"),
        os.path.join(home, ".cache"),
        os.path.join(home, ".npm"),
    ]
    tmp = os.environ.get("TMPDIR")
    if tmp:
        paths.append(tmp)
    paths += [p for p in (extra or []) if str(p).strip()]
    out: List[str] = []
    for p in paths:
        r = _real(p)
        if r not in out:
            out.append(r)
    return out


def profile_text(cwd: str, *, prefs_path: str, extra: Optional[List[str]] = None, history_path: str = "") -> str:
    home = _real("~")
    subpaths = " ".join(f"(subpath {_q(p)})" for p in writable_paths(cwd, extra))
    prefs = _real(prefs_path)
    prefs_dir = os.path.dirname(prefs)
    files = [prefs]
    if history_path:
        files.append(_real(history_path))
    literals = " ".join(f"(literal {_q(p)})" for p in files)
    regexes = " ".join(
        f'(regex #"{r}")'
        for r in (
            # The settings file is replaced through a temporary file beside it.
            "^" + _rx(prefs_dir) + r"/\.agent\.[^/]*\.json$",
            # The command history, and readline's temporary copy of it.
            "^" + _rx(home) + r"/\.agent_repl_history[^/]*$",
            # ssh records the hosts it has connected to.
            "^" + _rx(home) + r"/\.ssh/known_hosts[^/]*$",
        )
    )
    return (
        "(version 1)\n"
        "(allow default)\n"
        ";; Files may be changed only where listed below. Reading and the network stay open.\n"
        "(deny file-write*)\n"
        f"(allow file-write* {subpaths})\n"
        f"(allow file-write* {literals})\n"
        f"(allow file-write* {regexes})\n"
        ";; Asking another application to act (AppleScript) would happen outside these rules.\n"
        "(deny appleevent-send)\n"
    )


def refusal(cwd: str) -> str:
    """Why a sandbox rooted at ``cwd`` would protect nothing ("" when it is fine)."""
    real = _real(cwd)
    home = _real("~")
    if real == "/" or real == home or home.startswith(real.rstrip("/") + "/"):
        return (
            f"--sandbox: {real} is your home directory or above it, so everything in it would "
            "stay changeable. Start the agent in a project directory."
        )
    return ""


def command(cwd: str, argv: List[str], *, prefs_path: str, extra: Optional[List[str]] = None, history_path: str = "") -> List[str]:
    """The ``sandbox-exec`` command line that runs ``argv`` under a profile for ``cwd``."""
    fd, profile = tempfile.mkstemp(prefix="agent-sandbox-", suffix=".sb")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(profile_text(cwd, prefs_path=prefs_path, extra=extra, history_path=history_path))
    return [SANDBOX_EXEC, "-f", profile, *argv]


def enter_if_wanted(
    choice: Optional[bool],
    *,
    setting_on: bool,
    program_argv: List[str],
    prefs_path: str,
    extra: Optional[List[str]] = None,
    history_path: str = "",
    may_exec: bool = True,
) -> str:
    """Start this program again inside the sandbox when asked to. Does not return in that case.

    Otherwise returns "" or a message to show (not supported here, or refused).
    """
    if active():
        return ""
    wanted = setting_on if choice is None else choice
    if not wanted:
        return ""
    if not supported():
        return "--sandbox: only available on macOS (sandbox-exec was not found). Running without it."
    cwd = os.getcwd()
    no = refusal(cwd)
    if no:
        raise SystemExit(no)
    if not may_exec:
        return ""
    env = dict(os.environ)
    env[ENV_ACTIVE] = "1"
    env[ENV_ROOT] = _real(cwd)
    cmd = command(cwd, program_argv, prefs_path=prefs_path, extra=extra, history_path=history_path)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(cmd[0], cmd, env)
    return ""  # not reached


def note_for(result: object) -> str:
    """``result`` with a line explaining the sandbox when it shows a write that was refused."""
    if not active() or not isinstance(result, str):
        return result  # type: ignore[return-value]
    if "Operation not permitted" not in result and "[Errno 1]" not in result:
        return result
    note = NOT_PERMITTED_NOTE.format(root=root() or "the directory the agent was started in")
    return result if note in result else f"{result}\n{note}"


def status_line() -> str:
    if not active():
        return "Sandbox: off. (--sandbox, or /set sandbox on, limits file changes to the project directory.)"
    return f"Sandbox: on. Files can be changed only inside {root()} and in temporary directories."
