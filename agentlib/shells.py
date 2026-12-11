"""Shells that stay open between commands.

A session keeps a set of named shells (:class:`ShellSet`) and runs each ``run_command`` in the
current one, so ``cd``, ``export`` and an activated virtualenv last from one command to the
next. A shell is a ``bash`` process driven over pipes: on this computer, or on another one
through ``ssh``. Each command is sent as one ``eval`` followed by a marker line that carries
the exit code and the directory the shell is in; output is read up to the marker.

Nothing here is a terminal. A program that needs one (an editor, a password prompt) gets no
input and fails at once instead of hanging. The one exception is the password for an ssh
login, which ssh is given through its ``SSH_ASKPASS`` hook when the caller supplies one.
"""

from __future__ import annotations

import atexit
import os
import queue
import re
import shlex
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
import uuid
import weakref
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

DEFAULT_TIMEOUT_S = 60
MAX_TIMEOUT_S = 600
CONNECT_TIMEOUT_S = 20
INTERRUPT_GRACE_S = 3.0
MAX_CAPTURE_CHARS = 2_000_000
MAX_SHELLS = 8
MAIN = "local"

# Names a model gives when it means "the shell", not a second one.
_NOT_A_NAME = frozenset({"", "default", "current", "shell", "bash", "sh", "zsh", "terminal", "none", "null"})
_NAME_RE = re.compile(r"[^A-Za-z0-9_.@-]+")

# ssh options that take a value (from ssh(1)); the rest stand alone.
_SSH_VALUE_FLAGS = frozenset("BbcDEeFIiJLlmOopQRSWw")
# Options that only make sense with a terminal or without a shell; dropped when we connect.
_SSH_DROP_FLAGS = frozenset("tTNfnGgMsVv")
_LOGIN_SHELLS = frozenset({"bash", "sh", "zsh", "ksh", "dash", "fish", "tcsh", "csh"})
_SHELL_META_RE = re.compile(r"[|;&<>`$()\n]")

# Remote side: a login bash where there is one, so PATH is what the user has there. The
# account's own shell runs this line and may be tcsh or fish, so all it is asked to do is
# start sh; the rest is read by sh.
_REMOTE_SHELL = "exec sh -c 'command -v bash >/dev/null 2>&1 && exec bash -l; exec sh -l'"


@dataclass
class ShellResult:
    stdout: str = ""
    stderr: str = ""
    exit_code: Optional[int] = None  # None: the command did not finish
    cwd: str = ""
    error: str = ""  # why it did not finish (timeout, shell ended, could not start)
    ended: bool = False  # the shell itself is gone
    truncated: bool = False


def clamp_timeout(timeout: object) -> int:
    try:
        t = int(timeout) if timeout is not None else 0
    except (TypeError, ValueError):
        t = 0
    return max(1, min(t or DEFAULT_TIMEOUT_S, MAX_TIMEOUT_S))


def parse_ssh_login(command: str) -> Optional[List[str]]:
    """Arguments for a connection when ``command`` is ``ssh`` to a host with nothing to run there.

    ``ssh host``, ``ssh -p 2222 me@host`` → the arguments to keep. Asking for a shell there
    (``ssh host -t bash``, ``ssh host bash -l``) is a login too. ``ssh host uptime``, a
    pipeline, or anything else → ``None`` (it runs as a normal command).
    """
    text = (command or "").strip()
    if not text or _SHELL_META_RE.search(text):
        return None
    try:
        toks = shlex.split(text)
    except ValueError:
        return None
    if len(toks) < 2 or os.path.basename(toks[0]) != "ssh":
        return None
    keep: List[str] = []
    host = ""
    i = 1
    while i < len(toks):
        tok = toks[i]
        if host and not tok.startswith("-"):
            # Something to run there. Only a bare shell still means "log me in".
            rest = toks[i:]
            is_shell = os.path.basename(rest[0]) in _LOGIN_SHELLS and all(
                t in ("-l", "-i", "-li", "-il", "--login") for t in rest[1:]
            )
            return keep if is_shell else None
        if tok.startswith("-") and len(tok) > 1:
            letters = tok[1:]
            flag = letters[0]
            if flag in _SSH_VALUE_FLAGS:
                if len(letters) > 1:  # -p2222
                    keep.append(tok)
                elif i + 1 < len(toks):
                    keep.extend([tok, toks[i + 1]])
                    i += 1
                else:
                    return None
            else:
                kept = "".join(c for c in letters if c not in _SSH_DROP_FLAGS)
                if kept:
                    keep.append("-" + kept)
        else:
            host = tok
            keep.append(tok)
        i += 1
    return keep if host else None


def split_ssh_password(command: str) -> Tuple[str, str]:
    """``sshpass -p PW ssh ...`` → ``("ssh ...", "PW")`` when what is left is a login.

    Models reach for ``sshpass`` when given a password. For a login the password goes to the
    connection that stays open; anything else is returned unchanged, with no password.
    """
    text = (command or "").strip()
    if not text.startswith("sshpass") or _SHELL_META_RE.search(text):
        return command, ""
    try:
        toks = shlex.split(text)
    except ValueError:
        return command, ""
    if len(toks) < 3 or os.path.basename(toks[0]) != "sshpass" or not toks[1].startswith("-p"):
        return command, ""
    if toks[1] == "-p":
        password, rest = toks[2], toks[3:]
    else:
        password, rest = toks[1][2:], toks[2:]
    rest_cmd = shlex.join(rest)
    if not password or parse_ssh_login(rest_cmd) is None:
        return command, ""
    return rest_cmd, password


_askpass_file = ""


def _askpass_path() -> str:
    """A small program that hands ssh the password from the environment; made once per run."""
    global _askpass_file
    if _askpass_file and os.path.isfile(_askpass_file):
        return _askpass_file
    d = tempfile.mkdtemp(prefix="agent-askpass-")
    path = os.path.join(d, "askpass")
    with open(path, "w", encoding="utf-8") as f:
        f.write("#!/bin/sh\nprintf '%s\\n' \"$AGENT_SSH_PASSWORD\"\n")
    os.chmod(path, stat.S_IRWXU)
    atexit.register(shutil.rmtree, d, True)
    _askpass_file = path
    return path


def ssh_host_of(args: List[str]) -> str:
    """The ``user@host`` (or host) among ssh arguments from :func:`parse_ssh_login`."""
    i = 0
    while i < len(args):
        tok = args[i]
        if tok.startswith("-") and len(tok) > 1:
            if tok[1] in _SSH_VALUE_FLAGS and len(tok) == 2:
                i += 1
        else:
            return tok
        i += 1
    return ""


def clean_name(raw: object) -> str:
    """A shell name from what a user or model wrote; empty when it names no particular shell."""
    name = _NAME_RE.sub("-", str(raw or "").strip()).strip("-")[:40]
    return "" if name.lower() in _NOT_A_NAME else name


_LIVE: "weakref.WeakSet[Shell]" = weakref.WeakSet()


@atexit.register
def _close_all_at_exit() -> None:
    for sh in list(_LIVE):
        try:
            sh.close()
        except Exception:
            pass


class Shell:
    """One long-lived shell, here or on another computer."""

    def __init__(
        self,
        name: str,
        *,
        ssh_args: Optional[List[str]] = None,
        start_dir: str = "",
        managed: bool = False,
        password: str = "",
    ) -> None:
        self.name = name
        # For an ssh login that asks for one. Kept in memory only (so /shell restart can log
        # in again); never written to a session file.
        self.password = password or ""
        # Opened on purpose with /shell (and so reopened by /session load), as opposed to a
        # connection that came about by running ssh in the shell.
        self.managed = managed
        self.ssh_args = list(ssh_args) if ssh_args else None
        self.host = ssh_host_of(self.ssh_args) if self.ssh_args else ""
        self.cwd = start_dir or ""
        self._start_dir = start_dir or ""
        self._proc: Optional[subprocess.Popen] = None
        self._q: "queue.Queue[Tuple[str, Optional[str]]]" = queue.Queue()
        self._marker = ""
        self._lock = threading.RLock()

    # --- state ---

    @property
    def remote(self) -> bool:
        return self.ssh_args is not None

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def where(self) -> str:
        return self.host if self.remote else "this computer"

    # --- start and stop ---

    def _argv(self) -> List[str]:
        if self.ssh_args is not None:
            # With a password ssh must be allowed to ask (it asks the askpass program, once).
            auth = ["-o", "NumberOfPasswordPrompts=1"] if self.password else ["-o", "BatchMode=yes"]
            return [
                "ssh", "-T",
                *auth,
                # A host never seen before is accepted and remembered; a changed key is still refused.
                "-o", "StrictHostKeyChecking=accept-new",
                "-o", f"ConnectTimeout={CONNECT_TIMEOUT_S - 5}",
                "-o", "ServerAliveInterval=15",
                "-o", "ServerAliveCountMax=3",
                *self.ssh_args,
                _REMOTE_SHELL,
            ]  # fmt: skip
        bash = shutil.which("bash")
        return [bash, "--noprofile", "--norc"] if bash else ["/bin/sh"]

    def start(self) -> str:
        """Start the shell. Returns ``""`` or why it could not start."""
        with self._lock:
            if self.alive:
                return ""
            self._discard()
            cwd = self._start_dir if (not self.remote and os.path.isdir(self._start_dir)) else None
            env = None
            if self.remote and self.password:
                env = dict(os.environ)
                env.update(
                    SSH_ASKPASS=_askpass_path(),
                    SSH_ASKPASS_REQUIRE="force",
                    AGENT_SSH_PASSWORD=self.password,
                )
                env.setdefault("DISPLAY", "none")  # older ssh uses askpass only when this is set
            try:
                proc = subprocess.Popen(
                    self._argv(),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=cwd,
                    env=env,
                    start_new_session=True,  # its own process group: Ctrl-C in the terminal is not ours to share
                )
            except Exception as e:
                return f"could not start {'ssh' if self.remote else 'a shell'}: {e}"
            self._proc = proc
            self._q = queue.Queue()
            self._marker = "__agent_shell_" + uuid.uuid4().hex + "__"
            for stream, pipe in (("out", proc.stdout), ("err", proc.stderr)):
                threading.Thread(target=self._pump, args=(stream, pipe, self._q), daemon=True).start()
            _LIVE.add(self)
            # The shell must outlive a Ctrl-C meant for the command it is running.
            hello = self._exchange("trap : INT", CONNECT_TIMEOUT_S if self.remote else 10, first=True)
            if hello.exit_code is None or hello.ended:
                why = (hello.stderr or hello.error or "no answer").strip().splitlines()
                self._discard()
                return why[-1] if why else "no answer"
            self.cwd = hello.cwd or self.cwd
            return ""

    @staticmethod
    def _pump(stream: str, pipe, q: "queue.Queue[Tuple[str, Optional[str]]]") -> None:
        try:
            for raw in iter(pipe.readline, b""):
                q.put((stream, raw.decode("utf-8", errors="replace")))
        except Exception:
            pass
        q.put((stream, None))  # end of this stream

    def _discard(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if pipe:
                    pipe.close()
            except Exception:
                pass
        try:
            proc.wait(timeout=2)
        except Exception:
            pass

    def close(self) -> None:
        with self._lock:
            self._discard()

    # --- running a command ---

    def run(self, command: str, timeout: object = None) -> ShellResult:
        with self._lock:
            if not self.alive:
                err = self.start()
                if err:
                    return ShellResult(error=err, ended=True)
            return self._exchange(command, clamp_timeout(timeout))

    def _exchange(self, command: str, timeout: float, *, first: bool = False) -> ShellResult:
        proc = self._proc
        assert proc is not None and proc.stdin is not None
        m = self._marker
        # One eval: a syntax error or an unclosed quote in the command cannot swallow the
        # marker. No stdin: a program that asks for input fails instead of waiting forever.
        line = (
            f"eval {shlex.quote(command)} </dev/null; __agent_rc=$?; "
            f"printf '\\n%s %s %s\\n' {m} \"$__agent_rc\" \"$PWD\"; printf '\\n%s\\n' {m} >&2\n"
        )
        try:
            proc.stdin.write(line.encode("utf-8"))
            proc.stdin.flush()
        except Exception:
            return self._ended(ShellResult())
        res = ShellResult()
        deadline = time.monotonic() + timeout
        try:
            done = self._read_to_marker(res, deadline, discard=first)
        except BaseException:
            # The user stopped the turn: stop the command, keep the shell if it lets us.
            self._interrupt(res)
            raise
        if done:
            return res
        if res.ended:
            return self._ended(res)
        self._interrupt(res)
        res.exit_code = None
        res.error = f"timed out after {int(timeout)} seconds and was stopped"
        return res

    def _read_to_marker(self, res: ShellResult, deadline: float, *, discard: bool = False) -> bool:
        """Collect output until both streams reach the marker. False on timeout or shell end."""
        out: List[str] = []
        err: List[str] = []
        size = 0
        seen = {"out": False, "err": False}
        closed = 0
        m = self._marker
        ok = False
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                stream, text = self._q.get(timeout=min(left, 0.5))
            except queue.Empty:
                continue
            if text is None:
                closed += 1
                if closed >= 2:
                    res.ended = True
                    break
                continue
            if text.startswith(m):
                seen[stream] = True
                if stream == "out":
                    parts = text.rstrip("\n").split(" ", 2)
                    try:
                        res.exit_code = int(parts[1])
                    except (IndexError, ValueError):
                        res.exit_code = 0
                    res.cwd = parts[2] if len(parts) > 2 else ""
                if seen["out"] and seen["err"]:
                    ok = True
                    break
                continue
            if size < MAX_CAPTURE_CHARS:
                (out if stream == "out" else err).append(text)
                size += len(text)
            else:
                res.truncated = True
        # The marker starts on a line of its own; the newline before it is ours, not the command's.
        res.stdout = "" if discard else _drop_one_newline("".join(out))
        res.stderr = _drop_one_newline("".join(err))
        if ok and res.cwd:
            self.cwd = res.cwd
        if not ok and res.exit_code is not None and not res.ended:
            res.exit_code = None  # half a marker is not an answer
        return ok

    def _interrupt(self, res: ShellResult) -> None:
        """Stop the running command. The shell survives if it answers; otherwise it is closed."""
        proc = self._proc
        if proc is None:
            return
        if not self.remote:
            try:
                os.killpg(proc.pid, signal.SIGINT)
                late = ShellResult()
                if self._read_to_marker(late, time.monotonic() + INTERRUPT_GRACE_S):
                    res.stdout += late.stdout
                    res.stderr += late.stderr
                    return
            except Exception:
                pass
        # A remote command cannot be signalled over the pipe, and a local one ignored us.
        self._discard()
        res.ended = True

    def _ended(self, res: ShellResult) -> ShellResult:
        code = None
        try:
            code = self._proc.wait(timeout=2) if self._proc else None
        except Exception:
            pass
        self._discard()
        res.ended = True
        if res.exit_code is None:
            res.exit_code = code
        return res


def _drop_one_newline(text: str) -> str:
    return text[:-1] if text.endswith("\n") else text


class ShellSet:
    """A session's shells: one current, others by name."""

    def __init__(self, get_dir: Callable[[], str], set_dir: Callable[[str], None]) -> None:
        self._get_dir = get_dir  # the session's directory on this computer
        self._set_dir = set_dir
        self.shells: Dict[str, Shell] = {}
        self.current = MAIN
        self._lock = threading.RLock()

    # --- lookup ---

    def current_shell(self) -> Optional[Shell]:
        return self.shells.get(self.current)

    def remote_host(self) -> str:
        sh = self.current_shell()
        return sh.host if sh is not None and sh.remote else ""

    def _get(self, name: str) -> Tuple[Optional[Shell], str]:
        sh = self.shells.get(name)
        if sh is not None:
            return sh, ""
        if len(self.shells) >= MAX_SHELLS:
            return None, f"{MAX_SHELLS} shells are open already ({', '.join(self.shells)}). Close one first."
        sh = Shell(name, start_dir=self._get_dir())
        self.shells[name] = sh
        return sh, ""

    def _resolve(self, wanted: object) -> str:
        """The open shell a name refers to; the current one when it refers to none.

        A name never opens a shell here. Models fill this in with guesses ("bash", "barb" for
        a connection to barb.example.edu), and a guess must not move a command to another
        computer.
        """
        name = clean_name(wanted)
        if not name or name in self.shells:
            return name or self.current
        low = name.lower()
        for known, sh in self.shells.items():
            if low in known.lower() or (sh.host and low in sh.host.lower()):
                return known
        return self.current

    def describe(self) -> List[str]:
        """One line per shell, the current one marked."""
        rows = []
        for name, sh in self.shells.items():
            mark = "*" if name == self.current else " "
            state = "" if sh.alive else "  (not running)"
            rows.append(f"{mark} {name:<14} {sh.where()}  {sh.cwd or '?'}{state}")
        return rows

    # --- changing the set ---

    def use(self, name: str) -> str:
        with self._lock:
            if name not in self.shells:
                if name != MAIN:
                    return f"No shell is named {name!r}. Open shells: {', '.join(self.shells) or MAIN}."
            self.current = name
            sh = self.shells.get(name)
            if sh is not None and not sh.remote and sh.cwd:
                self._set_dir(sh.cwd)
            return ""

    def open_local(self, name: str) -> str:
        with self._lock:
            if name in self.shells:
                return f"A shell named {name!r} is already open."
            sh, err = self._get(name)
            if sh is None:
                return err
            sh.managed = True
            err = sh.start()
            if err:
                self.shells.pop(name, None)
                return err
            self.current = name
            return ""

    def connect(
        self, ssh_args: List[str], name: str = "", *, managed: bool = False, password: str = ""
    ) -> Tuple[Optional[Shell], str]:
        """Open a shell on another computer and make it the current one."""
        with self._lock:
            host = ssh_host_of(ssh_args)
            name = clean_name(name) or clean_name(host) or "remote"
            old = self.shells.get(name)
            if old is not None:
                if old.remote and old.alive:
                    old.managed = old.managed or managed
                    self.current = name
                    return old, ""
                old.close()
                self.shells.pop(name, None)
            if len(self.shells) >= MAX_SHELLS:
                return None, f"{MAX_SHELLS} shells are open already. Close one first."
            sh = Shell(name, ssh_args=ssh_args, managed=managed, password=password)
            err = sh.start()
            if err:
                return None, err
            self.shells[name] = sh
            self.current = name
            return sh, ""

    def close(self, name: str = "") -> str:
        with self._lock:
            name = name or self.current
            sh = self.shells.pop(name, None)
            if sh is None:
                return f"No shell is named {name!r}."
            sh.close()
            if self.current == name:
                self.current = MAIN
            return ""

    def close_all(self) -> None:
        with self._lock:
            for sh in self.shells.values():
                sh.close()
            self.shells.clear()
            self.current = MAIN

    # --- running ---

    def run(self, command: str, timeout: object = None, shell: str = "") -> Tuple[ShellResult, Shell, List[str]]:
        """Run in the current shell, or in the one named. Returns ``(result, shell, notes)``."""
        notes: List[str] = []
        with self._lock:
            name = self._resolve(shell)
            is_current = name == self.current
            sh, err = self._get(name)
            if sh is None:
                return ShellResult(error=err), Shell(name), notes
            # The session's directory may have been moved by /cd since the shell last ran.
            if is_current and not sh.remote and sh.alive:
                want = self._get_dir()
                if want and sh.cwd and os.path.realpath(want) != os.path.realpath(sh.cwd):
                    sh.run("cd -- " + shlex.quote(want), 10)
        if not sh.alive:
            sh.start()  # so "before" is where the shell really is (a failure is reported by run)
        before = sh.cwd
        res = sh.run(command, timeout)
        with self._lock:
            if res.ended:
                self.shells.pop(name, None)
                if self.current == name:
                    self.current = MAIN
                if sh.remote:
                    still = " The command may still be running there." if "timed out" in res.error else ""
                    notes.append(
                        f"The connection to {sh.host} is closed.{still} Commands now run on this computer again."
                    )
                elif res.error.startswith("could not start"):
                    pass
                else:
                    notes.append(
                        "That shell has ended. The next command starts a new one; directory changes "
                        "and variables set before are gone."
                    )
            elif res.cwd and is_current and not sh.remote:
                self._set_dir(res.cwd)
            if not res.ended and res.cwd and before and res.cwd != before:
                notes.append(f"Now in {res.cwd}")
        return res, sh, notes

    def cd(self, path: str) -> ShellResult:
        """Change the current shell's directory (used by ``/cd`` when the shell is remote)."""
        res, _sh, _notes = self.run("cd -- " + shlex.quote(path), 15)
        return res


def format_result(res: ShellResult, sh: Shell, notes: List[str]) -> str:
    """The text a model or user sees: output, then notes, then the exit code."""
    if res.error and res.exit_code is None and not (res.stdout or res.stderr):
        text = f"Command error: {res.error}."
        if "timed out" in res.error:
            text += f" For a slow command, pass a larger timeout (up to {MAX_TIMEOUT_S})."
        return "\n".join([text, *notes])
    lines = [f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"]
    if res.truncated:
        lines.append("(Output was very long; the end of it was dropped.)")
    lines.extend(notes)
    if sh.remote and not res.ended:
        lines.append(
            f"Ran on {sh.host}. read_file and the other file tools work on this computer, "
            f"not on {sh.host}; use shell commands for files there."
        )
    if res.error:
        lines.append(f"Command error: {res.error}.")
    elif res.exit_code is None:
        lines.append("Exit code: unknown")
    else:
        lines.append(f"Exit code: {res.exit_code} ({'success' if res.exit_code == 0 else 'failed'})")
    return "\n".join(lines)
