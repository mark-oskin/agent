"""
``/code``: make a code change, then run the project's tests until they pass.

Load with ``/load extensions/code.py`` (from the repo root) or an absolute path.

One agent does the work in the current conversation. The extension supplies the part a small
model is unreliable at: it runs the tests itself and reads the exit code, so "done" means the
tests passed rather than the model saying so.

Flow::

    /code <request>
      1. (--plan only) the agent writes a short plan without changing files
      2. the agent makes the change with its tools
      3. the extension runs the test command in the session working directory
      4. tests fail -> the output goes back to the agent to fix; repeat from 3
         (``fix_attempts_max`` times, default 3)

The test command comes from, in order: ``--test "<command>"``, the ``test_command`` setting,
detection from the project files (pytest, npm, cargo, go, make), and finally asking the agent.
When no command is found the change is reported as **unverified**.

Flags (before the request): ``--plan``, ``--no_test``, ``--test "<command>"``.

Settings: ``/set code_pipeline.<key> <value>`` (then ``/save``); ``/show code_pipeline`` lists them.
Their defaults are in ``_DEFAULTS`` below.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import threading
from typing import NamedTuple, Optional

from agentlib.repl_extensions import ReplExtensionRegistry
from agentlib.session import SessionLineResult
from agentlib.sink import sink_print_compat

# Prefs id under ``session.settings.extensions``.
EXTENSION_SETTINGS_ID = "code_pipeline"

_DEFAULTS: dict[str, object] = {
    "fix_attempts_max": 3,
    "test_timeout": 300,
    "test_command": "",
    "test_output_max": 4000,
    "user_ask_max_len": 8000,
}

_SETTINGS_HELP: dict[str, str] = {
    "fix_attempts_max": "Times test failures are sent back to the agent before giving up.",
    "test_timeout": "Seconds allowed for one run of the test command.",
    "test_command": "Shell command that runs the tests (empty: detect it).",
    "test_output_max": "Characters of test output shown to the agent (the end is kept).",
    "user_ask_max_len": "Longest request text passed to the agent, in characters.",
}

USAGE = '[code] Usage: /code [--plan] [--no_test] [--test "<command>"] <description of the change>'

#: Marks a final report whose change was not checked by any test run.
UNVERIFIED = "WARNING: unverified"


class _Config(NamedTuple):
    fix_attempts_max: int
    test_timeout: int
    test_command: str
    test_output_max: int
    user_ask_max_len: int


def _config(session) -> _Config:
    vals = dict(_DEFAULTS)
    st = getattr(session, "settings", None)
    raw = st.get(("extensions", EXTENSION_SETTINGS_ID)) if st is not None else None
    if isinstance(raw, dict):
        vals.update({k: raw[k] for k in _DEFAULTS if k in raw})

    def _int(name: str, minimum: int) -> int:
        v = vals[name]
        if isinstance(v, bool):
            v = int(v)  # a hand-edited prefs file may hold true/false
        try:
            n = int(str(v).strip(), 10)
        except (TypeError, ValueError):
            n = int(_DEFAULTS[name])  # type: ignore[call-overload]
        return max(minimum, n)

    return _Config(
        fix_attempts_max=_int("fix_attempts_max", 0),
        test_timeout=_int("test_timeout", 5),
        test_command=str(vals.get("test_command") or "").strip(),
        test_output_max=_int("test_output_max", 500),
        user_ask_max_len=_int("user_ask_max_len", 256),
    )


# --- /code arguments -----------------------------------------------------------


class _Args(NamedTuple):
    plan: bool = False
    no_test: bool = False
    test_command: str = ""
    request: str = ""
    error: str = ""


def _parse_args(rest: str) -> _Args:
    """Read leading flags; everything after them is the request, formatting untouched."""
    remaining = (rest or "").strip()
    plan = no_test = False
    test_command = ""
    while True:
        m = re.match(r"(--[A-Za-z_\-]+)(\s+|$)", remaining)
        if not m:
            break
        flag = m.group(1).replace("-", "_").lstrip("_")
        after = remaining[m.end() :]
        if flag == "plan":
            plan = True
        elif flag == "no_test":
            no_test = True
        elif flag == "test":
            q = re.match(r"""(?:"([^"]*)"|'([^']*)'|(\S+))(\s+|$)""", after)
            if not q:
                return _Args(error='[code] --test needs a command, e.g. --test "pytest -q"')
            test_command = next(g for g in q.groups()[:3] if g is not None).strip()
            after = after[q.end() :]
        else:
            break  # not one of ours: it is the start of the request
        remaining = after
    return _Args(plan, no_test, test_command, remaining.strip())


# --- Test command ----------------------------------------------------------------

_SKIP_DIRS = frozenset(
    {".git", ".venv", "venv", "env", "node_modules", "__pycache__", "build", "dist", ".tox", "target"}
)


def _has_python_tests(cwd: str, max_dirs: int = 400) -> bool:
    seen = 0
    for dirpath, dirnames, filenames in os.walk(cwd):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS and not d.startswith(".")]
        if any(
            f.endswith(".py") and (f.startswith("test_") or f.endswith("_test.py")) for f in filenames
        ):
            return True
        seen += 1
        if seen >= max_dirs:
            break
    return False


def detect_test_command(cwd: str) -> str:
    """Best guess at the shell command that runs this project's tests; ``""`` when unknown."""

    def has(name: str) -> bool:
        return os.path.isfile(os.path.join(cwd, name))

    def read(name: str) -> str:
        try:
            with open(os.path.join(cwd, name), encoding="utf-8", errors="replace") as f:
                return f.read(200_000)
        except OSError:
            return ""

    if _has_python_tests(cwd):
        return "uv run pytest -q" if has("uv.lock") else "python3 -m pytest -q"
    if has("package.json"):
        try:
            script = (json.loads(read("package.json")).get("scripts") or {}).get("test") or ""
        except (ValueError, AttributeError):
            script = ""
        if script and "no test specified" not in script:
            return "npm test"
    if has("Cargo.toml"):
        return "cargo test"
    if has("go.mod"):
        return "go test ./..."
    for mk in ("Makefile", "makefile"):
        if re.search(r"^test\s*:", read(mk), re.MULTILINE):
            return "make test"
    return ""


def _command_from_reply(reply: str) -> str:
    """Pull one shell command out of the agent's answer to "what runs the tests?"."""
    text = (reply or "").strip()
    fenced = re.search(r"```[a-zA-Z]*\n(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    lines = [ln.strip().strip("`").strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    inline = re.findall(r"`([^`\n]+)`", reply or "")
    cmd = inline[-1].strip() if (inline and not fenced) else lines[-1]
    cmd = re.sub(r"^\$\s*", "", cmd)
    if not cmd or cmd.rstrip(".").upper() == "NONE" or len(cmd) > 200:
        return ""
    return cmd


class _TestRun(NamedTuple):
    passed: bool
    no_tests: bool
    exit_code: Optional[int]
    output: str


def run_tests(command: str, cwd: str, timeout: int, output_max: int) -> _TestRun:
    try:
        p = subprocess.run(
            command,
            shell=True,
            cwd=cwd or None,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return _TestRun(False, False, None, f"The command did not finish within {timeout} seconds.")
    except OSError as e:
        return _TestRun(False, False, None, f"The command could not be run: {e}")
    out = ((p.stdout or "") + ("\n" + p.stderr if p.stderr else "")).strip()
    if len(out) > output_max:
        out = f"[... first {len(out) - output_max} characters not shown]\n" + out[-output_max:]
    # pytest exits 5 when it collected nothing: that is "no tests", not a failure of the change.
    no_tests = p.returncode == 5 and "pytest" in command
    return _TestRun(p.returncode == 0, no_tests, p.returncode, out or "(no output)")


# --- Helpers ---------------------------------------------------------------------


def _msg(line: str) -> None:
    sink_print_compat(f"[code] {line}")


def _ask_agent(session, prompt: str) -> str:
    res = session.execute_line(prompt.strip())
    if not isinstance(res, dict):
        return str(res or "")
    if res.get("type") == "turn":
        return str(res.get("answer") or "")
    return str(res.get("output") or "")


def _git(cwd: str, *args: str) -> Optional[str]:
    try:
        p = subprocess.run(
            ["git", "-C", cwd, *args], capture_output=True, text=True, errors="replace", timeout=25
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout if p.returncode == 0 else None


def _tree_state(cwd: str) -> Optional[str]:
    """Something that changes when files in a git work tree change; ``None`` outside git."""
    status = _git(cwd, "status", "--porcelain")
    if status is None:
        return None
    return status + (_git(cwd, "diff") or "")


_TEST_FILE = re.compile(r"(^|/)(tests?/.*|test_[^/]*|[^/]*_test\.[^/]+|[^/]*\.(test|spec)\.[^/]+)$", re.IGNORECASE)


def _deleted_test_files(cwd: str) -> list[str]:
    """Tracked test files that no longer exist (git work trees only)."""
    out = _git(cwd, "ls-files", "--deleted") or ""
    return [f for f in out.splitlines() if f.strip() and _TEST_FILE.search(f.strip())][:20]


def _changed_files(cwd: str) -> str:
    status = (_git(cwd, "status", "--short") or "").rstrip()
    lines = status.splitlines()
    if len(lines) > 30:
        lines = lines[:30] + [f"... and {len(lines) - 30} more"]
    return "\n".join(lines)


# --- Prompts ---------------------------------------------------------------------

PLAN_PROMPT = (
    "Plan the change below. Do not change any files yet.\n"
    "- Look at the project with your tools first.\n"
    "- List the steps in order, naming the files to change or create.\n"
    "- Say how the change will be tested.\n\n"
    "REQUEST:\n{request}"
)

IMPLEMENT_PROMPT = (
    "Make the change below in the project in the working directory.\n"
    "- Look at the existing code first and follow its style.\n"
    "- Make the smallest change that does the job.\n"
    "- Add or update tests for the change. Keep the existing tests.\n"
    "- Do the work with your tools; do not just describe it.\n"
    "{tests_line}"
    "When you are finished, reply with a short list of the files you changed.\n\n"
    "REQUEST:\n{request}"
)

IMPLEMENT_AFTER_PLAN_PROMPT = (
    "Now carry out your plan.\n"
    "- Make the smallest change that does the job.\n"
    "- Add or update tests for the change.\n"
    "- Do the work with your tools; do not just describe it.\n"
    "{tests_line}"
    "When you are finished, reply with a short list of the files you changed."
)

NOTHING_CHANGED_PROMPT = (
    "No files in the project have changed. The change has not been made yet. "
    "Make it now with your tools, then reply with a short list of the files you changed."
)

FIX_PROMPT = (
    "The tests failed. Find the cause and fix it with your tools, "
    "then reply with a short list of what you changed.\n\n"
    "$ {command}\n{output}\n(exit code: {exit_code})"
)

DELETED_TESTS_PROMPT = (
    "These existing test files were deleted:\n{files}\n\n"
    "Existing tests must stay. Restore each one with run_command: git checkout -- <file>\n"
    "Then add the tests for your change to it, and reply with a short list of what you changed."
)

FIND_TESTS_PROMPT = (
    "What single shell command runs this project's tests from the working directory? "
    "Reply with only the command on one line. If the project has no tests, reply NONE."
)


# --- Pipeline ----------------------------------------------------------------------


def _run_pipeline(session, rest: str) -> str:
    if not callable(getattr(session, "execute_line", None)):
        return "[code] This host cannot run /code (the session has no execute_line)."
    args = _parse_args(rest)
    if args.error:
        return args.error
    request = args.request
    if not request:
        return USAGE
    cfg = _config(session)
    if len(request) > cfg.user_ask_max_len:
        request = request[: cfg.user_ask_max_len] + "\n…(truncated)"
    cwd = (getattr(session, "session_cwd", None) or "").strip() or os.getcwd()

    command = "" if args.no_test else (args.test_command or cfg.test_command or detect_test_command(cwd))
    tests_line = (
        f"- The tests will be run for you afterwards with: {command}\n"
        if command
        else ""
    )

    before = _tree_state(cwd)
    if args.plan:
        _msg("Planning …")
        _ask_agent(session, PLAN_PROMPT.format(request=request))
        prompt = IMPLEMENT_AFTER_PLAN_PROMPT.format(tests_line=tests_line)
    else:
        prompt = IMPLEMENT_PROMPT.format(tests_line=tests_line, request=request)

    _msg("Making the change …")
    summary = _ask_agent(session, prompt)
    if before is not None and _tree_state(cwd) == before:
        _msg("No files changed; asking the agent to make the change.")
        summary = _ask_agent(session, NOTHING_CHANGED_PROMPT)
        if _tree_state(cwd) == before:
            return "[code] Stopped: the agent did not change any files.\n\nLast reply:\n" + summary[:1500]

    def report(head: str, tail: str = "") -> str:
        parts = [f"[code] {head}"]
        files = _changed_files(cwd)
        if files:
            parts.append("Changed files:\n" + files)
        if tail:
            parts.append(tail)
        elif summary.strip():
            parts.append("Agent's summary:\n" + summary.strip()[:1500])
        return "\n\n".join(parts)

    if args.no_test:
        return report(f"Change made. {UNVERIFIED}: tests were skipped (--no_test).")

    if not command:
        # The change may have added the first tests; look again before asking the agent.
        command = detect_test_command(cwd)
    if not command:
        _msg("No test command found; asking the agent.")
        command = _command_from_reply(_ask_agent(session, FIND_TESTS_PROMPT))
    if not command:
        return report(f"Change made. {UNVERIFIED}: no test command was found for this project.")

    attempt = 0
    while True:
        deleted = _deleted_test_files(cwd)
        if deleted:
            names = ", ".join(deleted)
            _msg(f"Existing test files were deleted: {names}")
            failure = f"FAILED: existing test files were deleted ({names})."
            detail = ""
            fix_prompt = DELETED_TESTS_PROMPT.format(files="\n".join(deleted))
        else:
            _msg(f"Running tests: {command}")
            run = run_tests(command, cwd, cfg.test_timeout, cfg.test_output_max)
            if run.passed:
                fixes = f" after {attempt} fix attempt(s)" if attempt else ""
                return report(f"Done: tests pass{fixes} ({command}).")
            if run.no_tests:
                return report(f"Change made. {UNVERIFIED}: `{command}` found no tests to run.")
            _msg(f"Tests failed (exit code {run.exit_code}).")
            failure = f"FAILED: tests still fail after {attempt} fix attempt(s) ({command})."
            detail = "Last test output:\n" + run.output
            fix_prompt = FIX_PROMPT.format(command=command, output=run.output, exit_code=run.exit_code)
        if attempt >= cfg.fix_attempts_max:
            return report(failure, detail)
        attempt += 1
        _msg(f"Fix attempt {attempt}/{cfg.fix_attempts_max} …")
        summary = _ask_agent(session, fix_prompt)


# --- Registration ------------------------------------------------------------------

_running_guard = threading.Lock()
_running: set[int] = set()


def _cmd_code(session, rest: str) -> SessionLineResult:
    key = id(session)
    with _running_guard:
        if key in _running:
            return SessionLineResult(output="[code] /code is already running in this session.")
        _running.add(key)
    try:
        return SessionLineResult(output=_run_pipeline(session, rest))
    except Exception as e:
        return SessionLineResult(output=f"[code] error: {type(e).__name__}: {e}")
    finally:
        with _running_guard:
            _running.discard(key)


def describe_repl_load_options() -> str:
    return (
        "This extension has no load options. After loading:\n"
        '  /code [--plan] [--no_test] [--test "<command>"] <description of the change>\n'
        f"Settings: /set {EXTENSION_SETTINGS_ID}.NAME VALUE  (/show {EXTENSION_SETTINGS_ID} lists them)."
    )


def register_repl(_session, registry: ReplExtensionRegistry):
    registry.register_help(
        '/code [--plan] [--no_test] [--test "<command>"] <description> — '
        "make a code change, then run the tests and fix failures until they pass."
    )
    registry.register_command("code", _cmd_code)
    registry.register_settings(EXTENSION_SETTINGS_ID, _DEFAULTS, help=_SETTINGS_HELP)
    return None
