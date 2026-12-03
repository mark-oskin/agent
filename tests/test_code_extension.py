"""Tests for ``extensions/code.py``: one agent, with the extension running the tests."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from agentlib.settings import AgentSettings

_EXT = Path(__file__).resolve().parent.parent / "extensions" / "code.py"
PY = f'"{sys.executable}"'


@pytest.fixture(scope="module")
def code_ext():
    spec = importlib.util.spec_from_file_location("code_ext_under_test", _EXT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _session(cwd, on_prompt, **prefs):
    """A session whose "agent" is ``on_prompt(prompt, n) -> reply`` (it may edit files in cwd)."""
    prompts: list[str] = []

    def el(line: str, emit=None):
        prompts.append(line)
        return {"type": "turn", "answer": on_prompt(line, len(prompts)) or ""}

    class S:
        settings = AgentSettings.defaults()
        session_cwd = str(cwd)
        execute_line = staticmethod(el)

    for k, v in prefs.items():
        S.settings.extension_set_from_text("code_pipeline", k, str(v))
    return S(), prompts


def _git_init(path):
    for args in (["init", "-q"], ["add", "-A"], ["-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-qm", "init", "--allow-empty"]):
        subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True)


# --- arguments ---------------------------------------------------------------------


def test_parse_args(code_ext):
    p = code_ext._parse_args
    assert p("") == code_ext._Args()
    a = p('  --plan --test "pytest -q tests/unit"  fix login ')
    assert (a.plan, a.no_test, a.test_command, a.request) == (True, False, "pytest -q tests/unit", "fix login")
    assert p("--no-test do it").no_test
    assert p("--test").error
    # An unknown flag is where the request starts; the request keeps its line breaks.
    assert p("--verbose flag\n    def f():\n        return 1").request == "--verbose flag\n    def f():\n        return 1"


def test_usage_when_no_request(code_ext, tmp_path):
    s, prompts = _session(tmp_path, lambda p, n: "x")
    assert "Usage" in code_ext._run_pipeline(s, "--plan")
    assert prompts == []


# --- test command --------------------------------------------------------------------


def test_detect_test_command(code_ext, tmp_path):
    d = code_ext.detect_test_command
    assert d(str(tmp_path)) == ""
    (tmp_path / "Makefile").write_text("build:\n\ttrue\ntest:\n\ttrue\n")
    assert d(str(tmp_path)) == "make test"
    (tmp_path / "go.mod").write_text("module x\n")
    assert d(str(tmp_path)) == "go test ./..."
    (tmp_path / "Cargo.toml").write_text("[package]\n")
    assert d(str(tmp_path)) == "cargo test"
    (tmp_path / "package.json").write_text('{"scripts": {"test": "echo \\"Error: no test specified\\" && exit 1"}}')
    assert d(str(tmp_path)) == "cargo test"
    (tmp_path / "package.json").write_text('{"scripts": {"test": "vitest run"}}')
    assert d(str(tmp_path)) == "npm test"
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "test_x.py").write_text("")
    assert d(str(tmp_path)) == "npm test"  # skipped folder
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("")
    assert d(str(tmp_path)) == "python3 -m pytest -q"
    (tmp_path / "uv.lock").write_text("")
    assert d(str(tmp_path)) == "uv run pytest -q"


def test_command_from_reply(code_ext):
    c = code_ext._command_from_reply
    assert c("pytest -q") == "pytest -q"
    assert c("The command is `npm test`.") == "npm test"
    assert c("Run this:\n```bash\n$ make check\n```") == "make check"
    assert c("NONE") == "" and c("None.") == "" and c("") == ""


def test_run_tests_reports_exit_and_keeps_the_end_of_output(code_ext, tmp_path):
    ok = code_ext.run_tests(f"{PY} -c \"print('fine')\"", str(tmp_path), 30, 4000)
    assert ok.passed and ok.exit_code == 0 and "fine" in ok.output
    bad = code_ext.run_tests(f"{PY} -c \"print('a'*3000); print('THE_END'); raise SystemExit(3)\"", str(tmp_path), 30, 500)
    assert not bad.passed and bad.exit_code == 3
    assert bad.output.endswith("THE_END") and "not shown" in bad.output
    slow = code_ext.run_tests(f"{PY} -c \"import time; time.sleep(30)\"", str(tmp_path), 1, 500)
    assert not slow.passed and "did not finish" in slow.output


# --- pipeline ------------------------------------------------------------------------


def test_pass_first_time(code_ext, tmp_path):
    s, prompts = _session(tmp_path, lambda p, n: "changed calc.py")
    msg = code_ext._run_pipeline(s, f"--test '{PY} -c pass' add multiply\n  with a test")
    assert msg.startswith("[code] Done: tests pass (")
    assert len(prompts) == 1
    assert "REQUEST:\nadd multiply\n  with a test" in prompts[0]
    assert "The tests will be run for you afterwards" in prompts[0]
    assert "JSON" not in prompts[0] and "VERDICT" not in prompts[0]
    assert "changed calc.py" in msg


def test_failure_goes_back_to_the_agent_until_tests_pass(code_ext, tmp_path):
    flag = tmp_path / "fixed.txt"

    def agent(prompt, n):
        if n == 3:
            flag.write_text("ok")
        return f"reply {n}"

    cmd = f"{PY} -c \"import os,sys; print('boom_output'); sys.exit(0 if os.path.exists('fixed.txt') else 1)\""
    s, prompts = _session(tmp_path, agent, test_command=cmd)
    msg = code_ext._run_pipeline(s, "add a feature")
    assert "Done: tests pass after 2 fix attempt(s)" in msg
    assert len(prompts) == 3
    assert prompts[1].startswith("The tests failed.") and "boom_output" in prompts[1] and "(exit code: 1)" in prompts[1]


def test_gives_up_after_fix_attempts_max(code_ext, tmp_path):
    cmd = f"{PY} -c \"print('still_broken'); raise SystemExit(2)\""
    s, prompts = _session(tmp_path, lambda p, n: "tried", test_command=cmd)
    msg = code_ext._run_pipeline(s, "add a feature")
    assert "FAILED: tests still fail after 3 fix attempt(s)" in msg and "still_broken" in msg
    assert len(prompts) == 4  # the change + 3 fixes

    s, prompts = _session(tmp_path, lambda p, n: "tried", test_command=cmd, fix_attempts_max=1)
    assert "after 1 fix attempt(s)" in code_ext._run_pipeline(s, "add a feature")
    assert len(prompts) == 2


def test_no_test_command_is_unverified_after_asking_the_agent(code_ext, tmp_path):
    s, prompts = _session(tmp_path, lambda p, n: "NONE" if "single shell command" in p else "did it")
    msg = code_ext._run_pipeline(s, "add a feature")
    assert code_ext.UNVERIFIED in msg and "no test command" in msg
    assert len(prompts) == 2 and "did it" in msg


def test_agent_supplied_test_command_is_used(code_ext, tmp_path):
    s, prompts = _session(
        tmp_path, lambda p, n: f"`{PY} -c pass`" if "single shell command" in p else "did it"
    )
    msg = code_ext._run_pipeline(s, "add a feature")
    assert "Done: tests pass" in msg


def test_tests_added_by_the_change_are_detected(code_ext, tmp_path):
    def agent(prompt, n):
        (tmp_path / "test_new.py").write_text("def test_ok():\n    assert True\n")
        return "added test_new.py"

    s, prompts = _session(tmp_path, agent)
    msg = code_ext._run_pipeline(s, "add a feature")
    assert "Done: tests pass (python3 -m pytest -q)" in msg
    assert len(prompts) == 1


def test_no_test_flag_and_pytest_collecting_nothing_are_unverified(code_ext, tmp_path):
    s, prompts = _session(tmp_path, lambda p, n: "did it")
    msg = code_ext._run_pipeline(s, "--no_test add a feature")
    assert code_ext.UNVERIFIED in msg and "--no_test" in msg and len(prompts) == 1

    s, prompts = _session(tmp_path, lambda p, n: "did it", test_command="python3 -m pytest -q")
    msg = code_ext._run_pipeline(s, "add a feature")
    assert code_ext.UNVERIFIED in msg and "found no tests" in msg


def test_plan_flag_adds_a_planning_turn(code_ext, tmp_path):
    s, prompts = _session(tmp_path, lambda p, n: "ok")
    code_ext._run_pipeline(s, "--plan --no_test add a feature")
    assert len(prompts) == 2
    assert "Do not change any files yet" in prompts[0] and "REQUEST:\nadd a feature" in prompts[0]
    assert prompts[1].startswith("Now carry out your plan.")


def test_agent_that_changes_nothing_is_nudged_once_then_stopped(code_ext, tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    _git_init(tmp_path)
    s, prompts = _session(tmp_path, lambda p, n: "I would edit a.py")
    msg = code_ext._run_pipeline(s, "--no_test change x")
    assert "did not change any files" in msg
    assert len(prompts) == 2 and prompts[1].startswith("No files in the project have changed")

    def agent(prompt, n):
        if n == 2:
            (tmp_path / "a.py").write_text("x = 2\n")
        return "edited a.py"

    s, prompts = _session(tmp_path, agent)
    msg = code_ext._run_pipeline(s, "--no_test change x")
    assert "Change made." in msg and "a.py" in msg.split("Changed files:")[1]


def test_deleting_existing_tests_is_a_failure_the_agent_must_undo(code_ext, tmp_path):
    (tmp_path / "test_a.py").write_text("def test_ok():\n    assert True\n")
    (tmp_path / "a.py").write_text("x = 1\n")
    _git_init(tmp_path)

    def agent(prompt, n):
        if n == 1:
            (tmp_path / "a.py").write_text("x = 2\n")
            (tmp_path / "test_a.py").unlink()
        elif n == 2:
            subprocess.run(["git", "-C", str(tmp_path), "checkout", "--", "test_a.py"], check=True)
        return "ok"

    s, prompts = _session(tmp_path, agent, test_command=f"{PY} -c pass")
    msg = code_ext._run_pipeline(s, "change x")
    assert "Done: tests pass after 1 fix attempt(s)" in msg
    assert "test_a.py" in prompts[1] and "git checkout" in prompts[1]

    def deleter(prompt, n):
        (tmp_path / "a.py").write_text(f"x = {n + 5}\n")
        (tmp_path / "test_a.py").unlink(missing_ok=True)
        return "ok"

    s, prompts = _session(tmp_path, deleter, test_command=f"{PY} -c pass", fix_attempts_max=1)
    msg = code_ext._run_pipeline(s, "change x")
    assert "FAILED: existing test files were deleted (test_a.py)" in msg


# --- registration ---------------------------------------------------------------------


def test_load_and_run_through_a_real_session(monkeypatch):
    from tests.harness import build_test_session

    _app, session = build_test_session(monkeypatch, verbose=0)
    session.execute_line(f"/load {_EXT}")
    assert "/code" in session._repl_extension_commands
    out = session.execute_line("/code")
    assert "Usage" in str(out)


def test_one_run_at_a_time_per_session(code_ext, tmp_path):
    seen = []

    def agent(prompt, n):
        seen.append(code_ext._cmd_code(holder["s"], "--no_test nested").output)
        return "done"

    holder = {}
    holder["s"], _ = _session(tmp_path, agent)
    out = code_ext._cmd_code(holder["s"], "--no_test outer").output
    assert "already running" in seen[0] and "Change made" in out
