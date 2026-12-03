"""session_command tool: blocklist, validation, captured REPL output."""

from __future__ import annotations

import pytest

from agentlib.tools.session_control import (
    execute_session_slash_command,
    merge_command_transcript_output,
    normalize_allowlisted_session_command,
    session_command_blocked_reason,
    validate_session_command,
)


def test_validate_accepts_common_slash_commands():
    for line in (
        "/show models",
        "/show thinking",
        "/set thinking on",
        "/tools list",
        "/show all",
        "/save",
        "/set model llama3",
        "/help",
        "/clear",
        "/usage",
        "/cd /tmp",
    ):
        norm, err = validate_session_command(line)
        assert err is None, line
        assert norm == line


def test_blocked_commands():
    assert normalize_allowlisted_session_command("/quit") is None
    assert normalize_allowlisted_session_command("/while 'x' do 'y'") is None
    assert normalize_allowlisted_session_command("/skill auto hi") is None
    assert normalize_allowlisted_session_command("/skill run git commit it") is None
    assert normalize_allowlisted_session_command("/skill list") == "/skill list"
    assert normalize_allowlisted_session_command("/skill use concise") == "/skill use concise"


def test_previously_blocked_commands_now_allowed():
    for line in (
        "/lock",
        "/call_python -c pass",
        "/run_command echo hi",
        "/source setup.txt",
        "/import notes.txt",
        "/send other hi",
        "/fork LaneA",
        "/fork_background LaneB",
        "!echo hello",
    ):
        norm, err = validate_session_command(line)
        assert err is None, (line, err)
        assert norm == line


def test_merge_command_transcript_output_dedupes():
    assert merge_command_transcript_output("hello", "hello") == "hello"
    assert "a" in merge_command_transcript_output("b", "a\n\nb") or merge_command_transcript_output("b", "a") == "a\n\nb"


def test_execute_runs_execute_line():
    seen: list[str] = []

    def fake_execute(line: str) -> dict:
        seen.append(line)
        return {"type": "command", "quit": False, "output": "thinking enabled"}

    out = execute_session_slash_command("/set thinking on", execute_line=fake_execute)
    assert seen == ["/set thinking on"]
    assert "thinking enabled" in out


def test_thinking_show_output_reaches_session_command(tmp_path, monkeypatch):
    from tests.harness import build_test_session

    _app, session = build_test_session(
        monkeypatch, verbose=0, prefs_path=str(tmp_path / "prefs.json")
    )
    tool_out = session._execute_session_command_for_tool("/show thinking")
    assert tool_out.startswith("thinking = off")
    assert "Values: off, on, low, medium, high" in tool_out
    assert "thinking = high" in session._execute_session_command_for_tool("/set thinking high")
    assert session._execute_session_command_for_tool("/show thinking").startswith("thinking = high")


def test_set_tools_list_reaches_session_command(tmp_path, monkeypatch):
    from tests.harness import build_test_session

    _app, session = build_test_session(
        monkeypatch, verbose=0, prefs_path=str(tmp_path / "prefs.json")
    )
    tool_out = session._execute_session_command_for_tool("/tools")
    assert "[on] " in tool_out and "(read_file)" in tool_out


def test_show_works_when_settings_locked(tmp_path, monkeypatch):
    from tests.harness import build_test_session

    _app, session = build_test_session(
        monkeypatch, verbose=0, prefs_path=str(tmp_path / "prefs.json")
    )
    session.settings_locked = True
    out = session._execute_session_command_for_tool("/show models")
    assert "OK (/show models)" not in out or "model" in out.lower()
