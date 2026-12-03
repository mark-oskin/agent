"""Per-session /lock: blocks changes to settings, tools, prompts and MCP servers."""

from __future__ import annotations

from agentlib.embedding import fork_embedded_session
from tests.harness import build_test_session


def _run(session, line: str) -> str:
    return session.execute_line(line).get("output") or ""


def test_lock_blocks_changes_and_allows_reading(monkeypatch, capsys, tmp_path):
    _app, session = build_test_session(monkeypatch, verbose=0, prefs_path=str(tmp_path / "agent.json"))
    assert "locked" in _run(session, "/lock")

    for line in (
        "/set verbose 2",
        "/set streaming off",
        "/reset streaming",
        "/save",
        "/tools disable read_file",
        "/tools reload",
        "/prompt set be brief",
        "/skill use concise",
        "/skill off",
        "/skill reload",
    ):
        assert "locked" in _run(session, line), line
    assert session.verbose == 0
    assert session.settings.get_bool(("agent", "streaming")) is True
    assert "read_file" in session.enabled_tools
    assert session.session_system_prompt is None
    assert session.skill_in_use() == "coding"

    for line in ("/show", "/show all", "/show streaming", "/tools", "/prompt show", "/skill list", "/skill show git"):
        assert "locked" not in _run(session, line), line

    session.execute_line("/mcp enable")
    assert "locked" in capsys.readouterr().out.lower()
    session.execute_line("/mcp list")
    assert "locked" not in capsys.readouterr().out.lower()


def test_lock_cannot_be_undone(monkeypatch, tmp_path):
    _app, session = build_test_session(monkeypatch, verbose=0, prefs_path=str(tmp_path / "agent.json"))
    _run(session, "/lock")
    assert "already locked" in _run(session, "/lock")
    assert session.settings_locked


def test_fork_copies_settings_lock(monkeypatch, tmp_path):
    app, parent = build_test_session(monkeypatch, verbose=0, prefs_path=str(tmp_path / "agent.json"))
    parent.settings_locked = True
    child = fork_embedded_session(parent, app=app)
    assert child.settings_locked


def test_fork_copies_messages_session_cwd_and_last_turn(monkeypatch, tmp_path):
    app, parent = build_test_session(monkeypatch, verbose=0, prefs_path=str(tmp_path / "agent.json"))
    parent.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]
    parent.session_cwd = str(tmp_path / "workspace")
    parent.repl_last_user_query = "question"
    parent.repl_last_assistant_answer = "answer"

    child = fork_embedded_session(parent, app=app)

    assert child.messages == parent.messages
    assert child.messages is not parent.messages
    assert child.session_cwd == parent.session_cwd
    assert child.repl_last_user_query == "question"
    assert child.repl_last_assistant_answer == "answer"
    assert child.session_save_path is None
