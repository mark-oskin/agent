"""Context-size clamp, /quit scope, auto_save and --resume, remote-shell notes, /usage, --config."""

import asyncio
import json
import os
import pathlib
import threading

import pytest

from agentlib import prefs
from agentlib import session_file as SF
from tests.test_shells import FAKE_SSH, fake_ssh  # noqa: F401  (fixture)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    SF.reset_autosave_for_tests()
    return tmp_path


def _new():
    from agentlib.embedding import build_embedded_session

    return build_embedded_session(verbose=0)


def _messages(path, saved, i):
    return SF.load_conversation(str(path), saved["agents"][i])[0]


def _out(sess, line):
    return str(sess.execute_line(line).get("output") or "")


# --- 1: a context size larger than the model has ---------------------------------------------


def test_an_explicit_context_size_is_held_to_the_models_limit(home, monkeypatch):
    from agentlib.sink import emit_sink_scope

    app, _sess = _new()
    monkeypatch.setattr(app, "detect_ollama_model_context", lambda m: (32768, 0))
    said = []
    with emit_sink_scope(said.append):
        app.settings.set_from_text("ollama_context_tokens", "1048576")
        assert app.context_window(None) == (32768, 32768)
        assert app.context_window(None) == (32768, 32768)
        warnings = [e["text"] for e in said if e.get("type") == "warning"]
        assert len(warnings) == 1  # said once, not on every request
        assert "ollama_context_tokens is 1048576" in warnings[0] and "32768" in warnings[0]
        # Smaller than the model has: the user's choice stands.
        app.settings.set_from_text("ollama_context_tokens", "8192")
        assert app.context_window(None) == (8192, 8192)
        # The all-backends setting is held the same way.
        app.settings.set_from_text("ollama_context_tokens", "0")
        app.settings.set_from_text("context_tokens", "999999")
        assert app.context_window(None) == (32768, 32768)
    # When the model's limit cannot be read, the setting is taken as given.
    monkeypatch.setattr(app, "detect_ollama_model_context", lambda m: (0, 0))
    assert app.context_window(None) == (999999, 999999)


# --- 8: /usage ------------------------------------------------------------------------------


def test_usage_reports_how_full_the_window_is(home, monkeypatch):
    from agentlib.session_context import session_scope

    app, sess = _new()
    monkeypatch.setattr(app, "detect_ollama_model_context", lambda m: (65536, 0))
    app.context_window(None)
    sess.messages = [{"role": "user", "content": "hi"}]
    with session_scope(sess):
        app._note_conversation_usage({"prompt_eval_count": 6000, "eval_count": 554}, sess.primary_profile)
    assert sess.context_usage_line() == "Context: 6,554 of 65,536 tokens used (10%, as the model last reported)."
    assert _out(sess, "/usage").startswith("Context: 6,554 of 65,536 tokens used")
    _out(sess, "/clear")
    assert sess.context_usage_line() == "Context: 0 of 65,536 tokens used (0%, estimated)."


# --- 7: the shell is on another computer -----------------------------------------------------


def test_file_tools_say_which_computer_while_the_shell_is_remote(home, fake_ssh):  # noqa: F811
    from agentlib.app import _repl_prompt

    _app, sess = _new()
    try:
        assert _repl_prompt(sess) == "> "
        plain = sess._session_read_file("/no/such/file.txt")
        assert plain.startswith("Read error:") and "run_command" not in plain

        assert "me@buildbox" in sess._tool_run_command("ssh me@buildbox")
        assert _repl_prompt(sess) == "[me@buildbox] > "
        missing = sess._session_read_file("/srv/app/config.yml")
        assert missing.startswith("Read error:")
        assert "The shell is connected to me@buildbox" in missing and "use run_command" in missing
        wrote = sess._session_write_file("note.txt", "hello")
        assert wrote.endswith("(This was on this computer, not on me@buildbox.)")
        assert (home / "note.txt").read_text() == "hello"
        # A read that works is the file's text and nothing else.
        assert "me@buildbox" not in sess._session_read_file("note.txt")
    finally:
        sess.shells.close_all()


# --- 6: auto_save ---------------------------------------------------------------------------


def test_auto_save_is_off_unless_asked_for_and_keeps_the_previous_run(home, monkeypatch):
    from agentlib.session import AgentSession

    def fake_line(self, line, *, emit=None):
        self.messages.append({"role": "user", "content": line})
        self.messages.append({"role": "assistant", "content": "ok: " + line})
        return {"type": "turn", "quit": False, "answer": "ok: " + line}

    app, sess = _new()
    monkeypatch.setattr(AgentSession, "_execute_line", fake_line)
    auto = pathlib.Path(SF.autosave_path())
    assert auto.name.startswith("autosave-") and auto.parent == home / ".agent_sessions"
    sess.execute_line("first")
    assert not auto.exists()  # off by default

    app.settings.set_from_text("auto_save", "on")
    (home / ".agent_sessions").mkdir(exist_ok=True)
    auto.write_text(json.dumps({"kind": SF.KIND, "version": 1, "agents": [{"name": "old", "messages": []}]}))
    sess.execute_line("second")
    saved = json.loads(auto.read_text())
    assert _messages(auto, saved, 0)[-1]["content"] == "ok: second"
    # What the last run left is kept once, not overwritten by this run's first save.
    previous = json.loads(pathlib.Path(SF.previous_path(str(auto))).read_text())
    assert previous["agents"][0]["name"] == "old"
    sess.execute_line("third")
    assert json.loads(pathlib.Path(SF.previous_path(str(auto))).read_text())["agents"][0]["name"] == "old"
    assert len(_messages(auto, json.loads(auto.read_text()), 0)) == 6


def _tui_run(body, **kw):
    pytest.importorskip("textual")
    import agent_tui

    async def run():
        app = agent_tui.AgentTuiApp(agent_specs=kw.pop("agents", ["main", "other"]), **kw)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await body(app, pilot)

    asyncio.run(run())


async def _idle(app, pilot, tries=300):
    for _ in range(tries):
        await pilot.pause(0.02)
        q = app._auto_save_queue
        if not app._busy_lanes and (q is None or q.unfinished_tasks == 0):
            return
    raise AssertionError("still busy")


def _stub_turns(monkeypatch):
    from agentlib.session import AgentSession

    real = AgentSession._execute_line

    def fake_line(self, line, *, emit=None):
        if line.startswith("/session") or line.startswith("/set"):
            return real(self, line, emit=emit)
        if line.strip() == "/quit":
            return {"type": "command", "quit": True}
        self.messages.append({"role": "user", "content": line})
        self.messages.append({"role": "assistant", "content": "ok: " + line})
        return {"type": "turn", "quit": False, "answer": "ok: " + line}

    monkeypatch.setattr(AgentSession, "_execute_line", fake_line)


def test_tui_auto_save_and_resume(home, monkeypatch):
    _stub_turns(monkeypatch)
    auto = pathlib.Path(SF.autosave_path())

    async def first_run(app, pilot):
        app._run_line(0, "hello")
        await _idle(app, pilot)
        assert not auto.exists()
        app._embed_app.settings.set_from_text("auto_save", "on")
        app._run_line(1, "work on the parser")
        await _idle(app, pilot)
        saved = json.loads(auto.read_text())
        assert [a["name"] for a in saved["agents"]] == ["main", "other"]
        assert _messages(auto, saved, 1)[-1]["content"] == "ok: work on the parser"

    _tui_run(first_run)

    async def resumed(app, pilot):
        await _idle(app, pilot)
        await pilot.pause(0.2)
        await _idle(app, pilot)
        assert app._lane_labels == ["main", "other"]
        assert app._sessions[1].messages[-1]["content"] == "ok: work on the parser"
        assert app._sessions[0].messages[-1]["content"] == "ok: hello"

    SF.reset_autosave_for_tests()
    _tui_run(resumed, agents=["main"], resume=True)

    async def nothing_to_resume(app, pilot):
        await pilot.pause(0.2)
        text = " ".join(str(getattr(l, "text", l)) for l in app._chat_logs[0].lines)
        assert "--resume: no automatic save" in text

    for f in (home / ".agent_sessions").glob("autosave-*.json"):
        f.unlink()
    SF.reset_autosave_for_tests()
    _tui_run(nothing_to_resume, agents=["main"], resume=True)


# --- 3: /quit ---------------------------------------------------------------------------------


def test_tui_quit_sent_to_an_agent_closes_only_that_agent(home, monkeypatch):
    _stub_turns(monkeypatch)
    exits = []

    async def body(app, pilot):
        monkeypatch.setattr(type(app), "exit", lambda self, *a, **k: exits.append(1))
        # Arriving from elsewhere (another agent, /send, a schedule): that agent closes.
        app._run_line(1, "/quit")
        await _idle(app, pilot)
        await pilot.pause(0.1)
        assert app._lane_labels == ["main"] and not exits
        # Typed at the prompt: the program quits.
        app._run_line(0, "/quit", typed=True)
        await _idle(app, pilot)
        assert exits == [1]

    _tui_run(body)


# --- --config -----------------------------------------------------------------------------------


def test_tui_config_flag_picks_the_settings_file(home, monkeypatch):
    pytest.importorskip("textual")
    import agent_tui

    seen = {}
    monkeypatch.setattr(agent_tui.AgentTuiApp, "run", lambda self: seen.setdefault("path", prefs.agent_prefs_path()))
    monkeypatch.setattr("agentlib.terminal_colors.query_terminal_colors", lambda: {})
    custom = home / "work.json"
    try:
        assert agent_tui.main(["--config", str(custom)]) == 0
        assert seen["path"] == str(custom)
        with pytest.raises(SystemExit):
            agent_tui.main(["--config", ""])
    finally:
        prefs.set_agent_prefs_path_override(None)


# --- a reply streamed into a pane that has never been on screen ---------------------------------


def test_tui_streaming_into_a_never_shown_pane_leaves_one_reply(home, monkeypatch):
    """A helper agent's pane: each streamed chunk used to stay behind as its own block."""
    _stub_turns(monkeypatch)

    def blocks(app, lane):
        text = "\n".join(str(getattr(l, "text", l)) for l in app._chat_logs[lane].lines)
        return text, text.count("Assistant")

    async def body(app, pilot):
        new = app._fork_new_lane("helper", [], 0, switch_to_new=False, clean=True)
        await pilot.pause()
        said = ""
        for word in "I'll search for the current officials.".split():
            said = (said + " " + word).strip()
            app._chat_write_live_block(new, said)
        app._commit_chat_live_answer(new)
        # A second reply in the same turn, then a final answer that differs from it.
        app._chat_write_live_block(new, "Draft")
        app._chat_write_live_block(new, "Draft answer")
        app._write_final_answer_block(new, "The final answer.")
        app._show_lane(new)
        await pilot.pause(0.2)
        text, count = blocks(app, new)
        assert count == 2, text
        assert "I'll search for the current officials." in text and "The final answer." in text
        assert "Draft" not in text and "I'll search\n" not in text

        # A pane that is on screen still redraws the reply in place while it streams.
        app._show_lane(0)
        await pilot.pause(0.1)
        for part in ("One", "One two", "One two three"):
            app._chat_write_live_block(0, part)
        app._commit_chat_live_answer(0)
        await pilot.pause(0.1)
        text, count = blocks(app, 0)
        assert count == 1 and "One two three" in text

    _tui_run(body, agents=["main"])


def test_automatic_saves_are_per_directory_and_not_shared_by_two_running_programs(home, monkeypatch):
    here = SF.autosave_path()
    other = home / "elsewhere"
    other.mkdir()
    SF.reset_autosave_for_tests()
    monkeypatch.chdir(other)
    assert SF.autosave_path() != here  # another project, another file

    SF.reset_autosave_for_tests()
    monkeypatch.chdir(home)
    assert SF.autosave_path() == here
    # Another program that is still running owns that file: this run takes the next name
    # and leaves it alone; --resume does not pick a session that is in use either.
    os.makedirs(os.path.dirname(here), exist_ok=True)
    with open(here, "w") as f:
        json.dump({"kind": SF.KIND, "version": 1, "pid": os.getppid(), "agents": [{"name": "main", "messages": []}]}, f)
    SF.reset_autosave_for_tests()
    mine = SF.autosave_path()
    assert mine != here and mine.endswith("-2.json")
    assert SF.latest_autosave() == ""
    # Once that program is gone, its save is the one to resume.
    with open(here, "w") as f:
        json.dump({"kind": SF.KIND, "version": 1, "pid": 999999, "agents": [{"name": "main", "messages": []}]}, f)
    assert SF.latest_autosave() == here and SF.resolve_path("autosave", str(home)) == here


def test_read_file_progress_lines_say_which_lines():
    from agentlib.tools.progress import tool_progress_message as line

    assert line("read_file", {"path": "a.py"}).endswith("path='a.py'")
    assert line("read_file", {"path": "a.py", "offset": 201}).endswith("path='a.py' from line 201")
    assert line("read_file", {"path": "a.py", "offset": 201, "limit": 200}).endswith("path='a.py' lines 201-400")
    assert line("read_file", {"path": "a.py", "limit": 50}).endswith("path='a.py' first 50 lines")
    assert line("read_file", {"path": "a.py", "offset": "-20"}).endswith("path='a.py' last 20 lines")
    assert line("read_file", {"path": "a.py", "offset": "x", "limit": 0}).endswith("path='a.py'")
