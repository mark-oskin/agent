"""/session save and /session load: a whole working session written to a file and brought back."""

import json
import os
import threading
import time

import pytest

from agentlib import scheduler as S
from agentlib import session_file as SF
from tests.test_shells import FAKE_SSH, fake_ssh  # noqa: F401  (fixture)


@pytest.fixture
def sched(monkeypatch):
    clock = {"t": 1_000_000.0}
    s = S.Scheduler(clock=lambda: clock["t"], threaded=False)
    monkeypatch.setattr(S, "SCHEDULER", s)
    return s, clock


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _new():
    from agentlib.embedding import build_embedded_session

    return build_embedded_session(verbose=0)


def _run(sess, line):
    return str(sess.execute_line(line).get("output") or "")


def test_repl_session_round_trip(home, sched):
    s, clock = sched
    work = home / "work"
    work.mkdir()
    app, a = _new()
    a.messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi there"}]
    a.repl_last_assistant_answer = "hi there"
    a.execute_line(f"/cd {work}")
    a.execute_line("/set max_agent_steps 7")
    a.enabled_toolsets = {"schedule"}
    a.enabled_tools = set(sorted(a.enabled_tools)[:3])
    a.primary_profile = a._LlmProfile(backend="hosted", base_url="https://x.example/v1", model="m1", api_key="SECRET-KEY")
    a.execute_line("/schedule every 10m check the build")
    a.execute_line("/schedule in 5m once soon")
    a.execute_line("/schedule in 2h once later")

    out = _run(a, "/session save proj")
    path = home / ".agent_sessions" / "proj.json"
    assert str(path) in out and "2 messages" in out
    text = path.read_text()
    assert "SECRET-KEY" not in text and "mcp_servers" not in text
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert "proj" in _run(a, "/session list") and "1 agent" in _run(a, "/session list")

    # A new process, 30 minutes later.
    s.cancel_session(a)
    clock["t"] += 30 * 60
    app2, b = _new()
    b.primary_profile = b._LlmProfile(backend="hosted", base_url="https://x.example/v1", model="other", api_key="KEY-IN-USE")
    out = _run(b, "/session load proj")
    assert "Loaded proj.json" in out and "main: 2 messages" in out
    assert b.messages == a.messages and b.repl_last_assistant_answer == "hi there"
    assert os.path.realpath(b.session_cwd) == os.path.realpath(work)
    assert b.enabled_toolsets == {"schedule"} and b.enabled_tools == a.enabled_tools
    assert b.primary_profile.model == "m1" and b.primary_profile.api_key == "KEY-IN-USE"
    assert app2.settings.get(("agent", "max_agent_steps")) == 7
    jobs = {j.command: j for j in s.jobs(b)}
    assert set(jobs) == {"check the build", "once later"}
    # The repeating one keeps its rhythm (every 10 minutes from when it was made): next slot.
    assert jobs["check the build"].next_run == 1_000_000.0 + 40 * 60
    assert jobs["once later"].next_run == 1_000_000.0 + 2 * 3600
    assert "their time passed while the session was closed" in out and "job2 (once soon)" in out


def test_load_reports_a_missing_or_foreign_file(home, sched):
    _app, a = _new()
    assert "no session file" in _run(a, "/session load nope")
    (home / "x.json").write_text(json.dumps({"messages": []}))
    assert "is not a session file" in _run(a, "/session load ./x.json")
    assert "Usage" in _run(a, "/session save a b")
    assert "/session save [NAME]" in _run(a, "/session")
    assert a.messages == []


def test_shells_opened_with_slash_shell_come_back_and_others_are_announced(home, sched, fake_ssh):  # noqa: F811
    (fake_ssh / "srv").mkdir()
    side = home / "side"
    side.mkdir()
    _app, a = _new()
    assert "Connected" in _run(a, "/shell ssh me@buildbox") or "buildbox" in _run(a, "/shell")
    a._tool_run_command("cd srv")
    _run(a, "/shell new scratch")
    a._tool_run_command(f"cd {side}")
    # A connection the agent made itself, by running ssh in the shell.
    _run(a, "/shell use local")
    assert "other@farm" in a._tool_run_command("ssh other@farm")
    assert a.shells.shells["other@farm"].managed is False and a.shells.shells["me@buildbox"].managed is True
    _run(a, "/session save")
    a.shells.close_all()

    _app2, b = _new()
    out = _run(b, "/session load")
    try:
        assert "reconnected to me@buildbox in" in out and "/srv" in out
        assert "not reconnected: other@farm" in out
        assert sorted(b.shells.shells) == ["me@buildbox", "scratch"]
        assert b.shells.shells["me@buildbox"].cwd.endswith("/remote_home/srv")
        assert os.path.realpath(b.shells.shells["scratch"].cwd) == os.path.realpath(side)
        assert b.shells.current == "local"  # the agent's own connection was the current one; it is gone
        told = b.messages[-1]["content"]
        assert "other@farm is closed" in told and "commands now run on this computer" in told
    finally:
        b.shells.close_all()


def test_tui_saves_and_restores_every_agent(home, sched, monkeypatch):
    pytest.importorskip("textual")
    import asyncio

    import agent_tui

    s, clock = sched

    async def in_thread(pilot, fn):
        box = []
        th = threading.Thread(target=lambda: box.append(fn()), daemon=True)
        th.start()
        for _ in range(600):
            await pilot.pause(0.02)
            if box:
                return box[0]
        raise AssertionError("timed out")

    async def run():
        app = agent_tui.AgentTuiApp(agent_specs=["main", "coder", "tester"])
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            main, coder, tester = app._sessions
            main.messages = [{"role": "user", "content": "plan it"}, {"role": "assistant", "content": "the plan"}]
            coder.messages = [{"role": "user", "content": "write code"}, {"role": "assistant", "content": "the code"}]
            coder.session_skill = None
            coder.enabled_toolsets = {"agents", "schedule"}
            S.SCHEDULER.add(coder, "run the tests", first_run=clock["t"] + 600, interval=600, name="tests")
            app._show_lane(1)
            out = await in_thread(pilot, lambda: _run(main, "/session save team"))
            assert "Saved 3 agents" in out and "coder (2 messages)" in out

            # Change everything: close one, add another, talk more.
            app._kill_lane_at(2)
            coder.messages.append({"role": "user", "content": "later talk"})
            app._fork_new_lane("extra", [], 0, switch_to_new=False, clean=True)
            await pilot.pause()
            assert app._lane_labels == ["main", "coder", "extra"]

            # Loaded from the coder's lane: that lane becomes the first saved agent.
            out = await in_thread(pilot, lambda: _run(coder, "/session load team"))
            await pilot.pause(0.1)
            assert "Loaded team.json" in out and "Closed 2 agents" in out
            assert app._lane_labels == ["main", "coder", "tester"] and app._n == 3
            got = dict(zip(app._lane_labels, app._sessions))
            assert got["main"].messages[-1]["content"] == "the plan"
            assert got["coder"].messages[-1]["content"] == "the code"
            assert got["coder"].enabled_toolsets == {"agents", "schedule"}
            assert [j.name for j in S.SCHEDULER.jobs(got["coder"])] == ["tests"]
            assert not S.SCHEDULER.jobs(got["main"])
            assert app._active_lane == 1  # the coder was in view when saved
            shown = [str(getattr(l, "text", l)) for l in app._chat_logs[1].lines]
            assert any("the code" in t for t in shown) and not any("later talk" in t for t in shown)
            assert not app._busy_lanes

    asyncio.run(run())


def test_a_model_may_save_a_session_but_not_load_one():
    from agentlib.tools.session_control import session_command_blocked_reason as blocked

    assert blocked("/session save work") is None and blocked("/session list") is None
    assert "cannot run in the middle of a reply" in blocked("/session load work")
    assert blocked("/session LOAD") is not None
