"""The agent_* tools (``tools/agents.py``): start, message, read and stop helper agents."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import pytest

import agentlib.tools.plugins as plugins
from agentlib.session_context import current_session, session_scope
from tools import agents

TOOL_IDS = ["agent_start", "agent_fork", "agent_ask", "agent_tell", "agent_read", "agent_list", "agent_stop", "agent_end"]


@pytest.fixture(autouse=True)
def _no_host_left_behind():
    yield
    agents.set_agents_host(None)


def test_toolset_registers_one_tool_per_verb(tmp_path):
    import tools as tools_pkg

    plugins.load_plugin_toolsets(tools_dir=str(tmp_path), default_tools_dir=str(tmp_path))
    assert "agent_start" not in plugins.PLUGIN_TOOL_HANDLERS
    plugins.load_plugin_toolsets(tools_dir=None, default_tools_dir=str(Path(tools_pkg.__file__).resolve().parent))
    assert [t["id"] for t in agents.TOOLSET["tools"]] == TOOL_IDS
    for tid in TOOL_IDS:
        assert plugins.PLUGIN_TOOL_TO_TOOLSET.get(tid) == "agents"
        assert plugins.plugin_tool_is_repeatable(tid)  # asking twice is two questions
    assert "agent_send" not in plugins.PLUGIN_TOOL_HANDLERS


def test_outside_the_tui_every_tool_says_there_are_no_other_agents():
    agents.set_agents_host(None)
    for tid in TOOL_IDS:
        out = getattr(agents, tid)({"name": "x", "message": "hi"})
        assert "only in agent_tui" in out and "do the work yourself" in out


def test_the_calling_session_is_known_per_thread():
    assert current_session() is None
    a, b = object(), object()
    seen = {}
    with session_scope(a):
        t = threading.Thread(target=lambda: seen.update(other=current_session()))
        t.start()
        t.join()
        with session_scope(b):
            assert current_session() is b
        assert current_session() is a
    assert seen == {"other": None} and current_session() is None


class FakeHost:
    """Three agents: main (the caller), scout (idle) and slow (never answers in time)."""

    def __init__(self):
        self.sent = []
        self.names = ["main", "scout", "slow"]

    def agents_name_of(self, caller):
        return caller

    def agents_resolve(self, caller, name):
        if name == caller:
            return {"ok": False, "error": "self"}
        return {"ok": True, "name": name} if name in self.names else {"ok": False, "error": "unknown"}

    def agents_list(self, caller):
        return [
            {"name": n, "you": n == caller, "busy": n == "slow", "last": "The capital is Vellmar. " * 12 if n == "scout" else ""}
            for n in self.names
        ]

    def agents_start(self, caller, name, *, copy):
        if name in self.names:
            return {"ok": False, "error": f'an agent named "{name}" already exists.'}
        self.names.append(name)
        self.sent.append(("start", name, copy))
        return {"ok": True, "name": name}

    def agents_tell(self, caller, name, message):
        r = self.agents_resolve(caller, name)
        if r.get("ok"):
            self.sent.append(("tell", name, message))
            r["queued"] = name == "slow"
        return r

    def agents_ask(self, caller, name, message, timeout_s):
        self.sent.append(("ask", name, message, timeout_s))
        if name == "slow":
            return {"ok": True, "timeout": True, "name": name}
        return {"ok": True, "name": name, "answer": f"echo {message}"}

    def agents_wait(self, caller, name, timeout_s):
        r = self.agents_resolve(caller, name)
        if r.get("ok"):
            r.update(busy=name == "slow", answer="42" if name == "scout" else "")
        return r

    def agents_end(self, caller):
        return {"ok": True, "name": caller}

    def agents_stop(self, caller, name):
        r = self.agents_resolve(caller, name)
        if r.get("ok"):
            r["was_busy"] = name == "slow"
        return r


@pytest.fixture
def host():
    h = FakeHost()
    agents.set_agents_host(h)
    with session_scope("main"):
        yield h


def test_start_says_what_the_new_agent_knows(host):
    out = agents.agent_start({"name": "writer"})
    assert out.startswith('Started agent "writer".') and "knows nothing of this one" in out and "agent_ask" in out
    out = agents.agent_start({"name": "runner", "task": "go"})
    assert "Do not send the task again" in out and 'agent_read with name "runner"' in out
    out = agents.agent_fork({"name": "twin", "task": "summarise the plan"})
    assert "copy of this conversation" in out and 'agent_read with name "twin"' in out
    assert host.sent[-2:] == [("start", "twin", True), ("tell", "twin", "summarise the plan")]
    assert "already exists" in agents.agent_start({"name": "scout"})
    assert "give the new agent a name" in agents.agent_start({})


def test_ask_returns_the_answer_as_plain_text(host):
    assert agents.agent_ask({"name": "scout", "message": "ping"}) == '"scout" answered:\necho ping'
    assert host.sent[-1] == ("ask", "scout", "ping", agents.ASK_TIMEOUT_S)
    out = agents.agent_ask({"name": "slow", "message": "ping", "timeout": 5})
    assert out == '"slow" is still working after 5 seconds. agent_read with name "slow" waits for its answer.'
    # Other parameter names a model reaches for still work.
    assert "echo hello" in agents.agent_ask({"agent": "scout", "line": "hello"})
    assert "give the message" in agents.agent_ask({"name": "scout"})


def test_a_wrong_name_lists_the_agents_there_are(host):
    out = agents.agent_ask({"name": "scoot", "message": "x"})
    assert 'No agent is named "scoot". The agents are: scout, slow. agent_start starts a new one.' in out
    assert '"main" is you' in agents.agent_ask({"name": "main", "message": "x"})
    assert "No agent is named" in agents.agent_stop({"name": "nobody"})


def test_two_agents_cannot_wait_for_each_other(host):
    with agents._waiting_lock:
        agents._waiting_on["scout"] = "main"  # scout is in the middle of asking main
    out = agents.agent_ask({"name": "scout", "message": "and you?"})
    assert "is waiting for an answer from you" in out and "agent_tell" in out
    assert not any(s[0] == "ask" for s in host.sent)


def test_tell_read_list_and_stop_wording(host):
    assert "It is working on it now." in agents.agent_tell({"name": "scout", "message": "go"})
    assert "when it finishes what it is doing" in agents.agent_tell({"name": "slow", "message": "go"})
    assert agents.agent_read({"name": "scout"}) == '"scout" is done. Its latest answer:\n42'
    assert "is still working after 9 seconds" in agents.agent_read({"name": "slow", "timeout": 9})
    listing = agents.agent_list({}).splitlines()
    assert listing[0] == "main (you)" and listing[2] == "slow: working; no answer yet"
    assert listing[1].startswith('scout: idle; last answer: "The capital is Vellmar.') and listing[1].endswith('…"')
    assert agents.agent_stop({"name": "scout"}) == 'Stopped "scout".'
    assert "that work was cancelled" in agents.agent_stop({"name": "slow"})


# --- In the real TUI, with the model's turns stubbed --------------------------------------


def _tui(monkeypatch, tmp_path, body):
    pytest.importorskip("textual")
    monkeypatch.setenv("HOME", str(tmp_path))
    import agent_tui
    from agentlib.session import AgentSession

    def fake_line(self, line, *, emit=None):
        """A turn that answers with what it was asked and how much conversation it has."""
        if line.startswith("/"):
            return {"type": "command", "quit": False, "output": f"ran {line}"}
        if "slow" in line:
            for _ in range(200):
                time.sleep(0.05)
        self.messages.append({"role": "user", "content": line})
        answer = f"did: {line} (messages: {len(self.messages)})"
        self.repl_last_user_query, self.repl_last_assistant_answer = line, answer
        return {"type": "turn", "quit": False, "answer": answer}

    monkeypatch.setattr(AgentSession, "_execute_line", fake_line)

    async def run():
        app = agent_tui.AgentTuiApp(agent_specs=["main", "other"])
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            main = app._sessions[0]
            main.messages = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "ok"}]

            async def call(tool, **params):
                """Call a tool the way a turn in the main lane would: on a worker thread."""
                box = []

                def work():
                    with session_scope(main):
                        box.append(getattr(agents, tool)(params))

                th = threading.Thread(target=work, daemon=True)
                th.start()
                for _ in range(600):
                    await pilot.pause(0.02)
                    if box:
                        return box[0]
                raise AssertionError(f"{tool} did not return")

            await body(app, call, pilot)

    asyncio.run(run())


def test_tui_start_ask_read_and_stop(monkeypatch, tmp_path):
    async def body(app, call, pilot):
        assert set(TOOL_IDS) <= app._sessions[0].enabled_tools
        assert (await call("agent_list")).splitlines()[0] == "main (you)"

        out = await call("agent_start", name="scout")
        assert out.startswith('Started agent "scout".') and app._lane_labels == ["main", "other", "scout"]
        scout = app._sessions[2]
        assert scout.messages == [] and set(TOOL_IDS) <= scout.enabled_tools  # clean, same tools
        assert app._active_lane == 0  # the user's view does not jump to the helper

        assert await call("agent_ask", name="scout", message="count the files") == (
            '"scout" answered:\ndid: count the files (messages: 1)'
        )
        assert "already exists" in await call("agent_start", name="Scout")

        out = await call("agent_fork", name="twin", task="carry on")
        assert "copy of this conversation" in out
        assert await call("agent_read", name="twin") == '"twin" is done. Its latest answer:\ndid: carry on (messages: 3)'

        assert "It is working on it now." in await call("agent_tell", name="scout", message="one more")
        assert "did: one more (messages: 2)" in await call("agent_read", name="scout")
        listing = await call("agent_list")
        assert 'scout: idle; last answer: "did: one more' in listing and "other: idle; no answer yet" in listing

        assert await call("agent_stop", name="scout") == 'Stopped "scout".'
        await pilot.pause()
        assert app._lane_labels == ["main", "other", "twin"] and app._n == 3
        assert "No agent is named" in await call("agent_ask", name="scout", message="still there?")
        # Any other agent can be stopped, one the user opened included; only the caller's own cannot.
        assert '"main" is you' in await call("agent_stop", name="main")
        assert await call("agent_stop", name="other") == 'Stopped "other".'
        await pilot.pause()
        assert app._lane_labels == ["main", "twin"]
        # Slash commands go through like any other line.
        assert await call("agent_ask", name="twin", message="/skill run x y") == '"twin" answered:\nran /skill run x y'

    _tui(monkeypatch, tmp_path, body)


def test_tui_stopping_one_agent_leaves_another_agents_running_turn_intact(monkeypatch, tmp_path):
    """Closing a lane moves the last lane into its place; a turn running there must carry on."""

    async def body(app, call, pilot):
        await call("agent_start", name="a", task="slow job")
        await call("agent_start", name="b", task="slow job too")
        b = app._sessions[3]
        assert "a: working" in await call("agent_list")
        assert '"a" is still working after 1 seconds' in await call("agent_read", name="a", timeout=1)

        # "a" is at position 2 and "b", mid-turn, is last: "a" goes at once and "b" takes its place.
        assert "that work was cancelled" in await call("agent_stop", name="a")
        await pilot.pause()
        assert app._lane_labels == ["main", "other", "b"] and app._sessions[2] is b
        assert 2 in app._busy_lanes and 3 not in app._busy_lanes  # still working, at its new position
        assert '"a" has ended' in await call("agent_read", name="a", timeout=5)
        # b's turn finishes into b's own pane, and b is idle afterwards.
        b_chat = app._chat_logs[2]
        monkeypatch.setattr(time, "sleep", lambda s: None)  # let the stubbed slow turn finish now
        out = await call("agent_read", name="b", timeout=20)
        assert '"b" is done. Its latest answer:\ndid: slow job too' in out
        await pilot.pause(0.1)
        assert not app._busy_lanes and app._chat_logs[2] is b_chat
        # A hidden pane holds its writes until it is shown.
        app._show_lane(2)
        await pilot.pause(0.1)
        shown = [str(getattr(line, "text", line)) for line in b_chat.lines]
        assert any("did: slow job too" in t for t in shown), shown
        assert not any("did: slow job too" in str(getattr(l, "text", l)) for lg in app._chat_logs[:2] for l in lg.lines)
        app._show_lane(0)
        # A new agent after all that: no clash with ids of panes that moved.
        assert "Started" in await call("agent_start", name="c")
        assert app._lane_labels == ["main", "other", "b", "c"]
        await call("agent_stop", name="b")
        await call("agent_stop", name="c")
        await pilot.pause()
        assert app._lane_labels == ["main", "other"] and not app._lane_worker_threads

    _tui(monkeypatch, tmp_path, body)


def test_tui_kill_on_a_working_agent_stops_its_turn(monkeypatch, tmp_path):
    async def body(app, call, pilot):
        await call("agent_start", name="a", task="slow job")
        await pilot.pause(0.1)
        assert 2 in app._busy_lanes
        app._kill_lane_at(2)  # what /kill does
        for _ in range(200):
            await pilot.pause(0.02)
            if not app._lane_worker_threads:
                break
        assert app._lane_labels == ["main", "other"] and not app._busy_lanes and not app._lane_worker_threads

    _tui(monkeypatch, tmp_path, body)


def test_tui_an_agent_can_end_itself_and_its_answer_stays_readable(monkeypatch, tmp_path):
    async def body(app, call, pilot):
        await call("agent_start", name="scout")
        scout = app._sessions[2]

        def scout_turn():
            # What a turn in scout's lane does: call agent_end, then give its final answer.
            with session_scope(scout):
                out = agents.agent_end({})
            scout.repl_last_assistant_answer = "final: 42"
            return out

        app._set_lane_busy(2, True)
        box = []
        th = threading.Thread(target=lambda: box.append(scout_turn()), daemon=True)
        th.start()
        for _ in range(200):
            await pilot.pause(0.02)
            if box:
                break
        assert box[0].startswith('This agent ("scout") closes as soon as this reply is finished.')
        assert app._n == 3 and "scout:" not in await call("agent_list")  # still there, no longer listed
        app._set_lane_busy(2, False)  # the reply is finished
        for _ in range(200):
            await pilot.pause(0.02)
            if app._n == 2:
                break
        assert app._lane_labels == ["main", "other"]
        assert await call("agent_read", name="scout") == '"scout" has ended. Its final answer:\nfinal: 42'
        assert "No agent is named" in await call("agent_ask", name="scout", message="hello?")
        # A new agent may take the name, and the old answer no longer answers for it.
        await call("agent_start", name="scout")
        assert "has not answered anything yet" in await call("agent_read", name="scout")

    _tui(monkeypatch, tmp_path, body)


def test_tui_an_agent_the_user_opened_cannot_end_itself(monkeypatch, tmp_path):
    async def body(app, call, pilot):
        # Two agents are open, and no agent started the one calling: only the user closes it.
        assert "no agent started you" in await call("agent_end")
        await pilot.pause()
        assert app._lane_labels == ["main", "other"] and not app._stopping

    _tui(monkeypatch, tmp_path, body)


def test_tui_the_only_agent_cannot_end_itself(monkeypatch, tmp_path):
    async def body(app, call, pilot):
        await call("agent_stop", name="other")
        await pilot.pause()
        assert "you are the only agent" in await call("agent_end")
        assert app._lane_labels == ["main"]

    _tui(monkeypatch, tmp_path, body)


def test_tui_limits_the_number_of_agents(monkeypatch, tmp_path):
    async def body(app, call, pilot):
        assert type(app).MAX_AGENTS == 1024
        monkeypatch.setattr(type(app), "MAX_AGENTS", 3)
        assert "Started" in await call("agent_start", name="one")
        out = await call("agent_start", name="two")
        assert "3 agents are open already" in out and "agent_stop" in out

    _tui(monkeypatch, tmp_path, body)
