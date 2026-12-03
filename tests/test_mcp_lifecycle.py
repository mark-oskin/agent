"""AgentApp MCP lifecycle: one shared cluster, reconnect only when prefs change."""

from __future__ import annotations

import pytest

from agentlib.mcp import cluster as cluster_mod
from agentlib.tools import mcp_registry
from tests.harness import build_test_app


class _FakeCluster:
    built: list["_FakeCluster"] = []

    def __init__(self, servers):
        self.servers = servers
        self.closed = False
        self.tool_index = {f"mcp_{s['name']}_ping": (s["name"], "ping") for s in servers}
        self.prompt_docs = {k: k for k in self.tool_index}
        self.input_schemas = {}
        self.connect_errors: list[str] = []
        _FakeCluster.built.append(self)

    def disconnect_all(self):
        self.closed = True

    def invoke_composite(self, tool_id, params):
        return f"called {tool_id}"


@pytest.fixture
def app(monkeypatch):
    _FakeCluster.built = []
    monkeypatch.setattr(
        cluster_mod.McpCluster,
        "build_from_settings",
        staticmethod(lambda settings: _FakeCluster(settings.get(("agent", "mcp_servers")) or [])),
    )
    a = build_test_app(monkeypatch)
    a.settings.set(("agent", "mcp_enabled"), True)
    a.settings.set(("agent", "mcp_servers"), [{"name": "one", "command": "x"}])
    yield a
    a.shutdown_mcp()
    mcp_registry.clear()


def test_ensure_mcp_connects_once(app):
    assert app.ensure_mcp() is True
    assert app.ensure_mcp() is True
    assert len(_FakeCluster.built) == 1
    assert mcp_registry.all_ids() == frozenset({"mcp_one_ping"})
    assert app.call_mcp_tool("mcp_one_ping", {}) == "called mcp_one_ping"


def test_new_sessions_do_not_restart_servers(app):
    from agentlib.embedding import build_embedded_session, fork_embedded_session

    _, parent = build_embedded_session(app=app)
    child = fork_embedded_session(parent, app=app)
    assert len(_FakeCluster.built) == 1
    assert not _FakeCluster.built[0].closed
    assert "mcp_one_ping" in parent.enabled_tools
    assert "mcp_one_ping" in child.enabled_tools


def test_ensure_mcp_reconnects_when_prefs_change(app):
    app.ensure_mcp()
    app.settings.set(("agent", "mcp_servers"), [{"name": "two", "command": "y"}])
    app.ensure_mcp()
    first, second = _FakeCluster.built
    assert first.closed and not second.closed
    assert mcp_registry.all_ids() == frozenset({"mcp_two_ping"})


def test_sync_mcp_forces_reconnect_and_disable_tears_down(app):
    app.ensure_mcp()
    assert app.sync_mcp() is True
    assert len(_FakeCluster.built) == 2 and _FakeCluster.built[0].closed

    app.settings.set(("agent", "mcp_enabled"), False)
    assert app.ensure_mcp() is False
    assert _FakeCluster.built[1].closed
    assert mcp_registry.all_ids() == frozenset()
    assert "not initialized" in app.call_mcp_tool("mcp_one_ping", {})


def test_superseded_resync_is_dropped(app):
    stale = app._mcp_next_ticket()
    app._mcp_next_ticket()
    app._mcp_apply(stale)
    assert _FakeCluster.built == []


def test_embedded_session_starts_with_the_default_skill(app):
    """Embedded/TUI sessions use the same default skill as the stdin REPL."""
    from agentlib import prompts
    from agentlib.embedding import build_embedded_session

    _, sess = build_embedded_session(app=app)
    assert sess.skill_in_use() == "coding"
    assert sess.session_system_prompt is None and sess._system_prompt_explicit is False
    assert sess.system_prompt_for_turn() == (
        prompts.DEFAULT_PROMPT_PLACEHOLDER + "\n\n" + sess.skills_map["coding"]["prompt"]
    )
def test_sessions_follow_discovered_tools_across_reconnects(app):
    from agentlib.embedding import build_embedded_session

    _, sess = build_embedded_session(app=app)
    _, opted_out = build_embedded_session(app=app)
    opted_out.mcp_session_disable_tools()
    assert "mcp_one_ping" in sess.enabled_tools

    # Server replaced: the old id disappears everywhere, the new one is seeded (not for opt-outs).
    app.settings.set(("agent", "mcp_servers"), [{"name": "two", "command": "y"}])
    app.sync_mcp()
    assert "mcp_one_ping" not in sess.enabled_tools
    assert "mcp_two_ping" in sess.enabled_tools
    assert not any(t.startswith("mcp_") for t in opted_out.enabled_tools)

    # A tool the user switched off individually stays off after a plain reconnect.
    sess.enabled_tools.discard("mcp_two_ping")
    app.sync_mcp()
    assert "mcp_two_ping" not in sess.enabled_tools

    app.settings.set(("agent", "mcp_enabled"), False)
    app.sync_mcp()
    assert not any(t.startswith("mcp_") for t in sess.enabled_tools)
    assert "read_file" in sess.enabled_tools


def test_mcp_notifier_receives_status_lines_instead_of_stderr(app, capsys):
    seen: list[str] = []
    app.set_mcp_notifier(seen.append)
    app._mcp_apply(app._mcp_next_ticket(), announce=True)
    assert seen == ["[mcp] Background reconnect complete. 1 MCP tool(s) available."]
    assert capsys.readouterr().err == ""

    app.set_mcp_notifier(None)
    app._mcp_apply(app._mcp_next_ticket(), announce=True)
    assert "[mcp] Background reconnect complete." in capsys.readouterr().err


def test_tui_shows_mcp_notices_in_transcript(app, monkeypatch):
    import asyncio

    pytest.importorskip("textual")
    import agentlib.embedding as embedding
    from agent_tui import AgentTuiApp

    real_build = embedding.build_embedded_session
    monkeypatch.setattr(
        "agentlib.build_embedded_session",
        lambda **kw: real_build(**{**kw, "app": app}),
    )

    async def run():
        async with AgentTuiApp(verbose=0, agent_specs=["A"]).run_test(size=(80, 24)) as pilot:
            tui = pilot.app
            assert app._mcp_notify == tui._mcp_notice
            app.schedule_mcp_resync()
            for _ in range(50):
                await pilot.pause(0.02)
                if any("Background reconnect complete" in ln for ln in tui._chat_logs[0]._plain_lines):
                    break
            assert any(
                "[mcp] Background reconnect complete" in ln for ln in tui._chat_logs[0]._plain_lines
            )

    asyncio.run(run())
