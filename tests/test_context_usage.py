"""How full the context window is: measured from the model's last reply, shown in the TUI top bar."""

import asyncio

import pytest

from agentlib.session_context import session_scope


def _session(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    from agentlib.embedding import build_embedded_session

    app, sess = build_embedded_session(verbose=0)
    monkeypatch.setattr(app, "detect_ollama_model_context", lambda m: (65536, 0))
    return app, sess


def test_usage_is_an_estimate_until_the_model_reports_and_again_after_clear(monkeypatch, tmp_path):
    app, sess = _session(monkeypatch, tmp_path)
    assert sess.context_usage() == (0, None, False)  # nothing known without asking Ollama
    app.settings.set_from_text("ollama_context_tokens", "16000")
    assert sess.context_usage() == (0, 16000, False)

    sess.messages = [{"role": "user", "content": "x" * 3200}]
    used, window, measured = sess.context_usage()
    assert 900 < used < 1200 and window == 16000 and measured is False

    # A reply arrives during a line: the model's own count is used from then on.
    with session_scope(sess):
        app._note_conversation_usage({"prompt_eval_count": 5000, "eval_count": 250}, sess.primary_profile)
        assert sess.context_usage() == (5250, 16000, True)
    sess.messages.append({"role": "assistant", "content": "ok"})
    monkeypatch.setattr(type(sess), "_execute_line", lambda self, line, emit=None: {"type": "command", "quit": False})
    sess.execute_line("/noop")  # the line ends: the measurement is tied to these two messages
    assert sess.context_usage() == (5250, 16000, True)

    # A summary or routing call is not the conversation.
    app._set_last_ollama_usage({"prompt_eval_count": 9, "eval_count": 1})
    assert sess.context_usage()[0] == 5250

    sess.messages.clear()  # /clear, /compact, a loaded context: shorter than what was measured
    assert sess.context_usage() == (0, 16000, False)


def test_the_tui_top_bar_shows_used_and_window(monkeypatch, tmp_path):
    pytest.importorskip("textual")
    monkeypatch.setenv("HOME", str(tmp_path))
    import agent_tui

    assert [agent_tui.AgentTuiApp._short_tokens(n) for n in (0, 950, 12400, 262144, 1048576)] == [
        "0", "950", "12.4k", "262k", "1.05M",
    ]  # fmt: skip

    async def run():
        app = agent_tui.AgentTuiApp(agent_specs=["main", "other"])
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            main, other = app._sessions
            for sess in (main, other):
                sess._host_app.settings.set_from_text("ollama_context_tokens", "32768")
            app._refresh_header_gen_rate()
            assert app.sub_title == "context ~0 / 32.8k (0%)"

            with session_scope(main):
                main._host_app._note_conversation_usage({"prompt_eval_count": 12000, "eval_count": 400}, main.primary_profile)
            app._refresh_header_gen_rate()
            assert app.sub_title == "context 12.4k / 32.8k (38%)"

            # Each agent has its own conversation, so its own figure.
            app._show_lane(1)
            assert app.sub_title == "context ~0 / 32.8k (0%)"
            app._show_lane(0)
            assert app.sub_title == "context 12.4k / 32.8k (38%)"

    asyncio.run(run())
