"""TUI flow for the ask_user tool: question shown, prompt unlocked, reply delivered."""

from __future__ import annotations

import asyncio
import threading

import pytest

pytest.importorskip("textual")


def test_tui_ask_user_round_trip(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    import agent_tui
    from textual.widgets import TextArea

    async def run():
        app = agent_tui.AgentTuiApp(agent_specs=["Agent 1"])
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            sess = app._sessions[0]
            # ask_user is wired for every lane session.
            assert sess._conversation_turn_deps.ask_user is not None
            app._set_lane_busy(0, True)
            pr = app.query_one("#prompt", TextArea)
            assert not pr.disabled  # a busy lane takes notes for the model

            got: list[str] = []
            th = threading.Thread(
                target=lambda: got.append(sess._conversation_turn_deps.ask_user("Which color?")),
                daemon=True,
            )
            th.start()
            for _ in range(100):
                await pilot.pause(0.02)
                if app._lane_question(0) is not None:
                    break
            assert app._lane_question(0) is not None
            assert not pr.disabled
            agent_tui._set_prompt_text(pr, "blue")
            pr.focus()
            await pilot.pause()
            app.action_submit_prompt_message()
            for _ in range(100):
                await pilot.pause(0.02)
                if got:
                    break
            assert got == ["blue"]
            assert app._lane_question(0) is None
            assert sess.steer_pending() == []  # the reply went to the question, not to the model as a note
            app._set_lane_busy(0, False)

    asyncio.run(run())
