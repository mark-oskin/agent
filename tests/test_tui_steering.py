"""In the TUI: what is typed while the agent works."""

from __future__ import annotations

import asyncio
import threading

import pytest


def test_typing_while_the_agent_works(monkeypatch, tmp_path):
    pytest.importorskip("textual")
    monkeypatch.setenv("HOME", str(tmp_path))
    import agent_tui
    from agentlib.session import AgentSession
    from textual.widgets import TextArea

    release = threading.Event()
    ran = []

    def fake_line(self, line, *, emit=None):
        ran.append(line)
        if line == "long job":
            release.wait(10)
        if line.startswith("/"):
            return {"type": "command", "quit": False, "output": f"ran {line}"}
        return {"type": "turn", "quit": False, "answer": f"did: {line}"}

    monkeypatch.setattr(AgentSession, "_execute_line", fake_line)

    async def run():
        app = agent_tui.AgentTuiApp(agent_specs=["main"])
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            sess = app._sessions[0]
            pr = app.query_one("#prompt", TextArea)

            async def type_and(key, text):
                agent_tui._set_prompt_text(pr, text)
                pr.focus()
                await pilot.pause()
                await pilot.press(key)
                await pilot.pause()

            await type_and("enter", "long job")
            assert 0 in app._busy_lanes and not pr.disabled

            # Enter: a note for the model's next step. Esc takes it back into the prompt.
            await type_and("enter", "use tabs")
            assert sess.steer_pending() == ["use tabs"] and not sess.steer_wants_restart() and pr.text == ""
            await pilot.press("escape")
            await pilot.pause()
            assert sess.steer_pending() == [] and pr.text == "use tabs"

            # Ctrl+R: the note is to be read now. With nothing typed, the waiting one is.
            await type_and("ctrl+r", "use tabs")
            assert sess.steer_pending() == ["use tabs"] and sess.steer_wants_restart() and pr.text == ""
            sess.take_steer_notes()
            await type_and("enter", "and spaces")
            assert not sess.steer_wants_restart()
            await type_and("ctrl+r", "")
            assert sess.steer_wants_restart() and sess.steer_pending() == ["and spaces"]

            # Ctrl+N, and any command: kept for when the request is finished.
            await type_and("ctrl+n", "next task")
            await type_and("enter", "/show")
            assert sess.steer_pending() == ["and spaces"]
            assert [str(x) for x in app._lane_turn_queues[0]] == ["next task", "/show"]
            assert ran == ["long job"]

            # The request ends without another step: the note is asked next, ahead of the rest.
            release.set()
            for _ in range(300):
                await pilot.pause(0.02)
                if len(ran) == 4 and 0 not in app._busy_lanes:
                    break
            assert ran == ["long job", "and spaces", "next task", "/show"]
            assert sess.steer_pending() == [] and 0 not in app._lane_turn_queues

            # Idle: all three keys just send.
            await type_and("ctrl+n", "one")
            for _ in range(100):
                await pilot.pause(0.02)
                if 0 not in app._busy_lanes:
                    break
            await type_and("ctrl+r", "two")
            for _ in range(100):
                await pilot.pause(0.02)
                if 0 not in app._busy_lanes:
                    break
            assert ran[-2:] == ["one", "two"]

    asyncio.run(run())
