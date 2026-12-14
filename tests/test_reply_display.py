"""How replies are laid out: one block per model generation, on a terminal and in the TUI."""

from __future__ import annotations

import asyncio

import pytest

from agentlib.sink import (
    emit_sink_scope,
    print_turn_final_answer,
    reset_cli_answer_display,
    sink_emit,
)


def _partial(text: str) -> dict:
    return {"type": "answer", "text": text, "partial": True, "end": ""}


# A reply, a tool call, then the reply that answers the question.
_TOOL_TURN = [
    _partial("Let me"),
    _partial("Let me check the files.\n\n"),
    {"type": "answer_commit"},
    {"type": "output", "text": "[*] Executing tool: list_directory with {'path': '.'}"},
    _partial("There are"),
    _partial("There are 3 files."),
    {"type": "gen_rate", "tok_per_sec": 40.0},
    {"type": "answer_commit"},
    {"type": "final_answer", "text": "There are 3 files."},
]


def test_cli_replies_around_a_tool_call_stay_on_their_own_lines(capsys):
    reset_cli_answer_display()
    for ev in _TOOL_TURN:
        sink_emit(ev)
    assert capsys.readouterr().out == (
        "Let me check the files.\n"
        "[*] Executing tool: list_directory with {'path': '.'}\n"
        "There are 3 files.\n"
    )


def test_cli_streamed_answer_is_not_printed_twice(capsys):
    reset_cli_answer_display()
    sink_emit(_partial("hello"))
    sink_emit(_partial("hello world"))
    print_turn_final_answer("hello world")
    assert capsys.readouterr().out == "hello world\n"


def test_cli_final_answer_printed_when_it_differs_from_the_stream(capsys):
    reset_cli_answer_display()
    sink_emit(_partial("helo"))
    sink_emit({"type": "answer_commit"})
    print_turn_final_answer("hello")
    assert capsys.readouterr().out == "helo\nhello\n"


def test_cli_final_only_when_nothing_was_streamed(capsys):
    reset_cli_answer_display()
    print_turn_final_answer("hello")
    assert capsys.readouterr().out == "hello\n"


def test_cli_restarted_reply_begins_a_new_line(capsys):
    reset_cli_answer_display()
    sink_emit(_partial("Email one"))
    sink_emit({"type": "answer_reset"})
    sink_emit(_partial("Email two"))
    print_turn_final_answer("Email two")
    assert capsys.readouterr().out == "Email one\nEmail two\n"


def test_cli_thinking_goes_to_stderr_with_markers(capsys):
    reset_cli_answer_display()
    sink_emit({"type": "thinking", "text": "Two plus ", "partial": True, "end": ""})
    sink_emit({"type": "thinking", "text": "two.", "partial": True, "end": ""})
    sink_emit({"type": "thinking_done"})
    sink_emit(_partial("4"))
    print_turn_final_answer("4")
    cap = capsys.readouterr()
    assert cap.out == "4\n"
    assert cap.err == "[Thinking]\nTwo plus two.\n[Done thinking]\n"


def test_emit_sink_forwards_final_answer_event():
    seen: list[dict] = []
    with emit_sink_scope(lambda ev: seen.append(dict(ev))):
        print_turn_final_answer("done")
        sink_emit({"type": "answer_commit"})
        sink_emit({"type": "thinking_done"})
    assert seen == [
        {"type": "final_answer", "text": "done"},
        {"type": "answer_commit"},
        {"type": "thinking_done"},
    ]


# --- TUI ---------------------------------------------------------------------------------


def _tui_chat_lines(monkeypatch, tmp_path, events) -> list[str]:
    pytest.importorskip("textual")
    monkeypatch.setenv("HOME", str(tmp_path))
    import agent_tui

    out: list[str] = []

    async def run():
        app = agent_tui.AgentTuiApp(agent_specs=["Agent 1"])
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            app._prepare_turn_ui(0, "how many files?")
            for ev in events:
                app._dispatch_emit(0, dict(ev))
            await pilot.pause()
            lines = [ln.text.rstrip() for ln in app._chat_logs[0].lines]
            out.extend(lines[lines.index("You") :])

    asyncio.run(run())
    return out


def test_tui_tool_call_between_replies_keeps_each_block(monkeypatch, tmp_path):
    assert _tui_chat_lines(monkeypatch, tmp_path, _TOOL_TURN) == [
        "You",
        "how many files?",
        "",
        "Assistant",
        "Let me check the files.",
        "",
        "[*] Executing tool: list_directory with {'path': '.'}",
        "",
        "Assistant",
        "There are 3 files.",
        "",
    ]


def test_tui_final_answer_replaces_a_differing_streamed_reply(monkeypatch, tmp_path):
    events = [_partial("helo"), {"type": "answer_commit"}, {"type": "final_answer", "text": "hello"}]
    assert _tui_chat_lines(monkeypatch, tmp_path, events) == [
        "You",
        "how many files?",
        "",
        "Assistant",
        "hello",
        "",
    ]


def test_tui_final_answer_after_other_output_is_a_new_block(monkeypatch, tmp_path):
    events = [
        _partial("Checking."),
        {"type": "answer_commit"},
        {"type": "warning", "text": "something odd"},
        {"type": "final_answer", "text": "Done."},
    ]
    assert _tui_chat_lines(monkeypatch, tmp_path, events) == [
        "You",
        "how many files?",
        "",
        "Assistant",
        "Checking.",
        "",
        "something odd",
        "",
        "Assistant",
        "Done.",
        "",
    ]


def test_tui_restarted_reply_is_removed(monkeypatch, tmp_path):
    events = [
        _partial("Email one"),
        {"type": "answer_reset"},
        _partial("Email two"),
        {"type": "answer_commit"},
        {"type": "final_answer", "text": "Email two"},
    ]
    assert _tui_chat_lines(monkeypatch, tmp_path, events) == [
        "You",
        "how many files?",
        "",
        "Assistant",
        "Email two",
        "",
    ]


# --- Options -----------------------------------------------------------------------------


def test_display_options_default_on_and_unknown_prefs_names_are_reported():
    from agentlib.settings import AgentSettings

    st = AgentSettings.defaults()
    assert st.get_bool(("agent", "streaming")) is True
    assert st.get_bool(("agent", "show_thinking")) is True
    unknown = st.apply_prefs({"agent": {"streaming": False, "stream_thinking": False, "show_draft": True}})
    assert st.get_bool(("agent", "streaming"), True) is False
    assert unknown == ["agent.stream_thinking", "agent.show_draft"]
    assert "show_draft" not in st.as_groups_dict()["agent"]


def test_tui_thinking_panel_can_stay_open(monkeypatch, tmp_path):
    pytest.importorskip("textual")
    monkeypatch.setenv("HOME", str(tmp_path))
    import agent_tui

    think = {"type": "thinking", "text": "Two plus two.", "partial": True, "end": ""}
    seen: dict = {}

    async def run():
        app = agent_tui.AgentTuiApp(agent_specs=["Agent 1"])
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            lane, log = app._lane_verticals[0], app._thinking_logs[0]

            def shown():
                return "thinking_open" in lane.classes, " ".join(ln.text for ln in log.lines).strip()

            def turn():
                app._prepare_turn_ui(0, "what is 2+2?")
                for ev in (think, {"type": "thinking_done"}, {"type": "final_answer", "text": "4"}):
                    app._dispatch_emit(0, dict(ev))

            # The default: open only while the model reasons.
            seen["closed at start"] = shown()
            app._prepare_turn_ui(0, "what is 2+2?")
            app._dispatch_emit(0, dict(think))
            await pilot.pause()  # the panel has just appeared; its text is drawn once it has a size
            seen["open while reasoning"] = shown()
            app._dispatch_emit(0, {"type": "final_answer", "text": "4"})
            seen["closed after the answer"] = shown()

            app._sessions[0].execute_line("/set thinking_panel always")
            app._apply_thinking_pin()
            seen["open with nothing in it"] = shown()
            turn()
            await pilot.pause()
            seen["keeps the reasoning after the answer"] = shown()
            app._prepare_turn_ui(0, "and 3+3?")
            seen["emptied by the next question"] = shown()

            app._sessions[0].execute_line("/set thinking_panel auto")
            app._apply_thinking_pin()
            seen["closed again"] = shown()

            # Ctrl+T sets both settings: shown and kept open, or put away.
            st = app._embed_app.settings
            await pilot.press("ctrl+t")
            seen["ctrl+t shows"] = (shown()[0], st.get_str(("agent", "thinking_panel")), st.get_bool(("agent", "show_thinking")))
            await pilot.press("ctrl+t")
            seen["ctrl+t hides"] = (shown()[0], st.get_str(("agent", "thinking_panel")), st.get_bool(("agent", "show_thinking")))

    asyncio.run(run())
    assert seen == {
        "closed at start": (False, ""),
        "open while reasoning": (True, "Two plus two."),
        "closed after the answer": (False, ""),
        "open with nothing in it": (True, ""),
        "keeps the reasoning after the answer": (True, "Two plus two."),
        "emptied by the next question": (True, ""),
        "closed again": (False, ""),
        "ctrl+t shows": (True, "always", True),
        "ctrl+t hides": (False, "auto", False),
    }
