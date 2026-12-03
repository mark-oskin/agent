"""Live assistant answer streaming during LLM generation."""

from __future__ import annotations

import json

from agentlib.llm import streaming as llm_streaming
from agentlib.llm.streaming import merge_stream_content


def test_merge_stream_content_replaces_fresh_json_object():
    first = '{"action":"answer","answer":"partial list'
    restart = '{"action":"answer","answer":"Here are emails"}'
    assert llm_streaming.merge_stream_content(first, restart) == restart
    assert llm_streaming._stream_content_is_fresh_json_object(first, restart)


def test_merge_stream_content_keeps_cumulative_prefix():
    partial = '{"action":"answer","answer":"4'
    full = '{"action":"answer","answer":"4"}'
    assert llm_streaming.merge_stream_content(partial, full) == full
    assert not llm_streaming._stream_content_is_fresh_json_object(partial, full)


def test_stream_restart_does_not_bleed_glued_json_into_draft(monkeypatch):
    """Second JSON object glued onto the first must not appear inside the streamed answer text."""
    emitted: list[dict] = []

    def cap(ev: dict) -> None:
        emitted.append(dict(ev))

    monkeypatch.setattr(llm_streaming, "sink_emit", cap)
    llm_streaming.reset_assistant_answer_streamed()

    part1 = '{"action":"answer","answer":"Email one'
    part2 = '"}'
    restart = '{"action":"answer","answer":"Email two"}'
    lines = [
        json.dumps({"message": {"content": part1}, "done": False}),
        json.dumps({"message": {"content": part2}, "done": False}),
        json.dumps({"message": {"content": restart}, "done": True}),
    ]
    llm_streaming.merge_stream_message_chunks(
        iter(lines),
        stream_user_visible=True,
        show_thinking_enabled=lambda: False,
    )
    answer_text = ""
    for e in emitted:
        if e.get("type") == "answer_reset":
            answer_text = ""
        elif e.get("type") == "answer":
            answer_text = e.get("text", "")
    assert answer_text == "Email two"
    assert '"action"' not in answer_text
    assert any(e.get("type") == "answer_reset" for e in emitted)


def test_stream_answer_rewrite_resets_draft(monkeypatch):
    """When the in-flight answer text is rewritten, the display must not keep stale prefixes."""
    emitted: list[dict] = []

    def cap(ev: dict) -> None:
        emitted.append(dict(ev))

    monkeypatch.setattr(llm_streaming, "sink_emit", cap)
    llm_streaming.reset_assistant_answer_streamed()

    lines = [
        json.dumps(
            {
                "message": {
                    "content": '{"action":"answer","answer":": noreply@cs.w"}',
                },
                "done": False,
            }
        ),
        json.dumps(
            {
                "message": {
                    "content": '{"action":"answer","answer":"Here are your emails"}',
                },
                "done": True,
            }
        ),
    ]
    llm_streaming.merge_stream_message_chunks(
        iter(lines),
        stream_user_visible=True,
        show_thinking_enabled=lambda: False,
    )
    answer_events = [e for e in emitted if e.get("type") == "answer"]
    assert answer_events
    assert answer_events[-1]["text"] == "Here are your emails"
    assert any(e.get("type") == "answer_reset" for e in emitted)
    assert ": noreply" not in answer_events[-1]["text"]


def test_merge_stream_content_cumulative_only():
    assert merge_stream_content("2 + 2 = ", "2 + 2 = 4") == "2 + 2 = 4"
    assert merge_stream_content("2 + 2 = 4", "2 + 2 = 4") == "2 + 2 = 4"
    # A chunk that happens to match the start of the buffer is new text, never a duplicate.
    assert merge_stream_content("Hello", "Hel") == "HelloHel"
    assert merge_stream_content("- one\n", "- ") == "- one\n- "
    # Must not drop JSON substrings that repeat inside partial tool-call bodies.
    acc = '{"action":"tool_call","tool":"search_web"'
    chunk = "tool_call"
    assert merge_stream_content(acc, chunk) == acc + chunk


def test_merge_stream_emits_partial_answer_events(monkeypatch):
    emitted: list[dict] = []

    def cap(ev: dict) -> None:
        emitted.append(dict(ev))

    monkeypatch.setattr(llm_streaming, "sink_emit", cap)
    llm_streaming.reset_assistant_answer_streamed()

    lines = [
        json.dumps(
            {
                "message": {"content": '{"action":"answer","answer":"Hel'},
                "done": False,
            }
        ),
        json.dumps(
            {
                "message": {"content": 'lo"}'},
                "done": True,
            }
        ),
    ]
    msg, _, streamed = llm_streaming.merge_stream_message_chunks(
        iter(lines),
        stream_user_visible=True,
        show_thinking_enabled=lambda: False,
    )
    assert msg["content"] == '{"action":"answer","answer":"Hello"}'
    assert streamed is True
    answer_events = [e for e in emitted if e.get("type") == "answer"]
    assert answer_events
    assert all(e.get("partial") for e in answer_events)
    assert answer_events[-1]["text"] == "Hello"
    assert llm_streaming.assistant_answer_was_streamed()


def test_merge_stream_plain_text_answer_events(monkeypatch):
    """Native-mode plain text answers should stream like the JSON answer field."""
    emitted: list[dict] = []

    def cap(ev: dict) -> None:
        emitted.append(dict(ev))

    monkeypatch.setattr(llm_streaming, "sink_emit", cap)
    llm_streaming.reset_assistant_answer_streamed()

    lines = [
        json.dumps({"message": {"content": "The president is "}, "done": False}),
        json.dumps({"message": {"content": "Joe Biden."}, "done": True}),
    ]
    msg, _, streamed = llm_streaming.merge_stream_message_chunks(
        iter(lines),
        stream_user_visible=True,
        show_thinking_enabled=lambda: False,
    )
    assert msg["content"] == "The president is Joe Biden."
    assert streamed is True
    answer_events = [e for e in emitted if e.get("type") == "answer"]
    assert answer_events
    assert answer_events[-1]["text"] == "The president is Joe Biden."
    assert llm_streaming.assistant_answer_was_streamed()


def test_merge_stream_bare_tool_json_does_not_draft_stream(monkeypatch):
    emitted: list[dict] = []

    def cap(ev: dict) -> None:
        emitted.append(dict(ev))

    monkeypatch.setattr(llm_streaming, "sink_emit", cap)
    llm_streaming.reset_assistant_answer_streamed()

    lines = [
        json.dumps(
            {
                "message": {"content": '{"query": "Seattle Mariners schedule"}'},
                "done": True,
            }
        ),
    ]
    llm_streaming.merge_stream_message_chunks(
        iter(lines),
        stream_user_visible=True,
        show_thinking_enabled=lambda: False,
    )
    assert not any(e.get("type") == "answer" for e in emitted)


def test_merge_stream_tool_call_buffers_no_answer_stream(monkeypatch):
    emitted: list[dict] = []

    def cap(ev: dict) -> None:
        emitted.append(dict(ev))

    monkeypatch.setattr(llm_streaming, "sink_emit", cap)
    llm_streaming.reset_assistant_answer_streamed()

    lines = [
        json.dumps(
            {
                "message": {
                    "content": '{"action":"tool_call","tool":"search_web","parameters":{"query":"x"}}'
                },
                "done": True,
            }
        ),
    ]
    llm_streaming.merge_stream_message_chunks(
        iter(lines),
        stream_user_visible=True,
        show_thinking_enabled=lambda: False,
    )
    assert not any(e.get("type") == "answer" for e in emitted)
    assert not any(e.get("type") == "progress" for e in emitted)


def test_merge_stream_cumulative_chunks_do_not_double_answer(monkeypatch):
    """Backends that resend full cumulative JSON must not duplicate answer text."""
    emitted: list[dict] = []

    def cap(ev: dict) -> None:
        emitted.append(dict(ev))

    monkeypatch.setattr(llm_streaming, "sink_emit", cap)
    llm_streaming.reset_assistant_answer_streamed()

    partial = '{"action":"answer","answer":"4'
    full = '{"action":"answer","answer":"4"}'
    lines = [
        json.dumps({"message": {"content": partial}, "done": False}),
        json.dumps({"message": {"content": full}, "done": False}),
        json.dumps({"message": {"content": full}, "done": True}),
    ]
    msg, _, streamed = llm_streaming.merge_stream_message_chunks(
        iter(lines),
        stream_user_visible=True,
        show_thinking_enabled=lambda: False,
    )
    assert msg["content"] == full
    assert streamed is True
    answer_events = [e for e in emitted if e.get("type") == "answer"]
    assert answer_events[-1]["text"] == "4"


def test_merge_hosted_stream_accumulates_answer(monkeypatch):
    emitted: list[dict] = []

    def cap(ev: dict) -> None:
        emitted.append(dict(ev))

    monkeypatch.setattr(llm_streaming, "sink_emit", cap)
    llm_streaming.reset_assistant_answer_streamed()

    content = '{"action":"answer","answer":"Hi"}'
    sse = []
    for ch in content:
        sse.append(
            {
                "choices": [
                    {"delta": {"content": ch}, "finish_reason": None},
                ]
            }
        )
    sse.append({"_sse_done": True})
    msg, usage, streamed = llm_streaming.merge_hosted_stream_chunks(
        iter(sse),
        stream_user_visible=True,
        show_thinking_enabled=lambda: False,
    )
    assert msg["content"] == content
    assert usage is None
    assert streamed is True
    answer_events = [e for e in emitted if e.get("type") == "answer"]
    assert answer_events[-1]["text"] == "Hi"


def test_token_stream_with_nested_object_is_not_corrupted():
    """Regression: the token ``{"`` of a nested object was dropped as a 'prefix' of the buffer."""
    tokens = ['{"', "action", '":"', "tool", "_call", '","', "tool", '":"', "list", "_add", '","',
              "parameters", '":', ' {"', "listname", '":"', "fruit", '","', "data", '":"', "apple", '"}}']
    for variant in (tokens, [t.strip() if t == ' {"' else t for t in tokens]):
        acc = ""
        for t in variant:
            acc = merge_stream_content(acc, t)
        assert acc == "".join(variant)
        import json

        assert json.loads(acc)["parameters"] == {"listname": "fruit", "data": "apple"}


def test_plain_text_stream_keeps_repeated_tokens():
    acc = ""
    for t in ["I", " think", " ", "I", " am", "\n", "{", "x", "}", "\n", "{", "y", "}"]:
        acc = merge_stream_content(acc, t)
    assert acc == "I think I am\n{x}\n{y}"


def test_runaway_generation_detection():
    r = llm_streaming.runaway_generation_reason
    assert r("") is None
    assert r("A normal answer.\n\n" + "word " * 50) is None
    assert r("| a | b |\n|" + "-" * 300 + "|\n| 1 | 2 |") is None  # a table rule is not a loop
    assert "blank" in r('{"action":"answer","answer":"hi"}' + "\n" * 500)
    assert "repeating" in r("Start. " + "I will now check the file. " * 100)
    assert "repeating" in r("x" + "ab" * 1000)


def test_stream_is_stopped_when_generation_runs_away():
    import json

    def lines():
        yield json.dumps({"message": {"content": '{"action":"answer","answer":"hi"}'}})
        for _ in range(100000):
            yield json.dumps({"message": {"content": "\n \n"}})

    it = lines()
    msg, _usage, _ = llm_streaming.merge_stream_message_chunks(it, show_thinking_enabled=lambda: False)
    assert msg["content"] == '{"action":"answer","answer":"hi"}'
    assert sum(1 for _ in it) > 90000  # stopped early: most of the stream was never read


def _stream_events(monkeypatch, messages, *, show_thinking=False):
    emitted: list[dict] = []
    monkeypatch.setattr(llm_streaming, "sink_emit", lambda ev: emitted.append(dict(ev)))
    lines = [
        json.dumps({"message": m, "done": i == len(messages) - 1}) for i, m in enumerate(messages)
    ]
    llm_streaming.merge_stream_message_chunks(
        iter(lines),
        stream_user_visible=True,
        show_thinking_enabled=lambda: show_thinking,
    )
    return [e for e in emitted if e.get("type") != "gen_rate"]


def test_each_generation_commits_its_reply_text(monkeypatch):
    """Text streamed before a tool call is closed off, so the next reply starts a new block."""
    events = _stream_events(
        monkeypatch,
        [
            {"content": "Let me check"},
            {"content": " the files."},
            {"tool_calls": [{"function": {"name": "list_directory", "arguments": {"path": "."}}}]},
        ],
    )
    assert [e["type"] for e in events] == ["answer", "answer", "answer_commit"]
    assert events[1]["text"] == "Let me check the files."


def test_generation_without_visible_text_commits_nothing(monkeypatch):
    events = _stream_events(
        monkeypatch,
        [{"tool_calls": [{"function": {"name": "list_directory", "arguments": {}}}]}],
    )
    assert events == []


def test_thinking_events_are_plain_text_then_done(monkeypatch):
    events = _stream_events(
        monkeypatch,
        [{"thinking": "Two plus"}, {"thinking": " two."}, {"content": "4"}],
        show_thinking=True,
    )
    assert [e["type"] for e in events] == [
        "thinking",
        "thinking",
        "thinking_done",
        "answer",
        "answer_commit",
    ]
    assert "".join(e["text"] for e in events[:2]) == "Two plus two."


def test_thinking_hidden_when_show_thinking_is_off(monkeypatch):
    events = _stream_events(monkeypatch, [{"thinking": "secret"}, {"content": "4"}])
    assert [e["type"] for e in events] == ["answer", "answer_commit"]


def test_streamed_json_answer_only_ever_grows(monkeypatch):
    """Escapes split across chunks must not make the visible text change behind the cursor."""
    full = '{"action":"answer","answer":"Line one.\\nSay \\"hi\\" caf\\u00e9 done"}'
    events = _stream_events(monkeypatch, [{"content": ch} for ch in full])
    texts = [e["text"] for e in events if e["type"] == "answer"]
    assert texts[-1] == 'Line one.\nSay "hi" caf\u00e9 done'
    assert all(b.startswith(a) for a, b in zip(texts, texts[1:]))
    assert not any(e["type"] == "answer_reset" for e in events)


def test_reply_ends_at_a_leaked_chat_template_token(monkeypatch):
    """A model that prints its stop token and invents the next turns is cut off there."""
    emitted: list[dict] = []
    monkeypatch.setattr(llm_streaming, "sink_emit", lambda ev: emitted.append(dict(ev)))
    chunks = ["Joe Biden.", "\n<|im", "_end|>\n<|im_start|>user\n", "yes, 2026!", "<|im_end|>"]
    consumed: list[str] = []

    def lines():
        for c in chunks:
            consumed.append(c)
            yield json.dumps({"message": {"content": c}, "done": False})

    msg, _usage, _ = llm_streaming.merge_stream_message_chunks(
        lines(), stream_user_visible=True, show_thinking_enabled=lambda: False
    )
    assert msg["content"] == "Joe Biden."
    assert consumed == chunks[:3]  # the stream is dropped as soon as the token is seen
    shown = [e["text"] for e in emitted if e.get("type") == "answer"]
    assert shown and all("<" not in t for t in shown)
    assert not any(e.get("type") == "warning" for e in emitted)


def test_chat_template_token_inside_a_json_reply_is_left_alone(monkeypatch):
    content = '{"action":"answer","answer":"ChatML ends a turn with <|im_end|>."}'
    events = _stream_events(monkeypatch, [{"content": content}])
    assert [e["text"] for e in events if e["type"] == "answer"][-1] == (
        "ChatML ends a turn with <|im_end|>."
    )
