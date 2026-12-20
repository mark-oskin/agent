"""A reply's reasoning is kept on its message and sent back while its request is worked on."""

from __future__ import annotations

from agentlib.context.compaction import _shorten_message, approx_message_tokens
from agentlib.llm import openai_compat
from agentlib.transcript_shape import assistant_transcript_message


def _conversation():
    call = lambda name: [{"id": name, "function": {"name": name, "arguments": {}}}]  # noqa: E731
    return [
        {"role": "user", "content": "first request"},
        {"role": "assistant", "content": "", "tool_calls": call("a"), "thinking": "old plan"},
        {"role": "tool", "tool_call_id": "a", "content": "result a"},
        {"role": "assistant", "content": "first answer", "thinking": "old conclusion"},
        {"role": "user", "content": "second request"},
        {"role": "assistant", "content": "", "tool_calls": call("b"), "thinking": "plan: read, then write"},
        {"role": "tool", "tool_call_id": "b", "content": "result b"},
    ]


def test_the_reply_keeps_its_reasoning():
    raw = {"role": "assistant", "content": "", "thinking": " plan \n", "tool_calls": [{"function": {"name": "x", "arguments": {}}}]}
    assert assistant_transcript_message(raw, fallback_content="", use_provider_shape=True)["thinking"] == "plan"
    answer = assistant_transcript_message({"content": "hi", "thinking": "why"}, fallback_content="hi", use_provider_shape=True)
    assert answer == {"role": "assistant", "content": "hi", "thinking": "why"}
    assert "thinking" not in assistant_transcript_message({"content": "hi", "thinking": ""}, fallback_content="hi", use_provider_shape=True)
    assert "thinking" not in assistant_transcript_message({"content": "hi", "thinking": "why"}, fallback_content="hi", use_provider_shape=False)


def test_reasoning_goes_back_for_the_current_request_only():
    msgs = _conversation()
    sent = openai_compat.to_openai_messages(msgs, True)
    assert [m.get("reasoning_content") for m in sent] == [None, None, None, None, None, "plan: read, then write", None]
    assert all("thinking" not in m for m in sent)
    # Off, and for every call that does not ask for it: none at all.
    assert all("reasoning_content" not in m for m in openai_compat.to_openai_messages(msgs, False))
    assert all("reasoning_content" not in m for m in openai_compat.to_openai_messages(msgs))
    # Ollama takes the reasoning as ``thinking``; the same rule decides which messages have it.
    kept = openai_compat.without_old_reasoning(msgs, True)
    assert [m.get("thinking") for m in kept] == [None, None, None, None, None, "plan: read, then write", None]
    assert all("thinking" not in m for m in openai_compat.without_old_reasoning(msgs, False))
    assert msgs[1]["thinking"] == "old plan"  # the stored conversation is not changed


def test_returned_reasoning_counts_towards_the_window_and_is_shortened_with_the_rest():
    msgs = _conversation()
    base = approx_message_tokens(msgs)
    msgs[5]["thinking"] = "x" * 6400
    assert approx_message_tokens(msgs) - base > 1500
    msgs[1]["thinking"] = "y" * 6400  # before the last user message: not sent, so not counted
    assert approx_message_tokens(msgs) - base < 2100
    short = _shorten_message({"role": "assistant", "content": "", "thinking": "a" * 900 + "END"}, 400)
    assert len(short["thinking"]) == 400 and short["thinking"].endswith("END")


def test_the_agent_sends_reasoning_unless_the_setting_is_off(monkeypatch):
    import json

    from agentlib.llm import calls

    bodies = []

    class _R:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            pass

    def post(url, json=None, **kw):
        bodies.append(json)
        return _R()

    monkeypatch.setattr(calls.requests, "post", post)
    merge = lambda chunks, **kw: ({"role": "assistant", "content": "ok"}, None, False)  # noqa: E731
    for flag in (True, False):
        calls.call_hosted_agent_chat(
            _conversation(),
            base_url="http://localhost:1/v1",
            model="m",
            api_key="",
            enabled_tools=set(),
            verbose=0,
            message_to_agent_json_text=lambda msg, tools: json.dumps({"action": "answer", "answer": msg["content"]}),
            verbose_emit_final_agent_readable=lambda t: None,
            merge_hosted_stream_chunks=merge,
            return_reasoning=flag,
        )
    assert [m.get("reasoning_content") for m in bodies[0]["messages"]][5] == "plan: read, then write"
    assert all("reasoning_content" not in m for m in bodies[1]["messages"])
