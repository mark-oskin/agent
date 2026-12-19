"""Reasoning that goes round in circles is stopped, and the step is asked again without it."""

from __future__ import annotations

import json
from pathlib import Path

import requests

from agentlib.llm import streaming
from agentlib.llm.calls import call_hosted_agent_chat

# The first 30,000 characters of a real run: a 35B model that reasoned for four minutes
# about a one-page specification without writing anything.
REAL = (Path(__file__).parent / "data_circling_thinking.txt").read_text()

LOOP = (
    "Rule two says a run of three to nine is a tilde, a digit and the character. "
    "Rule three says a short run is written as it is, except for the tilde. "
    "OK, I think I'm overthinking this, let me just write the code now. "
    "Actually, wait, let me think about what the encode function should do first. "
)


def test_a_real_loop_is_caught_early_and_ordinary_reasoning_is_not():
    assert streaming.circling_reason(REAL) == streaming.CIRCLING
    caught = next(n for n in range(2000, len(REAL), 500) if streaming.circling_reason(REAL[:n]))
    assert caught <= 15000  # seconds into the run, not minutes
    assert streaming.circling_reason(REAL[:6000]) is None
    assert streaming.circling_reason(LOOP * 40) == streaming.CIRCLING
    # Long reasoning that keeps saying new things.
    fresh = " ".join(f"Step {i}: the value of register {i} becomes {i * 7} after the swap is applied." for i in range(400))
    assert streaming.circling_reason(fresh) is None
    # Writing the same forty lines a second time (a redraft) is not a loop.
    draft = "\n".join(f"    result_{i} = transform(value_{i}, offset={i})  # line {i}" for i in range(60))
    assert streaming.circling_reason(fresh[:9000] + "\n" + draft + "\nLet me write that again, cleaner.\n" + draft) is None
    assert streaming.stop_reason_for_stream("", LOOP * 40) == streaming.CIRCLING
    assert streaming.stop_reason_for_stream("ab" * 2000, "") == "it was repeating the same text over and over"


def _chunks(thinking="", content="", piece=40):
    out = [{"choices": [{"delta": {"reasoning_content": thinking[i : i + piece]}}]} for i in range(0, len(thinking), piece)]
    if content:
        out.append({"choices": [{"delta": {"content": content}}]})
    return out + [{"choices": [{"delta": {}, "finish_reason": "stop"}]}]


def test_the_stream_is_left_as_soon_as_the_reasoning_circles():
    read = []

    def source():
        for c in _chunks(LOOP * 400, "never reached"):
            read.append(1)
            yield c

    msg, _usage, _ = streaming.merge_hosted_stream_chunks(source(), show_thinking_enabled=lambda: False)
    assert msg["stopped"] == streaming.CIRCLING and msg["content"] == ""
    assert len(read) * 40 < 20000  # most of the 120,000 characters were never read


class _Resp:
    def __init__(self, chunks):
        self._chunks, self.status_code = chunks, 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, **kw):
        return iter(["".join(f"data: {json.dumps(c)}\n\n" for c in self._chunks).encode()])


def _call(monkeypatch, replies, **kw):
    sent, warned = [], []

    def post(url, json=None, headers=None, stream=False, timeout=None):
        sent.append(json)
        return _Resp(replies.pop(0))

    monkeypatch.setattr("agentlib.llm.calls.requests.post", post)
    monkeypatch.setattr("agentlib.llm.streaming.sink_emit", lambda ev: warned.append(ev["text"]))
    monkeypatch.setattr("agentlib.llm.calls.sink_emit", lambda ev: warned.append(ev["text"]))
    text = call_hosted_agent_chat(
        [{"role": "user", "content": "write the codec"}],
        base_url="http://localhost:8000/v1",
        model="m",
        api_key="",
        enabled_tools=None,
        verbose=0,
        message_to_agent_json_text=lambda msg, tools: msg.get("content") or "",
        verbose_emit_final_agent_readable=lambda t: None,
        think_value=kw.pop("think_value", True),
        **kw,
    )
    return text, sent, warned


STOPPED = "Stopped the model: its reasoning was going in circles."


def test_a_circling_step_is_asked_again_with_reasoning_still_on(monkeypatch):
    text, sent, warned = _call(monkeypatch, [_chunks(LOOP * 400), _chunks("Now I see it.", "def encode(text): ...")])
    assert text == "def encode(text): ..."
    assert [b["chat_template_kwargs"] for b in sent] == [{"enable_thinking": True}] * 2
    # The second try carries a note that the first went in circles; nothing else changes.
    assert sent[1]["messages"][:-1] == sent[0]["messages"]
    assert sent[1]["messages"][-1]["role"] == "user" and "went round in circles" in sent[1]["messages"][-1]["content"]
    assert warned == [STOPPED, "Asking again."]


def test_a_second_circle_gets_one_last_try_without_reasoning(monkeypatch):
    text, sent, warned = _call(monkeypatch, [_chunks(LOOP * 400), _chunks(LOOP * 400), _chunks("", "done")], think_value="high")
    assert text == "done"
    assert [b["chat_template_kwargs"]["enable_thinking"] for b in sent] == [True, True, False]
    assert "reasoning_effort" in sent[1] and "reasoning_effort" not in sent[2]
    assert warned == [STOPPED, "Asking again.", STOPPED, "Asking once more, with reasoning off."]


def test_it_gives_up_with_an_error_and_never_asks_a_fourth_time(monkeypatch):
    text, sent, _ = _call(monkeypatch, [_chunks(LOOP * 400)] * 3)
    assert len(sent) == 3
    assert json.loads(text) == {"action": "error", "error": "The model was stopped: its reasoning was going in circles."}
    # Runaway output that is not circling reasoning is not asked again; what was written is kept.
    text, sent, _ = _call(monkeypatch, [_chunks("", "ab" * 4000 + " ")], think_value=False)
    assert len(sent) == 1 and "ab" in text


def test_ordinary_replies_are_untouched(monkeypatch):
    text, sent, warned = _call(monkeypatch, [_chunks("Read the spec, then write the file.", "Done.")])
    assert (text, len(sent), warned) == ("Done.", 1, [])


# --- Ollama's own API: the same re-asks -------------------------------------------------


class _OllamaResp(_Resp):
    def iter_lines(self, decode_unicode=True):
        return iter(json.dumps(c) for c in self._chunks)

    def iter_content(self, chunk_size=65536, decode_unicode=False):
        return iter(("\n".join(json.dumps(c) for c in self._chunks) + "\n").encode() for _ in (0,))


def _ollama_lines(thinking="", content="", piece=40):
    out = [{"message": {"thinking": thinking[i : i + piece]}} for i in range(0, len(thinking), piece)]
    return out + [{"message": {"content": content}, "done": True}]


def _ollama_call(monkeypatch, replies):
    from agentlib.llm.calls import call_ollama_chat
    from agentlib.llm.profile import default_primary_llm_profile

    sent, warned = [], []

    def post(url, json=None, **kw):
        sent.append(dict(json or {}))
        return _OllamaResp(replies.pop(0))

    monkeypatch.setattr("agentlib.llm.calls.requests.post", post)
    monkeypatch.setattr("agentlib.llm.streaming.sink_emit", lambda ev: warned.append(ev["text"]))
    monkeypatch.setattr("agentlib.llm.calls.sink_emit", lambda ev: warned.append(ev["text"]))
    text = call_ollama_chat(
        [{"role": "user", "content": "write the codec"}],
        primary_profile=default_primary_llm_profile(),
        enabled_tools=None,
        verbose=0,
        ollama_base_url="http://localhost:11434",
        ollama_model="dummy:latest",
        ollama_think_value=True,
        ollama_debug=False,
        merge_stream_message_chunks=lambda lines, stream_chunks=False: streaming.merge_stream_message_chunks(
            lines, stream_chunks=stream_chunks, show_thinking_enabled=lambda: False
        ),
        ollama_usage_from_chat_response=streaming.ollama_usage_from_chat_response,
        message_to_agent_json_text=lambda msg, tools: msg.get("content") or "",
        verbose_emit_final_agent_readable=lambda _t: None,
        format_ollama_usage_line=lambda _u: "",
        set_last_ollama_usage=lambda _u: None,
        call_hosted_agent_chat_impl=lambda *a, **k: "{}",
    )
    return text, sent, [w for w in warned if not w.startswith("[DEBUG]")]


def test_ollama_is_asked_again_the_same_way(monkeypatch):
    answer = '{"action":"answer","answer":"ok"}'
    text, sent, warned = _ollama_call(monkeypatch, [_ollama_lines(LOOP * 400), _ollama_lines("Got it.", answer)])
    assert json.loads(text)["answer"] == "ok" and warned == [STOPPED, "Asking again."]
    assert sent[1]["think"] is True and "went round in circles" in sent[1]["messages"][-1]["content"]
    assert sent[1]["messages"][:-1] == sent[0]["messages"]

    text, sent, warned = _ollama_call(monkeypatch, [_ollama_lines(LOOP * 400)] * 2 + [_ollama_lines("", answer)])
    assert json.loads(text)["answer"] == "ok" and [b["think"] for b in sent] == [True, True, False]

    # Three circles: an error, and no unstreamed request that nothing could stop.
    text, sent, warned = _ollama_call(monkeypatch, [_ollama_lines(LOOP * 400)] * 3)
    assert len(sent) == 3 and all(b["stream"] for b in sent)
    assert json.loads(text) == {"action": "error", "error": "The model was stopped: its reasoning was going in circles."}
