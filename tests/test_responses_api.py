"""The Responses API path: the server keeps the conversation, only what is new is sent."""

from __future__ import annotations

import json

import pytest
import requests

from agentlib.llm import responses_api as ra
from agentlib.llm.calls import call_hosted_agent_chat
from agentlib.llm.streaming import merge_hosted_stream_chunks

BASE = "http://farbox:8000/v1"
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]  # fmt: skip


@pytest.fixture(autouse=True)
def _fresh():
    ra.forget_all()
    yield
    ra.forget_all()


class _Resp:
    def __init__(self, events, status=200, error=""):
        self._events, self.status_code, self._error = events, status, error
        self.text = error

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def json(self):
        return {"error": {"message": self._error}}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error", response=self)

    def iter_content(self, **kw):
        return iter(["".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in self._events).encode()])


class _Server:
    """Stands in for ``requests.post``: answers each request from a list of scripted replies."""

    def __init__(self, monkeypatch, replies):
        self.sent, self.replies, self.n = [], list(replies), 0
        monkeypatch.setattr("agentlib.llm.calls.requests.post", self.post)

    def post(self, url, json=None, headers=None, stream=False, timeout=None):
        self.sent.append({"url": url, "body": json})
        reply = self.replies.pop(0)
        if isinstance(reply, _Resp):
            return reply
        self.n += 1
        rid = f"resp_{self.n}"
        events, output = [], []
        if reply.get("think"):
            events.append({"type": "response.reasoning_summary_text.delta", "delta": reply["think"]})
        if reply.get("text"):
            events.append({"type": "response.output_text.delta", "delta": reply["text"]})
        for cid, name, args in reply.get("calls", ()):
            item = {"type": "function_call", "id": "fc_" + cid, "call_id": cid, "name": name, "arguments": args}
            events.append({"type": "response.output_item.done", "item": item})
            output.append(item)
        status = reply.get("status", "completed")
        usage = {"input_tokens": 900, "output_tokens": 20, "input_tokens_details": {"cached_tokens": 800}}
        events.append({"type": "response." + status, "response": {"id": rid, "status": status, "output": output, "usage": usage}})
        return _Resp(events)


def _call(messages, usage=None, **kw):
    def to_text(msg, enabled):
        calls = msg.get("tool_calls") or []
        if calls:
            fn = calls[0]["function"]
            return json.dumps({"action": "tool_call", "tool": fn["name"], "parameters": fn["arguments"]})
        return json.dumps({"action": "answer", "answer": msg.get("content")})

    return json.loads(
        call_hosted_agent_chat(
            messages,
            base_url=BASE,
            model="big",
            api_key="k",
            enabled_tools=frozenset({"read_file"}),
            verbose=0,
            message_to_agent_json_text=to_text,
            verbose_emit_final_agent_readable=lambda t: None,
            native_tools=TOOLS,
            set_last_usage=(usage.append if usage is not None else None),
            think_value=kw.pop("think_value", False),
            api="responses",
            **kw,
        )
    )


def _with_reply(messages, calls=(), text=""):
    """The conversation after the agent stored the model's reply and any tool results."""
    row = {"role": "assistant", "content": text}
    if calls:
        row["tool_calls"] = [{"id": cid, "function": {"name": name, "arguments": json.loads(args)}} for cid, name, args in calls]
    out = messages + [row]
    for cid, name, _ in calls:
        out.append({"role": "tool", "tool_call_id": cid, "tool_name": name, "content": f"contents for {cid}"})
    return out


START = [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "read notes.txt"}]
CALL = ("call_a", "read_file", '{"path": "notes.txt"}')


def test_the_second_call_sends_only_what_was_added(monkeypatch):
    server = _Server(monkeypatch, [{"calls": [CALL], "think": "look"}, {"text": "It says hi."}, {"text": "Bye."}])
    usage = []
    assert _call(START, usage) == {"action": "tool_call", "tool": "read_file", "parameters": {"path": "notes.txt"}}
    first = server.sent[0]
    assert first["url"] == BASE + "/responses"
    assert first["body"]["input"] == START and "previous_response_id" not in first["body"]
    assert first["body"]["store"] is True and first["body"]["reasoning"] == {"effort": "none"}
    assert first["body"]["tools"] == [{"type": "function", "name": "read_file", "description": "Read.", "parameters": TOOLS[0]["function"]["parameters"]}]  # fmt: skip
    assert usage == [{"prompt_eval_count": 900, "eval_count": 20, "cached_tokens": 800}]

    after_tool = _with_reply(START, [CALL])
    assert _call(after_tool) == {"action": "answer", "answer": "It says hi."}
    second = server.sent[1]["body"]
    assert second["previous_response_id"] == "resp_1"
    assert second["input"] == [{"type": "function_call_output", "call_id": "call_a", "output": "contents for call_a"}]

    next_turn = _with_reply(after_tool, text="It says hi.") + [{"role": "user", "content": "thanks"}]
    _call(next_turn)
    third = server.sent[2]["body"]
    assert third["previous_response_id"] == "resp_2" and third["input"] == [{"role": "user", "content": "thanks"}]


def test_a_changed_conversation_is_sent_whole(monkeypatch):
    server = _Server(monkeypatch, [{"calls": [CALL]}, {"text": "ok"}, {"text": "ok"}, {"text": "ok"}])
    _call(START)
    # Compacted: the start is no longer what the server holds.
    compacted = [START[0], {"role": "user", "content": "Summary so far: read notes.txt"}, {"role": "user", "content": "go on"}]
    _call(compacted)
    assert "previous_response_id" not in server.sent[1]["body"] and len(server.sent[1]["body"]["input"]) == 3
    # The agent threw the reply away and asked again: the server's copy has a reply ours lacks.
    _call(START + [{"role": "user", "content": "Use a tool."}])
    assert "previous_response_id" not in server.sent[2]["body"]
    # Other tools: what the server stored was produced under different definitions.
    monkeypatch.setitem(TOOLS[0]["function"], "description", "Read a file.")
    _call(_with_reply(START, [CALL]))
    assert "previous_response_id" not in server.sent[3]["body"]


def test_a_message_taken_back_continues_from_the_response_before_it(monkeypatch):
    server = _Server(monkeypatch, [{"text": "one"}, {"calls": [CALL]}, {"text": "three"}])
    _call(START)
    turn2 = _with_reply(START, text="one") + [{"role": "user", "content": "report what you did"}]
    _call(turn2)  # its reply is not kept, and the request for it is removed again
    turn3 = _with_reply(START, text="one") + [{"role": "user", "content": "continue"}]
    _call(turn3)
    assert server.sent[2]["body"]["previous_response_id"] == "resp_1"
    assert server.sent[2]["body"]["input"] == [{"role": "user", "content": "continue"}]


def test_a_server_that_lost_the_response_gets_everything_again(monkeypatch):
    gone = _Resp([], status=404, error="Response state not found for previous_response_id.")
    server = _Server(monkeypatch, [{"calls": [CALL]}, gone, {"text": "It says hi."}, {"text": "Bye."}])
    _call(START)
    after_tool = _with_reply(START, [CALL])
    assert _call(after_tool) == {"action": "answer", "answer": "It says hi."}
    assert server.sent[1]["body"]["previous_response_id"] == "resp_1"
    retry = server.sent[2]["body"]
    assert "previous_response_id" not in retry
    assert [i.get("type") or i.get("role") for i in retry["input"]] == ["system", "user", "function_call", "function_call_output"]
    # The retry's response is the one later calls continue from.
    _call(_with_reply(after_tool, text="It says hi.") + [{"role": "user", "content": "thanks"}])
    assert server.sent[3]["body"]["previous_response_id"] == "resp_2"


def test_errors_and_cut_off_replies(monkeypatch):
    bad = _Resp([], status=500, error="model crashed")
    failed = _Resp([{"type": "response.failed", "response": {"error": {"message": "out of memory"}}}])
    server = _Server(monkeypatch, [bad, failed, {"text": "half an ans", "status": "incomplete"}, {"text": "ok"}])
    assert "model crashed" in _call(START)["error"]
    assert _call(START)["error"] == "out of memory"
    assert _call(START) == {"action": "answer", "answer": "half an ans"}
    # A reply that was cut off is not something to continue from.
    _call(_with_reply(START, text="half an ans") + [{"role": "user", "content": "go on"}])
    assert "previous_response_id" not in server.sent[3]["body"]


def test_generation_options_and_thinking_levels(monkeypatch):
    server = _Server(monkeypatch, [{"text": "a"}, {"text": "b"}, {"text": "c"}])
    _call(START, request_options={"temperature": 0.7, "max_tokens": 4000, "seed": 3}, think_value="high")
    body = server.sent[0]["body"]
    assert (body["temperature"], body["max_output_tokens"], body["reasoning"]) == (0.7, 4000, {"effort": "high"})
    assert "seed" not in body and "max_tokens" not in body and "messages" not in body
    _call(START, think_value=True)
    assert server.sent[1]["body"]["reasoning"] == {"effort": "medium"} and server.sent[1]["body"]["temperature"] == 0.3
    _call(START, think_value=None)
    assert "reasoning" not in server.sent[2]["body"]


def test_input_items_for_tool_calls_images_and_lost_calls():
    items = ra.to_input_items(
        [
            {"role": "user", "content": "look", "images": ["QUJD"]},
            {"role": "assistant", "content": "Checking.", "tool_calls": [{"function": {"name": "grep", "arguments": {"pattern": "x"}}}]},
            {"role": "tool", "tool_name": "grep", "content": "3 matches"},
            {"role": "tool", "tool_name": "grep", "content": "orphan"},
        ]
    )
    assert items[0]["content"][1] == {"type": "input_image", "image_url": "data:image/png;base64,QUJD"}
    assert items[1] == {"role": "assistant", "content": "Checking."}
    assert items[2] == {"type": "function_call", "call_id": "call_1", "name": "grep", "arguments": '{"pattern": "x"}'}
    assert items[3] == {"type": "function_call_output", "call_id": "call_1", "output": "3 matches"}
    assert items[4] == {"role": "user", "content": "[Result of grep]\norphan"}


def test_the_stream_shows_reasoning_and_text_as_they_arrive():
    info = {}
    events = [
        {"type": "response.created", "response": {"id": "r"}},
        {"type": "response.reasoning_summary_text.delta", "delta": "hm"},
        {"type": "response.output_text.delta", "delta": "Hel"},
        {"type": "response.output_text.delta", "delta": "lo"},
        {"type": "response.completed", "response": {"id": "r", "status": "completed", "usage": {"input_tokens": 5, "output_tokens": 2}}},
    ]
    msg, usage, _ = merge_hosted_stream_chunks(ra.events_as_chat_chunks(iter(events), info), show_thinking_enabled=lambda: False)
    assert (msg["content"], msg["thinking"], msg["finish_reason"]) == ("Hello", "hm", "stop")
    assert usage == {"prompt_eval_count": 5, "eval_count": 2} and info == {"id": "r", "status": "completed"}


def test_the_setting_chooses_the_endpoint(monkeypatch):
    from tests.harness import build_test_session

    app, sess = build_test_session(monkeypatch, verbose=0)
    assert sess.execute_line("/set hosted_api responses").get("output").startswith("hosted_api = responses")
    assert "chat, responses" in str(sess.execute_line("/set hosted_api nope").get("output"))
    seen = {}
    monkeypatch.setattr("agentlib.app.call_hosted_agent_chat", lambda *a, **k: seen.update(k) or "{}")
    from agentlib.llm.profile import LlmProfile

    prof = LlmProfile(backend="hosted", base_url=BASE, model="big", api_key="")
    app.call_ollama_chat(START, prof, frozenset())
    assert seen["api"] == "responses"
