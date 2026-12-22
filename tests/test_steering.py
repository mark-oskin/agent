"""Notes the user adds while the model works on a request."""

from __future__ import annotations

import dataclasses

import pytest

from agentlib.llm import openai_compat, streaming
from agentlib.steering import is_steer_message, note_text, steer_message
from tests.harness import build_test_session, j


def _scripted(monkeypatch, steps):
    """A session whose model is ``steps``: each is called with the messages and returns a reply."""
    app, sess = build_test_session(monkeypatch, verbose=0)
    seen = []

    def chat(messages, *a, **k):
        seen.append([dict(m) for m in messages])
        return steps[len(seen) - 1](sess)

    sess._conversation_turn_deps = dataclasses.replace(sess._conversation_turn_deps, call_ollama_chat=chat)
    return sess, seen


def _roles(messages):
    return [("note" if is_steer_message(m) else m["role"]) for m in messages if m["role"] != "system"]


def test_a_note_is_read_at_the_next_step(monkeypatch, tmp_path):
    def first(sess):
        sess.steer("Only count the .py files.")  # typed while the model works
        return j(action="tool_call", tool="list_directory", parameters={"path": str(tmp_path)})

    sess, seen = _scripted(monkeypatch, [first, lambda s: j(action="answer", answer="Done.")])
    events = []
    res = sess.execute_line("How many files are here?", emit=events.append)
    assert res["answer"] == "Done." and len(seen) == 2
    assert _roles(seen[0])[-1] == "user"
    # After the tool's result, before the model is called again.
    assert _roles(seen[1])[-2:] != ["note", "note"] and _roles(seen[1])[-1] == "note"
    assert _roles(seen[1]).index("note") > _roles(seen[1]).index("assistant")
    note = seen[1][-1]
    assert note["role"] == "user" and note_text(note) == "Only count the .py files."
    assert [e["text"] for e in events if e.get("type") == "steer"] == ["Only count the .py files."]
    assert sess.steer_pending() == []
    assert any(is_steer_message(m) for m in sess.messages)  # it stays in the conversation


def test_a_note_read_now_stops_the_reply_and_starts_it_again(monkeypatch):
    def first(sess):
        sess.steer("Answer in French.", now=True)
        streaming._stop_if_asked()  # what reading the next piece of a streamed reply does
        raise AssertionError("the reply should have been stopped")

    def second(sess):
        streaming._stop_if_asked()  # asked once, not again
        return j(action="answer", answer="Bonjour.")

    sess, seen = _scripted(monkeypatch, [first, second])
    events = []
    res = sess.execute_line("Say hello.", emit=events.append)
    assert res["answer"] == "Bonjour." and len(seen) == 2
    assert _roles(seen[1])[-2:] == ["user", "note"]  # nothing of the stopped reply is kept
    assert "answer_reset" in [e.get("type") for e in events]
    assert not sess.steer_wants_restart()


def test_a_note_too_late_for_the_request_waits_to_be_taken(monkeypatch):
    def only(sess):
        sess.steer("And the tests?")
        return j(action="answer", answer="Done.")

    sess, seen = _scripted(monkeypatch, [only])
    assert sess.execute_line("Check the code.")["answer"] == "Done."
    assert not any(is_steer_message(m) for m in sess.messages)
    assert sess.take_steer_notes() == ["And the tests?"] and sess.take_steer_notes() == []
    sess.steer("", now=True)  # nothing waiting: nothing to restart for
    assert not sess.steer_wants_restart()


def test_a_reply_is_stopped_only_inside_stoppable():
    class _Resp:
        def iter_content(self, **k):
            yield b'data: {"a": 1}\n\n'
            yield b'data: {"a": 2}\n\n'

    asked = []
    assert len(list(streaming.iter_openai_sse_data_objects(_Resp()))) == 2
    with streaming.stoppable(lambda: len(asked) > 0 or asked.append(1)):
        with pytest.raises(streaming.StreamStopped):
            list(streaming.iter_openai_sse_data_objects(_Resp()))
    assert len(list(streaming.iter_ollama_ndjson_lines_from_response(_Resp()))) == 2  # the check ended with the block
    assert not issubclass(streaming.StreamStopped, Exception)  # passes the handlers that retry a failed call


def test_a_note_continues_the_request_for_returned_reasoning():
    call = [{"id": "a", "function": {"name": "a", "arguments": {}}}]
    msgs = [
        {"role": "user", "content": "request"},
        {"role": "assistant", "content": "", "tool_calls": call, "thinking": "plan"},
        {"role": "tool", "tool_call_id": "a", "content": "result"},
        steer_message(["one", " ", "two"]),
    ]
    assert note_text(msgs[-1]) == "one\n\ntwo"
    assert openai_compat.current_request_start(msgs) == 1
    assert openai_compat.to_openai_messages(msgs, True)[1].get("reasoning_content") == "plan"
    assert not is_steer_message({"role": "assistant", "content": msgs[-1]["content"]})
