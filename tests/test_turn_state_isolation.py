"""Per-turn scratch state must not leak between threads (agent_tui runs one thread per lane turn)."""

from __future__ import annotations

import threading

from agentlib import agent_json
from agentlib.llm import calls


def _in_thread(fn):
    box: dict = {}
    th = threading.Thread(target=lambda: box.setdefault("v", fn()))
    th.start()
    th.join()
    return box.get("v")


def test_raw_message_is_per_thread():
    calls._stash_ollama_raw_message({"content": "mine"})
    assert _in_thread(calls.consume_last_ollama_raw_message) is None
    assert calls.consume_last_ollama_raw_message() == {"content": "mine"}
    assert calls.consume_last_ollama_raw_message() is None


def test_parse_note_and_tool_transport_are_per_thread():
    agent_json._record_parse_recovery("note")
    agent_json._record_tool_transport("search_web", "native")

    def other():
        seen = (agent_json.consume_last_json_parse_note(), agent_json.consume_last_tool_transport())
        agent_json._record_parse_recovery("theirs")
        agent_json._record_tool_transport("read_file", "json")
        return seen

    assert _in_thread(other) == (None, None)
    assert agent_json.consume_last_json_parse_note() == "note"
    assert agent_json.consume_last_tool_transport() == ("search_web", "native")
    assert agent_json.consume_last_json_parse_note() is None
    assert agent_json.consume_last_tool_transport() is None
