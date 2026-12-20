"""``extensions/explain.py``: an account of the last request from its reasoning and tool calls."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from tests.harness import build_test_session

_EXT = Path(__file__).resolve().parent.parent / "extensions" / "explain.py"


def _session(monkeypatch):
    app, sess = build_test_session(monkeypatch, verbose=0)
    sess.execute_line(f"/load {_EXT}")
    ext = sys.modules["repl_ext_" + hashlib.sha256(str(_EXT.resolve()).encode("utf-8")).hexdigest()[:12]]
    asked = []
    monkeypatch.setattr(ext, "_ask", lambda session, prompt: asked.append(prompt) or "It read one file and assumed the rest.")

    def request(text, steps=1, thinking="I will read orders.csv only."):
        sess.messages.append({"role": "user", "content": text})
        for i in range(steps):
            m = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": f"f{i}.csv"}}}]}
            if thinking:
                m["thinking"] = thinking
            sess.messages.append(m)
            sess.messages.append({"role": "tool", "tool_name": "read_file", "content": f"rows of f{i}"})
        sess.messages.append({"role": "assistant", "content": "The total is 42."})
        return True, "The total is 42."

    monkeypatch.setattr(sess, "_execute_user_request", request)
    return sess, ext, asked, request


def test_explain_reports_on_the_record_of_the_last_request_only(monkeypatch):
    sess, ext, asked, request = _session(monkeypatch)
    assert "no request" in sess.execute_line("/explain")["output"]
    sess.execute_line("an earlier question about boats")
    sess.execute_line("add up the orders")
    n = len(sess.messages)
    out = sess.execute_line("/explain")["output"]
    assert out.startswith("It read one file and assumed the rest.") and "/explain fold" in out
    prompt = asked[0]
    assert "REQUEST:\nadd up the orders" in prompt and "boats" not in prompt
    assert "STEP 1\nReasoning:\nI will read orders.csv only." in prompt
    assert 'Called read_file: {"path": "f0.csv"}' in prompt and "Result of read_file:\nrows of f0" in prompt
    assert "ANSWER GIVEN:\nThe total is 42." in prompt and "Describe how the answer was reached" in prompt
    assert "Do not defend the answer" in prompt
    assert len(sess.messages) == n  # shown only
    # A question is put in place of the general account.
    sess.execute_line("/explain why only one file?")
    assert "Answer this question about the run: why only one file?" in asked[1] and "Describe how" not in asked[1]
    assert len(sess.messages) == n


def test_fold_adds_the_question_and_the_explanation_once(monkeypatch):
    sess, ext, asked, request = _session(monkeypatch)
    assert "run /explain first" in sess.execute_line("/explain fold")["output"]
    sess.execute_line("add up the orders")
    sess.execute_line("/explain why only one file?")
    n = len(sess.messages)
    assert "part of the conversation" in sess.execute_line("/explain fold")["output"]
    assert sess.messages[n:] == [
        {"role": "user", "content": "[/explain] why only one file?"},
        {"role": "assistant", "content": "It read one file and assumed the rest."},
    ]
    assert "run /explain first" in sess.execute_line("/explain fold")["output"]
    # A folded explanation is not itself the request the next /explain reports on.
    sess.execute_line("/explain")
    assert "REQUEST:\nadd up the orders" in asked[-1] and "[/explain]" not in asked[-1]
    sess.execute_line("/explain fold")
    assert sess.messages[-2]["content"] == "[/explain] Explain how you reached your last answer."


def test_explain_says_so_when_the_record_holds_only_the_answer(monkeypatch):
    sess, ext, asked, request = _session(monkeypatch)
    sess.execute_line("/set thinking off")
    monkeypatch.setattr(sess, "_execute_user_request", lambda text: (sess.messages.extend([{"role": "user", "content": text}, {"role": "assistant", "content": "4"}]), (True, "4"))[1])
    sess.execute_line("what is 2 + 2?")
    out = sess.execute_line("/explain")["output"]
    assert "no tools" in out and "no reasoning" in out and asked == []


def test_long_reasoning_is_cut_in_the_middle_and_agent_notes_are_marked():
    spec_name = "explain_ext_under_test"
    import importlib.util

    spec = importlib.util.spec_from_file_location(spec_name, _EXT)
    ext = importlib.util.module_from_spec(spec)
    sys.modules[spec_name] = ext
    spec.loader.exec_module(ext)
    history = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "build the codec"},
        {"role": "assistant", "content": "", "thinking": "START " + "x" * 20000 + " END", "tool_calls": [{"function": {"name": "write_file", "arguments": {"path": "a.py", "content": "y" * 5000}}}]},
        {"role": "tool", "tool_name": "write_file", "content": "ok"},
        {"role": "user", "content": "(Note from the system: your reasoning went round in circles.)"},
        {"role": "assistant", "content": "Done."},
    ]
    entries = ext.last_request(history, "build the codec")
    assert entries[0]["content"] == "build the codec" and len(entries) == 5
    text, reasoned, called = ext.record_text(entries)
    assert (reasoned, called) == (1, 1) and "START" in text and "END" in text and "characters left out" in text
    assert len(text) < 10000 and "Note given to the assistant while it worked" in text
    assert ext.last_request(history, None)[0]["content"].startswith("(Note from the system")  # no query known: the last user message
