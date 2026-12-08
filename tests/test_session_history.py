"""The full history of a conversation, kept apart from the context the model is sent."""

import json
import os

import pytest

from agentlib import session_file as SF
from agentlib.session import AgentSession


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(SF, "_autosave_rotated", False)
    return tmp_path


def _new():
    from agentlib.embedding import build_embedded_session

    return build_embedded_session(verbose=0)


def _talk(monkeypatch):
    real = AgentSession._execute_line

    def fake_line(self, line, *, emit=None):
        if line.startswith("/"):
            return real(self, line, emit=emit)
        self.messages.append({"role": "user", "content": line})
        self.messages.append({"role": "assistant", "content": "ok: " + line})
        return {"type": "turn", "quit": False, "answer": "ok: " + line}

    monkeypatch.setattr(AgentSession, "_execute_line", fake_line)


def _said(entries):
    return [e["content"] for e in entries]


def test_history_keeps_what_compaction_removes(home, monkeypatch):
    app, sess = _new()
    _talk(monkeypatch)
    for i in range(4):
        sess.execute_line(f"q{i}")
    assert _said(sess.history) == _said(sess.messages) and len(sess.history) == 8
    assert all("time" in e for e in sess.history) and not any("time" in m for m in sess.messages)

    monkeypatch.setattr("agentlib.session.llm_compress_transcript_for_repl", lambda **kw: "the gist", raising=False)
    monkeypatch.setattr(sess, "_agent_progress", lambda *a, **k: None, raising=False)
    out = sess.execute_line("/compact")
    assert len(sess.messages) == 1 and "the gist" in sess.messages[0]["content"], out
    # Everything said is still in the history, with a note where the context was shortened.
    assert _said(sess.history)[:8] == [x for i in range(4) for x in (f"q{i}", f"ok: q{i}")]
    assert sess.history[8]["role"] == "note" and len(sess.history) == 9

    sess.execute_line("after")
    assert _said(sess.history)[-2:] == ["after", "ok: after"] and len(sess.messages) == 3

    sess.execute_line("/clear")
    assert sess.history == [] and sess.messages == []


def test_a_compaction_in_the_middle_of_a_turn_lands_in_the_session(home, monkeypatch):
    """The rest of the turn (and its answer) used to go to a list the session never saw."""
    from agentlib.runtime import turn as T
    from agentlib.session_context import session_scope

    app, sess = _new()
    sess.messages = [{"role": "user", "content": f"old {i}"} for i in range(6)]
    sess.history_sync()
    live = sess.messages
    deps = sess._conversation_turn_deps

    class Deps:
        def __getattr__(self, name):
            return getattr(deps, name)

        def maybe_compact_context_window(self, messages, **kw):
            if len(messages) >= 6 and not any("SUMMARY" in str(m.get("content")) for m in messages):
                return [{"role": "system", "content": "SUMMARY"}, *messages[-2:]]
            return messages

        def call_ollama_chat(self, *a, **k):
            return json.dumps({"action": "answer", "answer": "the answer"})

    with session_scope(sess):
        answered, final = T.run_agent_conversation_turn(
            sess.messages, "go on", "2026-01-01", Deps(), primary_profile=sess.primary_profile,
            enabled_tools=frozenset(), print_answer=False, web_required=False, deliverable_wanted=False,
            verbose=0, second_opinion_enabled=False, cloud_ai_enabled=False,
        )  # fmt: skip
        sess.history_sync()
    assert answered and final == "the answer"
    assert sess.messages is live  # the same list, shortened in place
    assert sess.messages[0]["content"] == "SUMMARY" and len(sess.messages) < 6 + 1
    assert _said(sess.history)[:6] == [f"old {i}" for i in range(6)]
    assert sess.history[6]["role"] == "note"
    # What the turn added after the compaction is in both.
    assert sess.messages[-1] == {k: v for k, v in sess.history[-1].items() if k != "time"}


def test_saving_appends_and_rewrites_nothing_large(home, monkeypatch):
    app, sess = _new()
    _talk(monkeypatch)
    app.settings.set_from_text("auto_save", "on")
    ddir = home / ".agent_sessions" / "autosave.data"
    hist, base = ddir / "00-main.history.jsonl", ddir / "00-main.base.json"

    sess.execute_line("one")
    assert len(hist.read_text().splitlines()) == 2 and json.loads(base.read_text()) == []
    first_lines = hist.read_text()

    written = []
    real_run = SF.run_ops
    monkeypatch.setattr(SF, "run_ops", lambda ops: (written.extend(ops), real_run(ops))[1])
    sess.execute_line("two")
    # One append of the two new entries. The history so far and the base are not rewritten.
    assert [(m, os.path.basename(f), len(p)) for m, f, p in written] == [("append", "00-main.history.jsonl", 2)]
    assert hist.read_text().startswith(first_lines) and len(hist.read_text().splitlines()) == 4
    state = json.loads((home / ".agent_sessions" / "autosave.json").read_text())
    assert "messages" not in state["agents"][0] and state["agents"][0]["conversation"]["hist_len"] == 4
    assert len(json.dumps(state)) < 20000  # the file rewritten every turn stays small

    # A compaction changes what the context starts with: only then is the base written.
    written.clear()
    monkeypatch.setattr("agentlib.session.llm_compress_transcript_for_repl", lambda **kw: "the gist", raising=False)
    monkeypatch.setattr(sess, "_agent_progress", lambda *a, **k: None, raising=False)
    sess.execute_line("/compact")
    sess.execute_line("three")
    kinds = [(m, os.path.basename(f)) for m, f, p in written]
    assert ("json", "00-main.base.json") in kinds and ("lines", "00-main.history.jsonl") not in kinds
    assert "the gist" in json.loads(base.read_text())[0]["content"]


def test_load_restores_the_compact_context_and_the_whole_history(home, monkeypatch):
    app, sess = _new()
    _talk(monkeypatch)
    for i in range(3):
        sess.execute_line(f"q{i}")
    monkeypatch.setattr("agentlib.session.llm_compress_transcript_for_repl", lambda **kw: "the gist", raising=False)
    monkeypatch.setattr(sess, "_agent_progress", lambda *a, **k: None, raising=False)
    sess.execute_line("/compact")
    sess.execute_line("later")
    context, history = [dict(m) for m in sess.messages], _said(sess.history)
    assert len(context) == 3 and len(history) == 9
    sess.execute_line("/session save long")

    _app2, other = _new()
    out = str(other.execute_line("/session load long").get("output"))
    assert "main: 3 messages" in out
    assert other.messages == context  # the model gets the compact context back as it was
    assert _said(other.history) == history  # and nothing that was said is lost
    other.execute_line("again")
    assert _said(other.history)[-2:] == ["again", "ok: again"] and len(other.messages) == 5
    # Saved and loaded once more: still consistent.
    other.execute_line("/session save long")
    _app3, third = _new()
    third.execute_line("/session load long")
    assert third.messages == other.messages and _said(third.history) == _said(other.history)


def test_a_session_file_from_before_histories_still_loads(home, monkeypatch):
    app, sess = _new()
    old = {
        "kind": SF.KIND, "version": 1, "saved_at": "2026-12-07 10:00:00", "host": "repl", "settings": {}, "active": "",
        "agents": [{"name": "main", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}],
    }  # fmt: skip
    (home / ".agent_sessions").mkdir()
    (home / ".agent_sessions" / "old.json").write_text(json.dumps(old))
    out = str(sess.execute_line("/session load old").get("output"))
    assert "main: 2 messages" in out and _said(sess.messages) == ["hi", "yo"] == _said(sess.history)
