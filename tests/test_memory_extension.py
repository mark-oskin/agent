"""``extensions/memory.py``, ``tools/memory.py`` and ``agentlib/memory.py``: facts kept between conversations."""

from __future__ import annotations

import datetime
import hashlib
import sys
from pathlib import Path

from agentlib import memory as M
from agentlib.session_context import session_scope
from tests.harness import build_test_session

_EXT = Path(__file__).resolve().parent.parent / "extensions" / "memory.py"


def test_facts_are_parsed_dated_and_not_written_twice(tmp_path):
    assert M.parse_facts("NONE") == [] and M.parse_facts("None.\n") == [] and M.parse_facts("I found nothing.") == []
    reply = "Here they are:\n- Tests are run with `uv run pytest`.\n* 2026-01-02: The user prefers tabs.\n3. Short\nnot a fact"
    assert M.parse_facts(reply) == ["Tests are run with `uv run pytest`.", "The user prefers tabs."]
    f = tmp_path / "notes" / "m.md"
    day = datetime.date(2026, 12, 20)
    assert M.append_facts(f, ["The user prefers tabs.", "- the user prefers TABS"], day) == ["The user prefers tabs."]
    assert M.append_facts(f, ["The user prefers tabs.", "Builds run on kk1."], day) == ["Builds run on kk1."]
    assert f.read_text() == "- 2026-12-20: The user prefers tabs.\n- 2026-12-20: Builds run on kk1.\n"
    assert M.facts_in(f.read_text()) == ["The user prefers tabs.", "Builds run on kk1."]
    msg = M.context_message(f, "x" * 500, cap=100)
    assert M.is_context_message(msg) and "the file goes on" in msg["content"] and "x" * 101 not in msg["content"]
    assert "empty so far" in M.context_message(f, "", cap=100)["content"]


def _session(monkeypatch):
    app, sess = build_test_session(monkeypatch, verbose=0)
    sess.execute_line(f"/load {_EXT}")
    ext = sys.modules["repl_ext_" + hashlib.sha256(str(_EXT.resolve()).encode("utf-8")).hexdigest()[:12]]
    asked = []
    replies = []

    def ask(session, prompt):
        asked.append(prompt)
        return replies.pop(0) if replies else "NONE"

    monkeypatch.setattr(ext, "_ask", ask)

    def request(text, tools=0, calls=()):
        sess.messages.append({"role": "user", "content": text})
        for i in range(tools):
            sess.messages.append({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_file", "arguments": {}}}]})
            sess.messages.append({"role": "tool", "tool_name": "read_file", "content": f"result {i}"})
        for name in calls:
            sess.messages.append({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": {}}}]})
            sess.messages.append({"role": "tool", "tool_name": name, "content": "ok"})
        sess.messages.append({"role": "assistant", "content": "Done."})
        return True, "Done."

    monkeypatch.setattr(sess, "_execute_user_request", request)
    return sess, ext, asked, replies


def test_start_loads_the_file_and_saves_at_chosen_moments_only(monkeypatch, tmp_path):
    sess, ext, asked, replies = _session(monkeypatch)
    f = tmp_path / "m.md"
    f.write_text("- 2026-01-01: The user is called Sam.\n")
    assert "memory" not in sess.enabled_toolsets
    out = sess.execute_line(f"/memory start {f}")["output"]
    assert "1 fact" in out and "memory_write" in out and "memory" in sess.enabled_toolsets
    assert M.is_context_message(sess.messages[-1]) and "called Sam" in sess.messages[-1]["content"]

    # An ordinary exchange: nothing is asked of the model.
    sess.execute_line("what is 2 + 2?")
    assert asked == []
    # The user says something to remember: one look, and what it finds is appended with a date.
    replies.append("- The user wants answers in metric units.")
    sess.execute_line("From now on give me metric units.")
    assert len(asked) == 1 and "called Sam" in asked[0] and "metric units" in asked[0] and "2 + 2" in asked[0]
    assert "Memory file " not in asked[0].split("Conversation:")[1]  # the file is not read back as conversation
    assert f.read_text().splitlines()[-1].endswith(": The user wants answers in metric units.")
    # What was looked through is not looked through again.
    sess.execute_line("never mind that last question")
    assert len(asked) == 2 and "metric" not in asked[1].split("Conversation:")[1]
    # Enough tool calls bring a look as well; fewer do not.
    sess.execute_line("/set memory.after_tool_calls 3")
    sess._execute_user_request("read two files", tools=2)
    sess.execute_line("thanks")
    assert len(asked) == 2
    sess._execute_user_request("read another", tools=1)
    sess.execute_line("thanks")
    assert len(asked) == 3
    # The model saved the fact itself: the extension does not ask about the same words.
    sess._execute_user_request("remember that the server is kk1", calls=("memory_write",))
    sess.execute_line("ok")
    assert len(asked) == 3
    assert "Saving new facts to" in sess.execute_line("/memory")["output"]


def test_the_tool_exists_only_while_a_file_is_started(monkeypatch, tmp_path):
    from tools.memory import memory_write

    sess, ext, asked, replies = _session(monkeypatch)
    f = tmp_path / "m.md"
    with session_scope(sess):
        assert "no memory file is in use" in memory_write({"fact": "The user prefers tabs."})
    sess.execute_line(f"/memory start {f}")
    with session_scope(sess):
        assert "Saved to" in memory_write({"fact": "The user prefers tabs."})
        assert "Already in" in memory_write({"text": "the user prefers tabs"})
        assert "one complete sentence" in memory_write({"fact": "tabs"})
    assert f.read_text().count("tabs") == 1
    out = sess.execute_line("/memory stop")["output"]
    assert "no longer saving" in out and "1 fact saved" in out and "memory" not in sess.enabled_toolsets
    with session_scope(sess):
        assert "no memory file is in use" in memory_write({"fact": "The user prefers spaces."})
    assert "no file is started" in sess.execute_line("/memory stop")["output"]


def test_memory_is_saved_before_the_context_goes_and_put_back_after(monkeypatch, tmp_path):
    sess, ext, asked, replies = _session(monkeypatch)
    f = tmp_path / "m.md"
    f.write_text("- 2026-01-01: The user is called Sam.\n")
    sess.execute_line(f"/memory start {f}")
    sess.execute_line("the deploy script lives in ops/deploy.sh")
    assert asked == []
    # /clear: the exchange is looked through first, and then the session is as if new.
    replies.append("- The deploy script is ops/deploy.sh.")
    sess.execute_line("/clear")
    assert len(asked) == 1 and "ops/deploy.sh" in f.read_text()
    assert sess.messages == [] and "memory" not in sess.enabled_toolsets
    assert "No memory file is in use" in sess.execute_line("/memory")["output"]
    sess.execute_line("from now on use tabs")
    assert len(asked) == 1  # nothing is started, so nothing is looked for
    sess.execute_line("/clear")
    sess.execute_line(f"/memory start {f}")
    assert "ops/deploy.sh" in sess.messages[-1]["content"]
    # A summary replaces the context: looked through, then the file goes in after the summary.
    sess.execute_line("the staging host is stg2")
    replies.append("- The staging host is stg2.")
    sess.history_sync()
    sess.messages[:] = [{"role": "system", "content": "Running conversation summary (auto-generated to fit context window):\nx"}, {"role": "user", "content": "go on"}]
    sess.history_compacted()
    assert len(asked) == 2 and "stg2" in f.read_text()
    assert [M.is_context_message(m) for m in sess.messages] == [False, True, False] and "stg2" in sess.messages[1]["content"]
    assert sess._history_mark == 3  # what was put back is not new to the history
    # /quit looks through what is left; /memory load alone never saves.
    sess.execute_line("the port is 8443")
    replies.append("- The service listens on port 8443.")
    sess.execute_line("/quit")
    assert len(asked) == 3 and "8443" in f.read_text()
    other = tmp_path / "other.md"
    other.write_text("- 2026-02-02: Read only.\n")
    assert "is in the conversation" in sess.execute_line(f"/memory load {other}")["output"]
    assert "no such file" in sess.execute_line(f"/memory load {tmp_path / 'missing.md'}")["output"]
    assert sess.execute_line("/memory bogus")["output"].startswith("Usage:")


def test_cleanup_rewrites_in_place_with_a_backup_or_into_another_file(monkeypatch, tmp_path):
    sess, ext, asked, replies = _session(monkeypatch)
    f = tmp_path / "m.md"
    old = "- 2026-01-01: The user prefers tabs.\n- 2026-03-01: The user prefers spaces.\n- 2026-03-02: Uses spaces.\n"
    f.write_text(old)
    replies.append("```\n- 2026-03-02: The user prefers spaces.\n```")
    out = sess.execute_line(f"/memory cleanup {f}")["output"]
    assert "3 facts tidied into 1" in out and f.read_text() == "- 2026-03-02: The user prefers spaces.\n"
    assert (tmp_path / "m.md.bak").read_text() == old
    # Into another file: the first is left alone.
    f.write_text(old)
    replies.append("- 2026-03-02: The user prefers spaces.")
    out2 = tmp_path / "clean.md"
    sess.execute_line(f"/memory cleanup {f} {out2}")
    assert f.read_text() == old and "spaces" in out2.read_text()
    # A reply that lost everything, or grew, changes nothing.
    replies.append("I have cleaned the file.")
    assert "nothing was changed" in sess.execute_line(f"/memory cleanup {f}")["output"]
    replies.append(old + "- 2026-04-01: The user likes green.\n")
    assert "more facts" in sess.execute_line(f"/memory cleanup {f}")["output"]
    assert f.read_text() == old
    assert "/memory load FILE" in __import__("agentlib.repl.command_registry", fromlist=["x"]).format_repl_help(sess)


def test_extension_listeners_go_when_the_extension_is_loaded_again(monkeypatch):
    sess, ext, asked, replies = _session(monkeypatch)
    assert len(sess._repl_extension_listeners) == 3
    sess.execute_line(f"/load {_EXT}")
    assert len(sess._repl_extension_listeners) == 3
