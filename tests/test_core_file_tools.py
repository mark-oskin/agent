"""Core file/shell tools: paging, exact-text edits, exit codes, context budget."""

from __future__ import annotations

import subprocess

from agentlib.tools import builtins as tb
from agentlib.tools import turn_support


def _numbered(tmp_path, n):
    p = tmp_path / "f.txt"
    p.write_text("".join(f"line {i}\n" for i in range(1, n + 1)), encoding="utf-8")
    return str(p)


def test_read_file_small_file_is_returned_exactly(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("a\nb", encoding="utf-8")
    assert tb.read_file(str(p)) == "a\nb"


def test_read_file_pages_long_files(tmp_path):
    path = _numbered(tmp_path, 2500)
    assert tb.read_file(path).endswith("line 2500\n") and "[Showing" not in tb.read_file(path)  # it fits: all of it
    nxt = tb.read_file(path, 1001, 3)
    assert nxt == "line 1001\nline 1002\nline 1003\n[Showing lines 1001-1003 of 2500. To read more, call read_file with offset=1004.]"
    assert tb.read_file(path, -2) == "line 2499\nline 2500\n[Showing lines 2499-2500 of 2500.]"
    assert tb.read_file(path, 9999).startswith("Read error: offset 9999 is past the end")
    first = tb.read_file(_numbered(tmp_path, 6000))  # more lines than one result holds
    assert first.startswith("line 1\n")
    assert first.endswith("[Showing lines 1-5000 of 6000. To read more, call read_file with offset=5001.]")


def test_read_file_respects_character_budget_at_line_boundaries(tmp_path):
    path = _numbered(tmp_path, 100)
    out = tb.read_file(path, max_chars=200)
    body, note = out.rsplit("\n[", 1)
    assert len(body) <= 200 and body.endswith("line " + note.split("-")[1].split(" ")[0])
    assert "call read_file with offset=" in note


def test_edit_file_exact_replacement(tmp_path):
    p = tmp_path / "c.py"
    p.write_text("def f(x):\n    return x * (1 + 2)\n\ndef g(x):\n    return x\n", encoding="utf-8")
    # Regex metacharacters are plain text here.
    assert tb.edit_file(str(p), "x * (1 + 2)", "x * 3") == f"Edited {p}: replaced 1 occurrence."
    assert "return x * 3" in p.read_text()

    before = p.read_text()
    assert "was not found" in tb.edit_file(str(p), "nope", "y")
    many = tb.edit_file(str(p), "return x", "return y")
    assert "appears 2 times" in many and "replace_all" in many
    assert p.read_text() == before
    assert "replaced 2 occurrences" in tb.edit_file(str(p), "return x", "return y", True)
    assert "different spaces" in tb.edit_file(str(p), "  def g(x):  ", "def h(x):")
    assert tb.edit_file(str(p), "", "x").startswith("Edit error: old_text is empty")
    assert tb.edit_file(str(tmp_path / "missing"), "a", "b").startswith("Edit error:")


def test_run_command_reports_exit_code_and_timeout():
    assert tb.run_command("echo hi").endswith("Exit code: 0 (success)")
    failed = tb.run_command("echo oops >&2; exit 3")
    assert "oops" in failed and failed.endswith("Exit code: 3 (failed)")
    assert tb.run_command("sleep 5", timeout=1).startswith("Command error: timed out after 1 seconds")


def test_use_git_output_uses_real_newlines(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    out = tb.use_git({"op": "status", "worktree": str(tmp_path)})
    assert "\\n" not in out
    assert out.splitlines()[-1] == "(exit 0)"


def test_call_python_hides_imports_from_variables():
    out = tb.call_python("import os\nn = 2\nprint(n)")
    assert '"n": 2' in out and "module" not in out
    assert '"action"' not in tb.call_python("this is not python")


def test_edit_file_accepts_common_parameter_names():
    assert turn_support.merge_tool_param_aliases(
        "edit_file", {"path": "p", "old_string": "a", "new_string": "b"}
    ) == {"path": "p", "old_text": "a", "new_text": "b"}


def test_context_window_detection_and_tool_budget(monkeypatch):
    from agentlib.llm.discovery import ollama_context_info_from_show
    from tests.harness import build_test_app

    show = {"model_info": {"x.context_length": 262144}, "parameters": "temperature 1\nnum_ctx   16384"}
    assert ollama_context_info_from_show(show) == (262144, 16384)
    assert ollama_context_info_from_show({}) == (0, 0)

    app = build_test_app(monkeypatch)
    # With no setting, a model gets the whole window it has, whatever its size.
    for size in (262144, 1_048_576, 4_000_000):
        monkeypatch.setattr(app, "detect_ollama_model_context", lambda m, n=size: (n, 0))
        assert app.context_window(None) == (size, size)
    # Small model: use what it has.
    monkeypatch.setattr(app, "detect_ollama_model_context", lambda m: (4096, 0))
    assert app.context_window(None) == (4096, 4096)
    assert app.tool_output_budget(None) == 4096
    # Modelfile fixes num_ctx: trust it, send nothing.
    monkeypatch.setattr(app, "detect_ollama_model_context", lambda m: (262144, 16384))
    assert app.context_window(None) == (16384, None)
    # Unknown: assume a small window and request it, so the assumption is true.
    monkeypatch.setattr(app, "detect_ollama_model_context", lambda m: (0, 0))
    assert app.context_window(None) == (app.FALLBACK_CONTEXT_TOKENS, app.FALLBACK_CONTEXT_TOKENS)
    # An explicit setting wins.
    app.settings.set(("agent", "ollama_context_tokens"), 65536)
    assert app.context_window(None) == (65536, 65536)


def test_num_ctx_is_sent_unless_user_set_it():
    from agentlib.llm.calls import _build_ollama_agent_chat_payload

    kw = dict(model="m", messages=[], think_value=False, native_tools=[], use_native_tools=False)
    assert _build_ollama_agent_chat_payload(request_options={}, num_ctx=8192, **kw)["options"] == {"num_ctx": 8192}
    assert _build_ollama_agent_chat_payload(request_options={"num_ctx": 2048}, num_ctx=8192, **kw)["options"]["num_ctx"] == 2048
    assert "options" not in _build_ollama_agent_chat_payload(request_options={}, num_ctx=None, **kw)


def test_find_files_by_name_and_path(tmp_path):
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules").mkdir()
    for rel in ("src/pkg/app.py", "src/main.py", "README.md", "src/pkg/notes.md", "node_modules/x.py"):
        (tmp_path / rel).write_text("x", encoding="utf-8")
    root = str(tmp_path)
    assert tb.find_files("*.py", root).splitlines() == ["src/main.py", "src/pkg/app.py"]
    assert tb.find_files("readme", root) == "README.md"  # bare word = name contains, any case
    assert tb.find_files("src/**/*.md", root) == "src/pkg/notes.md"
    assert tb.find_files("src/**/*.py", root).splitlines() == ["src/main.py", "src/pkg/app.py"]
    assert tb.find_files("*.rs", root).startswith("No files match")
    limited = tb.find_files("*", root, 2)
    assert len(limited.splitlines()) == 3 and "more files not shown" in limited
    assert tb.find_files("", root).startswith("Find error:")
    assert tb.find_files("*.py", str(tmp_path / "nope")).startswith("Find error:")


def test_task_list_renders_and_points_to_next_step():
    out = tb.task_list(
        [
            {"task": "read the code", "status": "done"},
            {"task": "fix the bug", "status": "in_progress"},
            {"task": "run tests", "status": "pending"},
        ]
    )
    assert out.splitlines() == [
        "Task list (1 of 3 done):",
        "[x] read the code",
        "[>] fix the bug",
        "[ ] run tests",
        "Next: fix the bug",
    ]
    # Forgiving input: plain strings, other key names, status spellings.
    loose = tb.task_list(["a", {"title": "b", "status": "Completed"}, {"content": "c", "done": True}])
    assert loose.splitlines()[1:] == ["[ ] a", "[x] b", "[x] c", "Next: a"]
    assert tb.task_list([{"task": "a", "status": "done"}]).endswith("Give the user the final answer.")
    assert tb.task_list([]).startswith("Task list error")
    assert tb.task_list(None).startswith("Task list error")


def _scripted_session(monkeypatch, responses):
    import json

    from tests.harness import build_test_session

    app, sess = build_test_session(monkeypatch)
    offered: list = []

    def fake_chat(messages, primary_profile=None, enabled_tools=None, verbose=0, **kwargs):
        offered.append(set(enabled_tools or ()))
        return responses.pop(0) if responses else json.dumps({"action": "answer", "answer": "out of script"})

    monkeypatch.setattr(app, "call_ollama_chat", fake_chat)
    app._cached_turn_deps = None
    return app, sess, offered


def test_ask_user_only_offered_when_a_host_can_ask(monkeypatch):
    import json

    ask = json.dumps({"action": "tool_call", "tool": "ask_user", "parameters": {"question": "Which color?"}})
    done = json.dumps({"action": "answer", "answer": "done"})

    # No host hook (one-shot runs, piped input, embedding): the tool is withheld.
    _app, sess, offered = _scripted_session(monkeypatch, [done])
    sess.execute_line("paint it")
    assert offered and "ask_user" not in offered[0] and "find_files" in offered[0]

    # Interactive host: offered, and the reply goes back to the model.
    _app, sess, offered = _scripted_session(monkeypatch, [ask, ask, done])
    asked: list = []
    sess.set_ask_user(lambda q: asked.append(q) or "blue")
    sess.execute_line("paint it")
    assert "ask_user" in offered[0]
    assert asked == ["Which color?", "Which color?"]  # no limit by default, and no dedupe
    results = [m["content"] for m in sess.messages if "The user answered" in str(m.get("content"))]
    assert len(results) == 2 and "blue" in results[0]


def test_ask_user_limit_setting(monkeypatch):
    import json

    ask = json.dumps({"action": "tool_call", "tool": "ask_user", "parameters": {"question": "Which?"}})
    done = json.dumps({"action": "answer", "answer": "done"})
    app, sess, _offered = _scripted_session(monkeypatch, [ask, ask, done])
    app.settings.set(("agent", "max_ask_user"), 1)
    asked: list = []
    sess.set_ask_user(lambda q: asked.append(q) or "a")
    sess.execute_line("go")
    assert asked == ["Which?"]
    assert any("limit of 1 question" in str(m.get("content")) for m in sess.messages)


def test_parameter_names_match_ignoring_case_and_separators():
    m = turn_support.merge_tool_param_aliases
    assert m("grep", {"Pattern": "x", "Ignore-Case": True}) == {"pattern": "x", "ignore_case": True}
    assert m("edit_file", {"Path": "p", "oldText": "a", "NEW_TEXT": "b"}) == {"path": "p", "old_text": "a", "new_text": "b"}
    assert m("grep", {"pattern": "exact", "Pattern": "other"})["pattern"] == "exact"


def test_same_call_repeated_is_stopped(monkeypatch):
    import json

    call = json.dumps({"action": "tool_call", "tool": "grep", "parameters": {"pattern": "zzz_nothing", "path": "."}})
    done = json.dumps({"action": "answer", "answer": "done"})
    _app, sess, _offered = _scripted_session(monkeypatch, [call, call, call, call, done])
    sess.execute_line("look")
    results = [str(m.get("content")) for m in sess.messages if "grep" in str(m.get("content")) or "Grep" in str(m.get("content"))]
    assert sum("Not run again" in r for r in results) == 2  # 3rd and 4th identical calls


def test_broken_tool_call_json_is_salvaged_when_unambiguous(monkeypatch):
    from agentlib import agent_json

    _app, sess, _ = _scripted_session(monkeypatch, [])
    known = frozenset({"grep", "write_file", "find_files"})
    s = agent_json.salvage_broken_tool_call
    # Missing brace and quote after "parameters":
    assert s('{"action":"tool_call","tool":"grep","parameters":pattern":"abc","path":"."}}', known) == {
        "action": "tool_call", "tool": "grep", "parameters": {"pattern": "abc", "path": "."}}
    # Unclosed object; integer value.
    assert s('{"action":"tool_call","tool":"find_files","parameters":{"pattern":"*.py","max_results":5', known)[
        "parameters"] == {"pattern": "*.py", "max_results": 5}
    # Not salvaged: unknown tool, undeclared parameter, missing required parameter, broken string.
    assert s('{"action":"tool_call","tool":"nope","parameters":{"pattern":"x"}', known) is None
    assert s('{"action":"tool_call","tool":"grep","parameters":{"pattern":"x","bogus":1}', known) is None
    assert s('{"action":"tool_call","tool":"grep","parameters":{"path":"."}', known) is None
    assert s('{"action":"tool_call","tool":"write_file","parameters":{"path":"a.txt","content":"unfinished', known) is None


def test_malformed_tool_call_is_retried_not_shown_as_the_answer(monkeypatch, tmp_path):
    import json

    bad = '{"action":"tool_call","tool":"grep","parameters":{"pattern":"x","bogus":[1,2}}'
    good = json.dumps({"action": "answer", "answer": "all done"})
    _app, sess, _ = _scripted_session(monkeypatch, [bad, good])
    out = sess.execute_line("write a file")
    assert out["answer"] == "all done"
    nudges = [str(m.get("content")) for m in sess.messages if m.get("role") == "user"]
    assert any("so nothing was run" in n for n in nudges)

    _app, sess, _ = _scripted_session(monkeypatch, [bad, bad, bad, bad])
    out = sess.execute_line("write a file")
    assert "could not be read" in out["answer"] and "tool_call" not in out["answer"]


def test_salvaged_tool_call_runs(monkeypatch):
    import json

    bad = '{"action":"tool_call","tool":"grep","parameters":pattern":"zzz_nothing_here","path":"."}}'
    _app, sess, _ = _scripted_session(monkeypatch, [bad, json.dumps({"action": "answer", "answer": "ok"})])
    out = sess.execute_line("look")
    assert out["answer"] == "ok"
    assert any("zzz_nothing_here" in str(m.get("content")) and m.get("role") != "assistant" for m in sess.messages)


def test_progress_lines_show_paths_inside_the_working_directory_as_relative(tmp_path, monkeypatch):
    from agentlib.session_context import session_scope
    from agentlib.tools.progress import tool_progress_message

    class S:
        session_cwd = str(tmp_path)

    inside = str(tmp_path / "src" / "main.py")
    assert tool_progress_message("read_file", {"path": inside}).startswith("Tool: read_file path='/")  # no session: unchanged
    with session_scope(S()):
        assert tool_progress_message("read_file", {"path": inside}) == "Tool: read_file path='src/main.py'"
        assert "path='.'" in tool_progress_message("list_directory", {"path": str(tmp_path)})
        assert "path='/etc/hosts'" in tool_progress_message("read_file", {"path": "/etc/hosts"})
        assert "path='notes.txt'" in tool_progress_message("edit_file", {"path": "notes.txt"})
