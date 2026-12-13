"""
Unit-style tests for agent.py's agent loop.

Ollama and most network I/O are mocked; tools like search_web/fetch_page are stubbed
so behavior is deterministic.
"""

from __future__ import annotations

import importlib
import io
import json
import os
from contextlib import redirect_stdout

import pytest

from agentlib import agent_json
from agentlib.agent_json import AgentJsonDeps
from agentlib.coercion import scalar_to_str
from agentlib.skills.loader import expand_skill_artifacts, load_skills_from_dir, safe_path_under_dir
from agentlib.tools.progress import tool_progress_message_with_settings
from agentlib.tools.registry import ToolRegistry
from agentlib.tools import turn_support
from tests.harness import build_test_app, build_test_session, run_main
from agentlib.settings import AgentSettings


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REGISTRY = ToolRegistry(default_tools_dir=os.path.join(PROJECT_DIR, "tools"))
REGISTRY.load_plugin_toolsets(REGISTRY.default_tools_dir)
REGISTRY.register_aliases()
DEPS = AgentJsonDeps(
    all_known_tools=REGISTRY.all_known_tools,
    coerce_enabled_tools=REGISTRY.coerce_enabled_tools,
    merge_tool_param_aliases=turn_support.merge_tool_param_aliases,
)


def parse(raw: str) -> dict:
    return agent_json.parse_agent_json(raw, DEPS)


# --- parse_agent_json / normalization (1–12) ---


def test_safe_path_under_dir_rejects_traversal():
    assert safe_path_under_dir("/a/b/skills", "../../etc/passwd") is None


def test_expand_skill_artifacts_includes_reference(tmp_path):
    refd = tmp_path / "references"
    refd.mkdir(parents=True)
    (refd / "note.txt").write_text("REFBODY", encoding="utf-8")
    meta = {
        "prompt": "base",
        "reference_files": ["references/note.txt"],
        "grounding_commands": ["foo -h"],
    }
    out = expand_skill_artifacts(str(tmp_path), meta, "base")
    assert "base" in out
    assert "REFBODY" in out
    assert "foo -h" in out


def test_grounded_cli_skill_loads_bundled_reference():
    skills = os.path.join(PROJECT_DIR, "skills")
    m = load_skills_from_dir(skills)
    assert "grounded_cli" in m
    p = m["grounded_cli"]["prompt"]
    assert "Bundled reference file: references/grounding_cli_template.md" in p
    assert "Unfamiliar CLI" in p or "grounding" in p.lower()


def test_parse_action_null_with_tool():
    raw = json.dumps({"action": None, "tool": "search_web", "parameters": {"query": "x"}})
    out = parse(raw)
    assert out["action"] == "tool_call"
    assert out["tool"] == "search_web"
    assert out["parameters"]["query"] == "x"


def test_tool_progress_message_includes_useful_params():
    settings = AgentSettings.defaults()
    s1 = tool_progress_message_with_settings("search_web", {"query": "hello world"}, settings=settings)
    assert "query" in s1 and "hello world" in s1
    s2 = tool_progress_message_with_settings("read_file", {"path": "/tmp/x.txt"}, settings=settings)
    assert "path" in s2 and "/tmp/x.txt" in s2
    s3 = tool_progress_message_with_settings(
        "session_command", {"command": "/show thinking"}, settings=settings
    )
    assert "/show thinking" in s3


def test_plugin_toolsets_load_and_route(monkeypatch):
    assert "dev" in REGISTRY.plugin_toolsets
    assert "desktop" in REGISTRY.plugin_toolsets
    # If both are enabled, routing should pick dev for a pytest-y query.
    enabled_toolsets = {"dev", "desktop"}
    active = REGISTRY.route_active_toolsets_for_request("please run pytest", enabled_toolsets)
    assert "dev" in active


def test_tools_dir_override_loads_plugins(tmp_path, monkeypatch):
    from agentlib.tools.registry import ToolRegistry

    tdir = tmp_path / "tools"
    tdir.mkdir()
    (tdir / "x.py").write_text(
        "def hi(params):\n"
        "    return 'hi'\n"
        "TOOLSET = {\n"
        "  'name': 'xset',\n"
        "  'description': 'x',\n"
        "  'triggers': ['hi'],\n"
        "  'tools': [{'id':'x_hi','description':'hi','aliases':['hi'], 'handler': hi}],\n"
        "}\n",
        encoding="utf-8",
    )
    project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    reg = ToolRegistry(default_tools_dir=os.path.join(project_dir, "tools"))
    reg.load_plugin_toolsets(str(tdir))
    reg.register_aliases()
    assert "xset" in reg.plugin_toolsets
    assert "x_hi" in reg.plugin_tool_handlers


def test_ollama_request_think_value_gpt_oss_defaults_to_medium(monkeypatch):
    from agentlib.app import default_app

    app = default_app()
    app.settings = AgentSettings.defaults()
    app.settings.set(("ollama", "model"), "gpt-oss:20b")
    app.settings.set_from_text("thinking", "on")
    assert app.ollama_request_think_value() == "medium"
    app.settings.set_from_text("thinking", "high")
    assert app.ollama_request_think_value() == "high"


def test_ollama_request_think_value_follows_the_thinking_setting(monkeypatch):
    from agentlib.app import default_app

    app = default_app()
    app.settings = AgentSettings.defaults()
    assert app.ollama_request_think_value() is False  # off by default
    app.settings.set_from_text("thinking", "on")
    assert app.ollama_request_think_value() is True
    app.settings.set_from_text("thinking", "low")
    assert app.ollama_request_think_value() == "low"
    app.settings.set(("agent", "thinking"), True)  # a hand-edited prefs file
    assert app.ollama_request_think_value() is True


def test_show_thinking_prints_reasoning_between_markers(monkeypatch, capsys):
    from agentlib.app import default_app
    from agentlib.sink import reset_cli_answer_display

    app = default_app()
    app.settings = AgentSettings.defaults()
    reset_cli_answer_display()
    lines = [
        json.dumps({"message": {"thinking": "Let's do that."}, "done": False}),
        json.dumps({"message": {"content": "final answer"}, "done": True}),
    ]
    app.merge_stream_message_chunks(iter(lines), stream_chunks=False)
    cap = capsys.readouterr()
    assert cap.err == "[Thinking]\nLet's do that.\n[Done thinking]\n"
    assert cap.out == "final answer\n"

    app.settings.set(("agent", "show_thinking"), False)
    app.merge_stream_message_chunks(iter(lines), stream_chunks=False)
    assert capsys.readouterr().err == ""


def test_parse_action_string_null_with_tool():
    raw = '{"action": "null", "tool": "read_file", "parameters": {"path": "/tmp/a"}}'
    out = parse(raw)
    assert out["action"] == "tool_call"
    assert out["tool"] == "read_file"


def test_parse_content_promoted_to_answer():
    raw = json.dumps({"content": "hello", "action": None})
    out = parse(raw)
    assert out["action"] == "answer"
    assert out["answer"] == "hello"
    assert "content" not in out


def test_execute_line_fork_invokes_hook(monkeypatch):
    """`/fork` must work via execute_line (e.g. session_command), not only when the TUI intercepts typing."""
    _, session = build_test_session(monkeypatch)
    calls = []

    def fork_hook(name, cmds=None):
        calls.append((name, list(cmds or [])))
        return {"type": "fork", "ok": True}

    session.python_fork_agent = fork_hook
    r = session.execute_line('/fork LaneZ "a,b"')
    assert r.get("type") == "command"
    assert calls == [("LaneZ", ["a", "b"])]
    assert "ok" in (r.get("output") or "").lower()


def test_execute_line_fork_background_invokes_hook(monkeypatch):
    _, session = build_test_session(monkeypatch)
    calls = []

    def bg_hook(name, cmds=None):
        calls.append((name, list(cmds or [])))
        return {"type": "fork", "ok": True}

    session.python_fork_background_agent = bg_hook
    r = session.execute_line("/fork_background Worker hello")
    assert r.get("type") == "command"
    assert calls == [("Worker", ["hello"])]


def test_execute_line_with_emit_sink_captures_slash_help_text(monkeypatch):
    """Delegating hosts merge this capture into command output (see agent_tui _python_delegate_bridge)."""
    from agentlib.sink import emit_sink_scope, sink_delegate_capture_append

    _, session = build_test_session(monkeypatch)
    buf: list[str] = []

    def emit(ev):
        sink_delegate_capture_append(ev, buf)

    with emit_sink_scope(emit):
        r = session.execute_line("/help")
    assert r.get("type") == "command"
    cap = "".join(buf)
    assert "/help" in cap or "/quit" in cap
    merged = (r.get("output") or "").strip() or cap.rstrip()
    assert "/help" in merged or "quit" in merged.lower()


def test_parse_tool_top_level_run_command():
    raw = json.dumps({"action": "run_command", "command": "echo hi"})
    out = parse(raw)
    assert out["action"] == "tool_call"
    assert out["tool"] == "run_command"
    assert "echo hi" in out["parameters"].get("command", "")


def test_parse_tool_top_level_run_applescript_script():
    raw = json.dumps({"action": "run_applescript", "script": 'tell application "Mail" to return 1'})
    out = parse(raw)
    assert out["action"] == "tool_call"
    assert out["tool"] == "run_applescript"
    assert "Mail" in out["parameters"].get("script", "")


def test_parse_run_applescript_fallback_when_outer_json_invalid():
    """Recover script when json.loads fails but ``"script": "…"`` is parseable by the string scanner."""
    inner = 'tell application "Mail" to get subject of message 1 of inbox'
    raw = (
        '{"action":"run_applescript","parameters":{"script":"'
        + inner.replace("\\", "\\\\").replace('"', '\\"')
        + '"},EXTRA_BAD'
    )
    out = parse(raw)
    assert out["action"] == "tool_call"
    assert out["tool"] == "run_applescript"
    assert inner in out["parameters"].get("script", "")


def test_parse_write_file_fallback_when_json_truncated_mid_content():
    """Recover write_file when output ends inside the ``content`` string (truncated stream)."""
    path = "/tmp/out_trunc.txt"
    body = 'print("hello")\n# no closing quote or braces for json'
    raw = (
        '{"action":"write_file","parameters":{"path":"'
        + path.replace("\\", "\\\\").replace('"', '\\"')
        + '","content":"'
        + body.replace("\\", "\\\\").replace('"', '\\"')
    )
    agent_json.consume_last_json_parse_note()
    out = parse(raw)
    assert out["action"] == "tool_call"
    assert out["tool"] == "write_file"
    assert out["parameters"]["path"] == path
    assert out["parameters"]["content"] == body
    note = agent_json.consume_last_json_parse_note()
    assert note is not None and "write_file" in note.lower()


def test_parse_plain_text_answer_does_not_set_recovery_note():
    agent_json.consume_last_json_parse_note()
    out = parse("Just say hello.")
    assert out["action"] == "answer"
    assert agent_json.consume_last_json_parse_note() is None


def test_parse_unusable_json_sets_recovery_note():
    agent_json.consume_last_json_parse_note()
    out = parse("{ not valid json")
    assert out["action"] == "answer"
    note = agent_json.consume_last_json_parse_note()
    assert note is not None and "plain-text" in note.lower()


def test_parse_python_code_fragment_no_json_warning():
    """Truncated Python (e.g. f-string ``{count}``) must not trigger JSON parse warnings."""
    raw = (
        '{count}")\n'
        "    except FileNotFoundError:\n"
        '        print(f"Error: file \'{filepath}\' not found.", file=sys.stderr)\n'
        '        sys.exit(1)\n\n'
        'if __name__ == "__main__":\n'
        "    count_words(sys.argv[1])\n"
        "```"
    )
    agent_json.consume_last_json_parse_note()
    out = parse(raw)
    assert out["action"] == "answer"
    assert agent_json.consume_last_json_parse_note() is None


def test_parse_call_python_malformed_json_from_debug_log():
    """Recover call_python only when extracted code compiles."""
    raw = (
        '{"action":"call_python","parameters":{"code":"import re\\nimport sys\\n\\n'
        'def count_words(filepath):\\n    \\"\\"\\"Reads a file.\\"\\"\\"\\n    try:\\n'
        "        with open(filepath, 'r', encoding='utf-8') as f:\\le:\\n"
        '            text = f.read()\\n    except FileNotFoundError:\\n'
        '        print(f\\\\\\"Error\\\\\\", file=sys.stderr)\\n'
        '\\n    count_words(sys.argv[1])\\n"}}\n}'
    )
    agent_json.consume_last_json_parse_note()
    out = parse(raw)
    # Incomplete recovered script must not run as call_python.
    assert out["action"] != "tool_call" or out.get("tool") != "call_python"


def test_parse_call_python_prose_in_code_becomes_answer():
    """Valid JSON with prose inside code must not execute call_python."""
    raw = (
        '{"action": "tool_call", "tool": "call_python", "parameters": {"code": '
        '"import sys\\ndef main():\\n    pass  # you need to escape the newline properly."}}'
    )
    agent_json.consume_last_json_parse_note()
    out = parse(raw)
    assert out["action"] == "answer"
    assert "you need to escape" in out.get("answer", "")
    note = agent_json.consume_last_json_parse_note()
    assert note is not None and "call_python" in note.lower()


def test_prefer_display_answer_uses_markdown_block():
    from agentlib.tools.python_validate import prefer_display_answer

    raw = (
        "Here is a script.\n\n```python\nimport sys\nprint('ok')\n```\n"
        '{"action":"tool_call","tool":"call_python","parameters":{"code":"import sys\\n"}}'
    )
    out = prefer_display_answer("import sys\\n", raw)
    assert "Here is a script" in out
    assert "import sys" in out
    assert "print('ok')" in out
    assert "\\n" not in out or out.count("\n") > 2


def test_answer_looks_like_garbled_tool_output_samples():
    """Inline samples of the broken JSON/code fragments weak models emit as an "answer"."""
    from agentlib.tools.python_validate import answer_looks_like_garbled_tool_output

    garbled = [
        # Literal \\n escapes, no real newlines: truncated JSON string body holding code.
        "import sys\\nprint('ok')\\nif __name__ == '__main__':\\n    main()",
        # Stray brace + closing paren fragment.
        "{'code')",
        # Tail of a JSON string body.
        'print(\'done\')"\\n}',
        # Escaped newline followed by an indented Python keyword.
        "try:\n    run()\\n    except Exception:\n    pass",
    ]
    for sample in garbled:
        assert answer_looks_like_garbled_tool_output(sample), sample

    for ok in ("", "The answer is 4.", "Here is the script:\n\nimport sys\nprint('ok')\n"):
        assert not answer_looks_like_garbled_tool_output(ok), ok


def test_parse_use_git_top_level_op_and_worktree():
    raw = json.dumps(
        {
            "action": "use_git",
            "op": "status",
            "worktree": "/tmp",
        }
    )
    out = parse(raw)
    assert out["tool"] == "use_git"
    assert out["parameters"].get("op") == "status"
    assert out["parameters"].get("worktree") == "/tmp"


def test_parse_agent_json_literal_newlines_inside_answer():
    """Many models emit RFC-invalid JSON with literal control chars inside quoted strings."""
    raw = '{"action":"answer","answer":"Line A\nLine B"}'.replace("\\n", "\n")
    assert "\n" in raw and "\\n" not in raw
    out = parse(raw)
    assert out["action"] == "answer"
    assert "Line A" in out["answer"] and "Line B" in out["answer"]


def test_parse_agent_json_unicode_quote_delimiters():
    """Unicode smart quotes occasionally wrap JSON keys/strings."""
    raw = "{\u201caction\u201d:\u201canswer\u201d,\u201canswer\u201d:\u201chi\u201d}"
    out = parse(raw)
    assert out["action"] == "answer"
    assert out["answer"] == "hi"


def test_merge_tool_param_aliases_use_git():
    p = turn_support.merge_tool_param_aliases(
        "use_git", {"operation": "log", "cwd": "/tmp/proj", "m": "hi"}
    )
    assert p.get("op") == "log"
    assert p.get("worktree") == "/tmp/proj"
    assert p.get("message") == "hi"


def test_merge_tool_param_aliases_search():
    p = turn_support.merge_tool_param_aliases("search_web", {"q": "abc"})
    assert p["query"] == "abc"


def test_merge_tool_param_aliases_write_file_body():
    p = turn_support.merge_tool_param_aliases("write_file", {"path": "x.txt", "body": "hello"})
    assert p["path"] == "x.txt"
    assert p["content"] == "hello"


def test_ensure_tool_defaults_search_query_from_user():
    p = turn_support.ensure_tool_defaults("search_web", {}, "hello world")
    assert p["query"] == "hello world"


def test_is_tool_result_weak_requires_url_for_search_sections():
    weak = turn_support.is_tool_result_weak_for_dedup("[Web results]\nTitle: x\nSnippet: y")
    assert weak is True


def test_context_window_manager_summarizes_when_over_budget(monkeypatch):
    from agentlib.context.compaction import maybe_compact_context_window

    settings = AgentSettings.defaults()
    settings.set(("agent", "context_tokens"), 200)

    def fake_summary(**kwargs):  # noqa: ARG001
        return "SUMMARY: keep constraints + decisions."

    msgs = [{"role": "system", "content": "system rules here"}]
    # Build enough content to exceed the budget.
    for i in range(20):
        msgs.append({"role": "user", "content": f"u{i} " + ("x" * 60)})
        msgs.append({"role": "assistant", "content": f"a{i} " + ("y" * 60)})

    out = maybe_compact_context_window(
        msgs,
        user_query="do thing",
        primary_profile=None,
        verbose=0,
        context_cfg=None,
        settings_get_bool=settings.get_bool,
        settings_get_int=settings.get_int,
        call_hosted_chat_plain=lambda *_a, **_k: "",
        call_ollama_plaintext=lambda *_a, **_k: "",
        ollama_model="x",
        summarize_conversation_fn=fake_summary,
    )
    # Should have inserted a running summary system message and shortened history.
    assert any(
        m.get("role") == "system"
        and isinstance(m.get("content"), str)
        and m["content"].startswith("Running conversation summary")
        for m in out
        if isinstance(m, dict)
    )
    assert len(out) < len(msgs)
    # Tail should remain (by content markers).
    tail_contents = [m.get("content") for m in out[-4:] if isinstance(m, dict)]
    assert any(isinstance(c, str) and "u19" in c for c in tail_contents)


def test_context_manager_prefs_applied_without_env(monkeypatch):
    from agentlib.context.compaction import maybe_compact_context_window

    settings = AgentSettings.defaults()

    def fake_summary(**kwargs):  # noqa: ARG001
        return "SUMMARY"

    msgs = [{"role": "system", "content": "sys"}]
    for i in range(12):
        msgs.append({"role": "user", "content": "x" * 80})
        msgs.append({"role": "assistant", "content": "y" * 80})
    out = maybe_compact_context_window(
        msgs,
        user_query="q",
        primary_profile=None,
        verbose=0,
        context_cfg={"enabled": True, "tokens": 200, "trigger_frac": 0.5, "target_frac": 0.4, "keep_tail_messages": 4},
        settings_get_bool=settings.get_bool,
        settings_get_int=settings.get_int,
        call_hosted_chat_plain=lambda *_a, **_k: "",
        call_ollama_plaintext=lambda *_a, **_k: "",
        ollama_model="x",
        summarize_conversation_fn=fake_summary,
    )
    assert len(out) < len(msgs)


def test_enrich_search_query_adds_year_for_current(monkeypatch):
    from datetime import date as real_date
    import agentlib.tools.websearch as websearch
    from agentlib.tools.websearch import enrich_search_query_for_present_day

    class FakeDate(real_date):
        @classmethod
        def today(cls):
            return real_date(2026, 4, 17)

    monkeypatch.setattr(websearch.datetime, "date", FakeDate)
    q = enrich_search_query_for_present_day("current widget specs", settings=AgentSettings.defaults())
    assert "2026" in q


# --- progress heartbeats (stderr) ---


def test_agent_progress_prints_to_stderr_when_enabled(monkeypatch, capsys):
    app = build_test_app(monkeypatch)
    app.settings = AgentSettings.defaults()
    app.settings.set(("agent", "quiet"), False)
    app.settings.set(("agent", "progress"), True)
    app.agent_progress("hello")
    err = capsys.readouterr().err
    assert "→" in err
    assert "hello" in err


def test_agent_progress_silent_when_quiet(monkeypatch, capsys):
    app = build_test_app(monkeypatch)
    app.settings = AgentSettings.defaults()
    app.settings.set(("agent", "quiet"), True)
    app.agent_progress("hello")
    assert capsys.readouterr().err == ""


def test_agent_progress_silent_when_progress_off(monkeypatch, capsys):
    app = build_test_app(monkeypatch)
    app.settings = AgentSettings.defaults()
    app.settings.set(("agent", "quiet"), False)
    app.settings.set(("agent", "progress"), False)
    app.agent_progress("hello")
    assert capsys.readouterr().err == ""


def test_apply_cli_primary_model_ollama_sets_setting(monkeypatch):
    from agentlib.app import default_app
    from agentlib.llm.profile import default_primary_llm_profile

    app = default_app()
    app.settings = AgentSettings.defaults()
    app.settings.set(("ollama", "model"), "before")
    p = default_primary_llm_profile()
    p2 = app.apply_cli_primary_model("after", p)
    assert p2 is p
    assert app.settings.get_str(("ollama", "model"), "") == "after"


def test_apply_cli_primary_model_hosted_replaces_model_only(monkeypatch):
    from agentlib.app import default_app
    from agentlib.llm.profile import LlmProfile

    app = default_app()
    app.settings = AgentSettings.defaults()
    app.settings.set(("ollama", "model"), "ollama-unchanged")
    h = LlmProfile(
        backend="hosted",
        base_url="https://api.example.com/v1",
        model="old-hosted",
        api_key="sk-test",
    )
    h2 = app.apply_cli_primary_model("new-hosted", h)
    assert h2.model == "new-hosted"
    assert app.settings.get_str(("ollama", "model"), "") == "ollama-unchanged"


# --- main() loop / gates (13–30) ---


def test_main_simple_answer_no_web(monkeypatch):
    out = run_main(
        monkeypatch,
        ["hello"],
        [
            json.dumps({"action": "answer", "answer": "first"}),
            json.dumps({"action": "answer", "answer": "final"}),
        ],
        route_web=None,
        route_after_answer=None,
    )
    # Web verification is off by default: the first answer stands, with no review call.
    assert out == "first"


def test_main_simple_answer_reviewed_when_web_verification_on(monkeypatch):
    out = run_main(
        monkeypatch,
        ["hello"],
        [
            json.dumps({"action": "answer", "answer": "first"}),
            json.dumps({"action": "answer", "answer": "final"}),
        ],
        web_verification=True,
    )
    assert out == "final"


def test_no_web_skips_fetch_page_requirement(monkeypatch):
    out = run_main(
        monkeypatch,
        ["What is a mutex?"],
        [
            json.dumps({"action": "answer", "answer": "first"}),
            json.dumps({"action": "answer", "answer": "final"}),
        ],
        web_verification=True,
    )
    assert out == "final"


def test_web_required_allows_answer_after_strong_search(monkeypatch):
    """Web gate requires a successful fetch_page before finalizing."""
    out = run_main(
        monkeypatch,
        ["q"],
        [
            json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q"}}),
            json.dumps({"action": "tool_call", "tool": "fetch_page", "parameters": {"url": "https://u.test"}}),
            json.dumps({"action": "answer", "answer": "done"}),
        ],
        route_web="q",
        route_after_answer=None,
        stub_search_web=lambda q: "[Web results]\nLink: https://u.test\nTitle: t\nSnippet: s\n",
        stub_fetch_page=lambda url: f"Fetched URL: {url}\nFinal URL: {url}\n\nbody",
    )
    assert out == "done"


def test_web_required_blocks_non_answer_that_requests_more_search(monkeypatch):
    """
    If web verification is required and we already have URL-backed results, the model must not
    'answer' with a non-answer that just says it needs to search again.
    """
    out = run_main(
        monkeypatch,
        ["q"],
        [
            json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q"}}),
            json.dumps(
                {
                    "action": "answer",
                    "answer": (
                        "The search results do not state the answer. "
                        "I need to perform a more specific search to confirm."
                    ),
                }
            ),
            json.dumps({"action": "tool_call", "tool": "fetch_page", "parameters": {"url": "https://u.test"}}),
            json.dumps({"action": "answer", "answer": "ok"}),
        ],
        route_web="q",
        route_after_answer=None,
        stub_search_web=lambda q: "[Web results]\nLink: https://u.test\nTitle: t\nSnippet: s\n",
        stub_fetch_page=lambda url: f"Fetched URL: {url}\nFinal URL: {url}\n\nbody",
    )
    assert out == "ok"


def test_web_required_blocks_deflection_answer_and_forces_fetch(monkeypatch):
    """
    If web verification is required and we already have URL-backed results, the model must not
    'answer' by punting to 'visit a website'. It should fetch_page and verify.
    """
    out = run_main(
        monkeypatch,
        ["q"],
        [
            json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q"}}),
            json.dumps(
                {
                    "action": "answer",
                    "answer": (
                        "I am unable to provide a definitive answer based solely on the provided search snippets. "
                        "For the most accurate and up-to-date information, please visit the official White House website."
                    ),
                }
            ),
            json.dumps({"action": "tool_call", "tool": "fetch_page", "parameters": {"url": "https://whitehouse.gov/"}}),
            json.dumps({"action": "answer", "answer": "ok"}),
        ],
        route_web="q",
        route_after_answer=None,
        stub_search_web=lambda q: "[Web results]\nLink: https://whitehouse.gov/\nTitle: The White House\nSnippet: s\n",
        stub_fetch_page=lambda url: f"Fetched URL: {url}\nFinal URL: {url}\n\nbody",
    )
    assert out == "ok"


def test_web_required_blocks_markup_not_informative_answer(monkeypatch):
    """
    If web is required, a fetch_page that returns mostly markup is not a reason to stop with an 'answer'
    that just says the page didn't contain the fact.
    """
    out = run_main(
        monkeypatch,
        ["q"],
        [
            json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q"}}),
            json.dumps({"action": "tool_call", "tool": "fetch_page", "parameters": {"url": "https://whitehouse.gov/live/"}}),
            json.dumps(
                {
                    "action": "answer",
                    "answer": (
                        "The fetched content is primarily code and schema markup and does not contain the current name."
                    ),
                }
            ),
            json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q2"}}),
            json.dumps({"action": "tool_call", "tool": "fetch_page", "parameters": {"url": "https://u.test"}}),
            json.dumps({"action": "answer", "answer": "ok"}),
        ],
        route_web="q",
        route_after_answer=None,
        stub_search_web=lambda q: "[Web results]\nLink: https://whitehouse.gov/live/\nTitle: t\nSnippet: s\n",
        stub_fetch_page=lambda url: f"Fetched URL: {url}\nFinal URL: {url}\n\n<body>...</body>",
    )
    assert out == "ok"


def test_web_required_allows_clarifying_question_without_fetch(monkeypatch):
    """
    Under web_required, the agent may still answer with a clarifying question when the user request is ambiguous.
    """
    out = run_main(
        monkeypatch,
        ["q"],
        [
            json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q"}}),
            json.dumps({"action": "answer", "answer": "Which country do you mean?"}),
        ],
        route_web="q",
        route_after_answer=None,
        stub_search_web=lambda q: "[Web results]\nLink: https://u.test\nTitle: t\nSnippet: s\n",
    )
    assert out.strip() == "Which country do you mean?"


def test_web_required_blocks_answer_saying_fetch_was_unhelpful(monkeypatch):
    """
    If web is required, an 'answer' that only reports fetch_page returned CSS/markup and no facts
    should be rejected and the agent should keep searching/fetching.
    """
    out = run_main(
        monkeypatch,
        ["q"],
        [
            json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q"}}),
            json.dumps({"action": "tool_call", "tool": "fetch_page", "parameters": {"url": "https://u.bad"}}),
            json.dumps(
                {
                    "action": "answer",
                    "answer": "The content fetched is mostly CSS styling information and contains no factual text.",
                }
            ),
            json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q2"}}),
            json.dumps({"action": "tool_call", "tool": "fetch_page", "parameters": {"url": "https://u.test"}}),
            json.dumps({"action": "answer", "answer": "ok"}),
        ],
        route_web="q",
        route_after_answer=None,
        stub_search_web=lambda q: "[Web results]\nLink: https://u.bad\nTitle: t\nSnippet: s\n",
        stub_fetch_page=lambda url: f"Fetched URL: {url}\nFinal URL: {url}\n\n<body>...</body>",
    )
    assert out == "ok"


def test_search_web_with_fetch_top_n_runs(monkeypatch):
    out = run_main(
        monkeypatch,
        ["q"],
        [
            json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q", "fetch_top_n": 2}}),
            json.dumps({"action": "answer", "answer": "ok"}),
        ],
        route_web="q",
        route_after_answer=None,
        stub_search_web_fetch_top=lambda q: "[Web results]\n- t\n  https://u.test\n\n[Fetched excerpts]\n1. t\n   https://u.test\n   Excerpt: hi",
    )
    assert out == "ok"


def test_refusal_gate_forces_tool_call_when_tools_exist(monkeypatch):
    """
    If the model answers with a canned "can't access" refusal even though a relevant tool is enabled,
    the runtime should force a follow-up step requiring a tool_call.
    """
    out = run_main(
        monkeypatch,
        ["q"],
        [
            json.dumps({"action": "answer", "answer": "I cannot directly access or modify your files."}),
            json.dumps(
                {
                    "action": "tool_call",
                    "tool": "write_file",
                    "parameters": {"path": "x.txt", "content": "hi"},
                }
            ),
            json.dumps({"action": "answer", "answer": "done"}),
        ],
        route_web=None,
        route_after_answer=None,
        stub_write_file=lambda p, c: "ok",
    )
    assert out == "done"


def test_web_required_blocks_curl_run_command(monkeypatch):
    responses = [
        json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q"}}),
        json.dumps(
            {
                "action": "tool_call",
                "tool": "run_command",
                "parameters": {"command": "curl -s https://example.com"},
            }
        ),
        json.dumps({"action": "tool_call", "tool": "fetch_page", "parameters": {"url": "https://example.com"}}),
        json.dumps({"action": "answer", "answer": "ok"}),
    ]
    out = run_main(
        monkeypatch,
        ["q"],
        responses,
        route_web="q",
        route_after_answer=None,
        stub_search_web=lambda q: "[Web results]\nLink: https://example.com\nTitle: t\nSnippet: s\n",
        stub_fetch_page=lambda url: f"Fetched URL: {url}\nFinal URL: {url}\n\nx",
        stub_run_command=lambda cmd: pytest.fail(f"run_command should not run curl: {cmd}"),
    )
    assert out == "ok"


def test_web_weak_search_triggers_retry_then_answer(monkeypatch):
    responses = [
        json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q"}}),
        json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q2"}}),
        json.dumps({"action": "tool_call", "tool": "fetch_page", "parameters": {"url": "https://u.test"}}),
        json.dumps({"action": "answer", "answer": "ok"}),
    ]
    calls = {"n": 0}

    def sw(q):
        calls["n"] += 1
        if calls["n"] == 1:
            return "[Web results]\nno urls here"
        return "[Web results]\nLink: https://u.test\nTitle: t\nSnippet: s\n"

    out = run_main(
        monkeypatch,
        ["q"],
        responses,
        route_web="q",
        route_after_answer=None,
        stub_search_web=sw,
        stub_fetch_page=lambda url: f"Fetched URL: {url}\nFinal URL: {url}\n\nz",
    )
    assert out == "ok"


def test_web_required_allows_answer_after_fetch_page_even_if_search_was_weak(monkeypatch):
    """
    When web verification is required, a successful fetch_page should count as verification too.
    This avoids step-limit loops when search_web is thin/blocked but fetch_page succeeds.
    """
    responses = [
        json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q"}}),
        json.dumps({"action": "tool_call", "tool": "fetch_page", "parameters": {"url": "https://u.test"}}),
        json.dumps({"action": "answer", "answer": "ok"}),
    ]
    out = run_main(
        monkeypatch,
        ["q"],
        responses,
        route_web="q",
        route_after_answer=None,
        stub_search_web=lambda q: "[Web results]\nno urls here",
        stub_fetch_page=lambda url: f"Fetched URL: {url}\nFinal URL: {url}\n\nbody",
    )
    assert out == "ok"


def test_malformed_action_recovered(monkeypatch):
    out = run_main(
        monkeypatch,
        ["q"],
        [
            json.dumps({"action": None, "note": "incomplete"}),
            json.dumps({"action": "answer", "answer": "fixed"}),
        ],
        route_web=None,
        route_after_answer=None,
    )
    assert out == "fixed"


def test_deliverable_blocks_answer_until_read_file(monkeypatch):
    # Avoid trailing-newline ambiguity between JSON text and Python triple-quoted strings.
    doc = ("# Title\n" + ("paragraph\n" * 200)).rstrip("\n")
    responses = [
        json.dumps(
            {
                "action": "tool_call",
                "tool": "write_file",
                "parameters": {"path": "out.md", "content": doc},
            }
        ),
        json.dumps({"action": "answer", "answer": "synopsis only"}),
        json.dumps({"action": "tool_call", "tool": "read_file", "parameters": {"path": "out.md"}}),
        json.dumps({"action": "answer", "answer": doc}),
    ]

    def wf(path, content):
        assert path == "out.md"
        return "File out.md written successfully."

    def rf(path):
        assert path == "out.md"
        return doc

    out = run_main(
        monkeypatch,
        ["Write a two page document about X. Write the document."],
        responses,
        route_web=None,
        route_after_answer=None,
        stub_write_file=wf,
        stub_read_file=rf,
    )
    assert out == doc


def test_deliverable_short_answer_after_read_file_rejected(monkeypatch):
    doc = ("LINE\n" * 400).rstrip("\n")
    responses = [
        json.dumps(
            {
                "action": "tool_call",
                "tool": "write_file",
                "parameters": {"path": "out.md", "content": doc},
            }
        ),
        json.dumps({"action": "tool_call", "tool": "read_file", "parameters": {"path": "out.md"}}),
        json.dumps({"action": "answer", "answer": "too short"}),
        json.dumps({"action": "answer", "answer": doc}),
    ]

    def wf(path, content):
        return "ok"

    def rf(path):
        return doc

    out = run_main(
        monkeypatch,
        ["Write a document about X. Write the document."],
        responses,
        route_web=None,
        route_after_answer=None,
        stub_write_file=wf,
        stub_read_file=rf,
    )
    assert out == doc


def test_router_after_answer_forces_search(monkeypatch):
    out = run_main(
        monkeypatch,
        ["plain"],
        [
            json.dumps({"action": "answer", "answer": "guess"}),
            json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q"}}),
            json.dumps({"action": "answer", "answer": "final"}),
        ],
        route_web=None,
        route_after_answer="verify-q",
        stub_search_web=lambda q: "[Web results]\nLink: https://a.test\nTitle: t\nSnippet: s\n",
    )
    assert out == "final"


def test_unknown_tool_returns_error_string_in_conversation(monkeypatch):
    """Unknown tool name should produce a tool result the model can see."""
    responses = [
        json.dumps({"action": "tool_call", "tool": "nope", "parameters": {}}),
        json.dumps({"action": "answer", "answer": "recovered"}),
    ]
    out = run_main(monkeypatch, ["q"], responses)
    assert out == "recovered"


def test_duplicate_tool_call_skipped(monkeypatch):
    responses = [
        json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "same"}}),
        json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "same"}}),
        json.dumps({"action": "answer", "answer": "done"}),
    ]
    calls = {"c": 0}

    def sw(q):
        calls["c"] += 1
        return "[Web results]\nLink: https://x.test\nTitle: t\nSnippet: s\n"

    out = run_main(monkeypatch, ["q"], responses, route_web=None, stub_search_web=sw)
    assert out == "done"
    assert calls["c"] == 1


def test_duplicate_weak_search_web_skipped(monkeypatch):
    """Weak URL-less results must still dedupe identical search_web parameters."""
    responses = [
        json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "same"}}),
        json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "same"}}),
        json.dumps({"action": "answer", "answer": "done"}),
    ]
    calls = {"c": 0}

    def sw(q):
        calls["c"] += 1
        return "[Web results]\nTitle: t\nSnippet: no link here\n"

    out = run_main(monkeypatch, ["q"], responses, route_web=None, stub_search_web=sw)
    assert out == "done"
    assert calls["c"] == 1


def test_write_file_error_does_not_set_deliverable_path(monkeypatch):
    responses = [
        json.dumps({"action": "answer", "answer": "x"}),
        json.dumps(
            {
                "action": "tool_call",
                "tool": "write_file",
                "parameters": {"path": "bad", "content": "c"},
            }
        ),
        json.dumps({"action": "answer", "answer": "final"}),
    ]

    def wf(path, content):
        return "Write error: boom"

    out = run_main(
        monkeypatch,
        ["Write a document. Write the document."],
        responses,
        stub_write_file=wf,
    )
    assert out == "final"


def test_fetch_page_prefix_contains_urls(monkeypatch):
    import requests

    class Resp:
        status_code = 200
        url = "https://example.com/there"
        text = "<html><body>Hi</body></html>"
        content = b""

        def raise_for_status(self):
            return None

    def fake_get(url, **kwargs):  # noqa: ARG001
        assert "example.com" in url
        return Resp()

    monkeypatch.setattr(requests, "get", fake_get)
    from agentlib.tools import builtins as tool_builtins

    out = tool_builtins.fetch_page("https://example.com/here")
    assert "Fetched URL:" in out
    assert "Final URL:" in out
    assert "https://example.com/there" in out


def test_fetch_page_prefers_readability_article_body(monkeypatch):
    """fetch_page uses readability extraction (not naive tag-strip) when possible."""
    import requests

    html = """<!DOCTYPE html><html><head><title>Article Title</title></head><body>
<div id="nav">Skip Nav Alpha Beta Gamma Delta</div>
<article class="story"><h1>Headline</h1><p>Unique body sentence for readability test.</p></article>
</body></html>"""

    class Resp:
        status_code = 200
        url = "https://example.com/story"
        text = html
        content = b""

        def raise_for_status(self):
            return None

    monkeypatch.setattr(requests, "get", lambda url, **kwargs: Resp())
    from agentlib.tools import builtins as tool_builtins

    out = tool_builtins.fetch_page("https://example.com/story")
    assert "Unique body sentence for readability test." in out
    assert "Title: Article Title" in out


def test_normalize_fetch_urls_order_and_dedupe():
    from agentlib.tools.turn_support import normalize_fetch_urls

    u = normalize_fetch_urls(
        {"urls": ["https://a/x", "https://b"], "url": "https://c"},
        scalar_to_str_fn=lambda x, d="": str(x or d),
    )
    assert u == ["https://a/x", "https://b", "https://c"]
    u2 = normalize_fetch_urls(
        {"urls": ["https://a/x"], "url": "https://a/x"},
        scalar_to_str_fn=lambda x, d="": str(x or d),
    )
    assert u2 == ["https://a/x"]


def test_fetch_page_rejects_too_many_urls():
    from agentlib.tools import builtins as tool_builtins

    urls = [f"https://example.com/{i}" for i in range(30)]
    out = tool_builtins.fetch_page({"urls": urls})
    assert "Fetch error:" in out
    assert "25" in out


def test_fetch_page_pdf_prefixed_extracted_text(monkeypatch):
    import requests

    class RespPdf:
        status_code = 200
        url = "https://example.com/doc.pdf"
        text = ""
        content = b"%PDF-1.4 fake"
        headers = {"Content-Type": "application/pdf"}

        def raise_for_status(self):
            return None

    monkeypatch.setattr(requests, "get", lambda url, **kwargs: RespPdf())
    monkeypatch.setattr(
        "agentlib.tools.builtins._pdf_bytes_to_text",
        lambda _data: "Hello from fake PDF",
    )
    from agentlib.tools import builtins as tool_builtins

    out = tool_builtins.fetch_page("https://example.com/doc.pdf", settings=None)
    assert "Content-Type: PDF (extracted text)" in out
    assert "Hello from fake PDF" in out


def test_user_wants_written_deliverable_true():
    from agentlib.deliverables import user_wants_written_deliverable

    assert user_wants_written_deliverable("Give me a 2 page document about foo. Write the document.") is True


def test_user_wants_written_deliverable_letter():
    from agentlib.deliverables import user_wants_written_deliverable

    assert user_wants_written_deliverable("Write a letter to the mayor about parking.") is True


def test_deliverable_skip_mandatory_web_letter_without_sources():
    from agentlib.deliverables import deliverable_skip_mandatory_web

    assert deliverable_skip_mandatory_web("Write a letter to the president.")


def test_deliverable_skip_mandatory_web_false_when_sources_asked():
    from agentlib.deliverables import deliverable_skip_mandatory_web

    assert not deliverable_skip_mandatory_web(
        "Write a 2 page document about X. Source from web. Write the document."
    )


def test_is_self_capability_question():
    from agentlib.routing_followups import is_self_capability_question as h

    assert h("What kind of model are you?")
    assert h("What kinds of outputs can you produce and inputs can you take?")
    assert not h("Who is the president of France?")


def test_self_capability_followup_lists_tools():
    from agentlib.routing_followups import self_capability_followup

    msg = self_capability_followup("What can you do?", "meta only")
    assert "directly" in msg.lower()
    assert '"action":"answer"' in msg
    native = self_capability_followup("What can you do?", "meta only", native=True)
    assert "plain text" in native and "JSON" not in native and "action" not in native


def test_deliverable_first_answer_followup_demands_artifact():
    from agentlib.deliverables import deliverable_first_answer_followup

    msg = deliverable_first_answer_followup(
        "Write a letter to the president.",
        "No web search is needed because this is timeless.",
    )
    assert "full text" in msg.lower()
    assert '"action":"answer"' in msg
    native = deliverable_first_answer_followup("Write a letter.", "x", native=True)
    assert "plain text" in native and "action" not in native


def test_a_document_must_be_asked_for_not_merely_mentioned():
    from agentlib.deliverables import user_wants_written_deliverable as wants

    for asks in (
        "Write a report on the Q3 numbers.",
        "Draft me a short essay about owls",
        "Give me a 2 page document about foo.",
        "Can you put together a status report for the board?",
        "I need a white paper on battery storage",
        "Please prepare the incident write-up",
    ):
        assert wants(asks) is True, asks
    for mentions in (
        "Read facts.txt in the current directory and report the cat's name.",
        "Check the build and report back.",
        "Read the document and tell me who signed it.",
        "What does the report say about revenue?",
        "Summarise this essay in one line",
        "Find the bug report number in notes.txt",
        "Write a function to parse the report file",
        "I need you to read the document and tell me the date",
        "Create a script and report any errors",
    ):
        assert wants(mentions) is False, mentions


def test_user_wants_written_deliverable_false():
    from agentlib.deliverables import user_wants_written_deliverable

    assert user_wants_written_deliverable("What is 2+2?") is False


def test_answer_missing_written_body_threshold():
    from agentlib.deliverables import answer_missing_written_body

    body = "A" * 1000
    assert answer_missing_written_body(body[:100], len(body)) is True
    assert answer_missing_written_body(body, len(body)) is False


def test_tool_result_user_message_includes_deliverable_reminder():
    msg = turn_support.tool_result_user_message(
        "fetch_page",
        {"url": "u"},
        "out",
        deliverable_reminder="REM",
        tool_output_max=100000,
        scalar_to_str_fn=scalar_to_str,
    )
    assert "REM" in msg


def test_parse_prose_json_embedded():
    raw = 'prefix {"action":"answer","answer":"ok"} suffix'
    out = parse(raw)
    assert out["action"] == "answer"


def test_step_limit_message(monkeypatch):
    """If model never answers, main prints step limit message."""
    responses = [json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q"}})] * 80
    out = run_main(
        monkeypatch,
        ["q"],
        responses,
        route_web=None,
        stub_search_web=lambda q: "[Web results]\nLink: https://a.test\nTitle: t\nSnippet: s\n",
    )
    assert "step limit" in out.lower()
    assert 'Say "continue" to go on' in out and "/set max_agent_steps" in out


def test_at_the_step_limit_the_model_reports_what_it_did(monkeypatch):
    call = json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q"}})
    report = json.dumps({"action": "answer", "answer": "Read two files so far; executor.py is left."})
    out = run_main(
        monkeypatch,
        ["q"],
        [call] * 60 + [report],
        route_web=None,
        stub_search_web=lambda q: "[Web results]\nLink: https://a.test\nTitle: t\nSnippet: s\n",
    )
    assert "Read two files so far; executor.py is left." in out
    assert "Stopped at the limit of 60 steps" in out and "Unable to complete" not in out


def test_web_required_step_limit_when_never_strong_search(monkeypatch):
    responses = [json.dumps({"action": "tool_call", "tool": "search_web", "parameters": {"query": "q"}})] * 40

    def sw(q):
        return "No results found."

    out = run_main(
        monkeypatch,
        ["q"],
        responses,
        route_web="q",
        stub_search_web=sw,
    )
    assert "unable to verify" in out.lower()


def test_normalize_tool_name_alias_toolName():
    raw = json.dumps({"action": "tool_call", "toolName": "list_directory", "parameters": {"path": "."}})
    out = parse(raw)
    assert out["tool"] == "list_directory"


def test_main_error_action_prints(monkeypatch):
    out = run_main(
        monkeypatch,
        ["q"],
        [json.dumps({"action": "error", "error": "boom"})],
    )
    assert "boom" in out


def test_app_context_compaction_runs_with_the_real_summarizer(monkeypatch):
    """The app's own wiring (not a stand-in summarizer) must be able to compact a long history."""
    from tests.harness import build_test_app

    app = build_test_app(monkeypatch)
    monkeypatch.setattr(app, "call_ollama_plaintext", lambda msgs, model: "summary of earlier turns")
    msgs = [{"role": "system", "content": "rules"}]
    for i in range(20):
        msgs.append({"role": "user", "content": f"u{i} " + "x" * 400})
        msgs.append({"role": "assistant", "content": f"a{i} " + "y" * 400})
    app.settings.set_from_text("context_tokens", "2000")
    compact = app.conversation_turn_deps().maybe_compact_context_window
    out = compact(msgs, user_query="go on", primary_profile=None, verbose=0)
    assert len(out) < len(msgs)
    assert any("summary of earlier turns" in str(m.get("content")) for m in out)
    # The context_manager setting switches it off.
    app.settings.set_from_text("context_manager", "off")
    assert compact(msgs, user_query="go on", primary_profile=None, verbose=0) == msgs


def test_a_tool_without_arguments_is_sent_with_an_empty_properties_object():
    """GGUF-template models reject the whole request otherwise (Ollama: 500 "properties must be an object")."""
    from agentlib.llm import tool_schemas as T
    from agentlib.tools.plugins import PLUGIN_TOOLSETS

    ids = set(T.CORE_TOOL_DESCRIPTIONS) | {
        td["id"] for ts in PLUGIN_TOOLSETS.values() for td in ts.get("tools", []) if isinstance(td, dict)
    }
    assert {"browser_back", "run_pytest"} <= ids
    for tid in ids:
        schema = T.tool_parameters_schema(tid)
        if schema is not None:
            assert schema.get("type") == "object" and isinstance(schema.get("properties"), dict), tid
    assert T._well_formed_parameters({"type": "object"}) == {"type": "object", "properties": {}}
    assert T._well_formed_parameters({"properties": None, "required": None}) == {"type": "object", "properties": {}}


def test_a_failed_model_request_says_what_the_server_said():
    import requests

    from agentlib.llm.calls import raise_for_status_with_reason

    r = requests.Response()
    r.status_code, r.url = 500, "http://localhost:11434/api/chat"
    r._content = b'{"error":"JSON schema error at #: properties must be an object"}'
    with pytest.raises(requests.HTTPError) as e:
        raise_for_status_with_reason(r)
    assert "500 Server Error" in str(e.value) and "the server said: JSON schema error at #: properties must be an object" in str(e.value)
    r._content = b'{"error":{"message":"bad key"}}'
    with pytest.raises(requests.HTTPError) as e:
        raise_for_status_with_reason(r)
    assert str(e.value).endswith("the server said: bad key")


# --- A full context window -----------------------------------------------------------------


def _compact_for_test(msgs, *, limit, summary="SUMMARY", **kw):
    from agentlib.context.compaction import maybe_compact_context_window

    return maybe_compact_context_window(
        msgs,
        user_query="go on",
        primary_profile=None,
        verbose=0,
        context_cfg={"enabled": True, "tokens": limit},
        settings_get_bool=lambda k, d: d,
        settings_get_int=lambda k, d: d,
        call_hosted_chat_plain=lambda *a, **k: summary,
        call_ollama_plaintext=lambda msgs, model: summary,
        ollama_model="m",
        **kw,
    )


def test_the_size_estimate_counts_tool_call_arguments():
    """A write_file call carries the whole file in its arguments: that is prompt too."""
    from agentlib.context.compaction import approx_message_tokens

    plain = [{"role": "assistant", "content": ""}]
    with_call = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "write_file", "arguments": {"path": "a.py", "content": "x" * 9000}}}],
        }
    ]
    assert approx_message_tokens(plain) < 20
    assert approx_message_tokens(with_call) > 2500


def test_the_system_prompt_and_tool_definitions_count_against_the_window():
    msgs = [{"role": "system", "content": "rules"}]
    for i in range(20):
        msgs.append({"role": "user", "content": f"u{i} " + "x" * 400})
        msgs.append({"role": "assistant", "content": f"a{i} " + "y" * 400})
    # ~5,500 tokens of messages in a 16k window: fine alone, too much with 10k of tools.
    assert _compact_for_test(msgs, limit=16000) is msgs
    out = _compact_for_test(msgs, limit=16000, overhead_tokens=10000)
    assert len(out) < len(msgs) and any("SUMMARY" in str(m.get("content")) for m in out)


def test_a_few_very_large_messages_are_still_brought_under_the_window():
    """A big file read and a big write: too few messages to summarise the old way."""
    from agentlib.context.compaction import approx_message_tokens

    big_call = {"function": {"name": "write_file", "arguments": {"path": "a.py", "content": "z" * 40000}}}
    msgs = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "fix the file"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "a.py"}}}]},
        {"role": "tool", "content": "line\n" * 12000},
        {"role": "assistant", "content": "", "tool_calls": [big_call]},
        {"role": "tool", "content": "Wrote a.py"},
        {"role": "user", "content": "now edit the last function"},
    ]
    assert approx_message_tokens(msgs) > 8000
    out = _compact_for_test(msgs, limit=8000)
    assert approx_message_tokens(out) <= 8000 * 0.6
    assert out[-1] == msgs[-1] and out[0] == msgs[0]  # the request and the rules survive whole
    assert msgs[3]["content"] == "line\n" * 12000  # the caller's messages are not altered in place
    # Nothing older to summarise at all: the oversized message itself is shortened, both ends kept.
    two = [{"role": "system", "content": "rules"}, {"role": "user", "content": "START " + "q" * 60000 + " END"}]
    out = _compact_for_test(two, limit=8000)
    assert approx_message_tokens(out) <= 8000 * 0.6 and len(out) == 2
    text = out[1]["content"]
    assert text.startswith("START") and text.endswith("END") and "characters removed to fit the context window" in text


def test_force_compacts_a_conversation_the_estimate_thought_was_fine():
    msgs = [{"role": "system", "content": "rules"}]
    for i in range(10):
        msgs.append({"role": "user", "content": f"u{i} " + "x" * 200})
        msgs.append({"role": "assistant", "content": f"a{i} " + "y" * 200})
    assert _compact_for_test(msgs, limit=100000) is msgs
    out = _compact_for_test(msgs, limit=100000, force=True)
    assert len(out) < len(msgs) and any("SUMMARY" in str(m.get("content")) for m in out)


CUT_OFF = (
    "500 Server Error: Internal Server Error for url: http://localhost:11434/api/chat — the server said: "
    'llama-server returned invalid tool call arguments for "edit_file": unexpected end of JSON input'
)


def _j(**kw):
    return json.dumps(kw)


def test_a_reply_cut_off_mid_tool_call_is_retried_after_making_room(monkeypatch):
    out = run_main(
        monkeypatch,
        ["agent.py", "say", "hi"],
        [_j(action="error", error=CUT_OFF), _j(action="answer", answer="done after retry")],
    )
    assert out == "done after retry"


def test_a_reply_cut_off_twice_ends_with_advice_not_a_bare_500(monkeypatch):
    out = run_main(
        monkeypatch,
        ["agent.py", "say", "hi"],
        [_j(action="error", error=CUT_OFF), _j(action="error", error=CUT_OFF), _j(action="answer", answer="never")],
    )
    assert "never" not in out
    assert "/compact shortens the conversation" in out and "ollama_context_tokens" in out
    # Any other server error is reported as before, at once.
    out = run_main(monkeypatch, ["agent.py", "say", "hi"], [_j(action="error", error="500 boom"), _j(action="answer", answer="never")])
    assert "500 boom" in out and "never" not in out and "/compact" not in out


def test_a_prompt_larger_than_the_window_is_summarised_and_retried(monkeypatch):
    too_big = (
        "400 Client Error: Bad Request for url: http://localhost:11434/api/chat — the server said: "
        "request (6347 tokens) exceeds the available context size (6144 tokens), try increasing it"
    )
    out = run_main(
        monkeypatch, ["agent.py", "say", "hi"], [_j(action="error", error=too_big), _j(action="answer", answer="fits now")]
    )
    assert out == "fits now"
    out = run_main(
        monkeypatch,
        ["agent.py", "say", "hi"],
        [_j(action="error", error=too_big), _j(action="error", error=too_big), _j(action="answer", answer="never")],
    )
    assert "never" not in out and "tool definitions alone take about" in out and "/tools disable" in out
