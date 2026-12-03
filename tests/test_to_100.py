"""
Additional tests to bring the suite to 100 cases: native tool_calls, enrich rules,
real filesystem round-trips, usage edge cases, and more transcripts.
"""

from __future__ import annotations

import io
import json
import os
import shlex
import sys
from contextlib import redirect_stdout

import pytest
import requests

from agentlib import agent_json
from agentlib.agent_json import AgentJsonDeps
from agentlib.repl.while_cmd import parse_while_judge_bit, parse_while_repl_tokens
from agentlib.tools import turn_support
from agentlib.tools.registry import ToolRegistry
from agentlib.tools.websearch import enrich_search_query_for_present_day, first_url_in_text
from tests.harness import build_test_app, build_test_session, j, run_main, run_session_lines
from agentlib.llm.profile import LlmProfile
from agentlib.settings import AgentSettings

WEB = "[Web results]\nLink: https://a.example/x\nTitle: t\nSnippet: s\n"


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REGISTRY = ToolRegistry(default_tools_dir=os.path.join(PROJECT_DIR, "tools"))
REGISTRY.load_plugin_toolsets(REGISTRY.default_tools_dir)
REGISTRY.register_aliases()
DEPS = AgentJsonDeps(
    all_known_tools=REGISTRY.all_known_tools,
    coerce_enabled_tools=REGISTRY.coerce_enabled_tools,
    merge_tool_param_aliases=turn_support.merge_tool_param_aliases,
)


# --- native Ollama tool_calls → agent JSON ---


def test_message_to_agent_json_text_prefers_tool_calls_over_noise():
    msg = {
        "content": 'Say {"action":"answer","answer":"wrong"} here',
        "tool_calls": [
            {
                "index": 0,
                "function": {
                    "name": "search_web",
                    "arguments": '{"query": "from native"}',
                },
            }
        ],
    }
    raw = agent_json.message_to_agent_json_text(msg, None, DEPS)
    out = agent_json.parse_agent_json(raw, DEPS)
    assert out["tool"] == "search_web"
    assert out["parameters"]["query"] == "from native"


def test_tool_calls_functions_prefix_maps_to_tool():
    msg = {
        "tool_calls": [
            {
                "function": {
                    "name": "functions.read_file",
                    "arguments": json.dumps({"path": "/tmp/x"}),
                }
            }
        ]
    }
    raw = agent_json.message_to_agent_json_text(msg, None, DEPS)
    out = agent_json.parse_agent_json(raw, DEPS)
    assert out["tool"] == "read_file"


def test_tool_call_to_agent_dict_tool_dot_prefix():
    out = agent_json.tool_call_to_agent_dict("tool.list_directory", '{"path": "."}')
    assert out["tool"] == "list_directory"


def test_tool_call_to_agent_dict_filename_becomes_path():
    out = agent_json.tool_call_to_agent_dict(
        "write_file", json.dumps({"filename": "out.txt", "content": "z"})
    )
    assert out["parameters"]["path"] == "out.txt"
    assert "filename" not in out["parameters"]


# --- parse / merge edge cases ---


def test_parse_markdown_fence_json_variant():
    raw = "```JSON\n" + json.dumps({"action": "answer", "answer": "x"}) + "\n```"
    out = agent_json.parse_agent_json(raw, DEPS)
    assert out["answer"] == "x"


def test_parse_action_false_normalized_like_missing():
    raw = json.dumps({"action": False, "tool": "read_file", "parameters": {"path": "p"}})
    out = agent_json.parse_agent_json(raw, DEPS)
    assert out["action"] == "tool_call"


def test_iter_balanced_brace_objects_respects_string_escape():
    text = r'pre {"k": "a\"b"} post'
    spans = list(agent_json.iter_balanced_brace_objects(text))
    assert len(spans) == 1
    obj = agent_json.try_json_loads_object(spans[0])
    assert obj["k"] == 'a"b'


def test_first_url_in_text_extracts():
    s = "See https://example.com/path) for more"
    assert first_url_in_text(s).startswith("https://example.com/path")


# --- enrich (present-day bias) ---


def test_enrich_who_was_not_appended(monkeypatch):
    q = "Who was the first president of the USA?"
    assert enrich_search_query_for_present_day(q, settings=AgentSettings.defaults()) == q


def test_enrich_who_is_president_appends_current_year(monkeypatch):
    from datetime import date as real_date

    class FakeDate(real_date):
        @classmethod
        def today(cls):
            return real_date(2026, 6, 1)

    import agentlib.tools.websearch as websearch

    monkeypatch.setattr(websearch.datetime, "date", FakeDate)
    out = enrich_search_query_for_present_day("Who is the president of France?", settings=AgentSettings.defaults())
    assert "current" in out.lower()
    assert "2026" in out


def test_enrich_respects_search_enrich_off(monkeypatch):
    from agentlib.tools.websearch import enrich_search_query_for_present_day

    settings = AgentSettings.defaults()
    settings.set_from_text("search_enrich", "off")
    q = "Who is the president of France?"
    assert enrich_search_query_for_present_day(q, settings=settings) == q


# --- CLI usage ---


def test_main_interactive_mode_exits_on_eof(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["agent.py"])
    # REPL uses input() only when stdin looks like a TTY; pytest stdin is a pipe.
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(
        "agentlib.app.AgentApp.repl_completion_ollama_models", lambda self: ()
    )

    def _eof(_=""):
        raise EOFError()

    monkeypatch.setattr("builtins.input", _eof)
    buf = io.StringIO()
    with redirect_stdout(buf):
        import agentlib.app as app_mod

        app_mod.main()
    out = buf.getvalue()
    assert "Interactive mode" in out


def test_interactive_repl_settings_load_save(tmp_path, monkeypatch):
    ctx_file = tmp_path / "ctx.json"
    ctx_file.write_text(
        json.dumps([{"role": "user", "content": "hi from file"}]),
        encoding="utf-8",
    )
    out_file = tmp_path / "out.json"
    lines = [
        "/set model repl-test-model",
        "/tools disable second_opinion",
        "/tools enable second-opinion",
        f"/load_context {ctx_file}",
        f"/save_context {out_file}",
        "/quit",
    ]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(monkeypatch, verbose=0)
        run_session_lines(session, lines)
    out = buf.getvalue()
    assert _app.settings.get_str(("ollama", "model"), "") == "repl-test-model"
    assert "Tool enabled: second_opinion" in out
    assert "Tool disabled: second_opinion" in out
    assert "Loaded 1 message" in out
    assert "Wrote context snapshot" in out
    assert "auto-save" not in out
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert isinstance(data["messages"], list)


def test_context_save_vs_start_log_repl_messages(tmp_path, monkeypatch):
    snap = tmp_path / "snap.json"
    log = tmp_path / "log.json"
    lines = [
        f"/context save {snap}",
        f"/context start_log {log}",
        "/quit",
    ]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(monkeypatch, verbose=0)
        run_session_lines(session, lines)
    out = buf.getvalue()
    assert "Wrote context snapshot" in out
    assert "Wrote session" in out and "auto-save" in out


def test_interactive_settings_verbose(monkeypatch):
    lines = ["/set verbose 2", "/set verbose 3", "/set verbose on", "/reset verbose", "/quit"]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(monkeypatch, verbose=0)
        run_session_lines(session, lines)
    out = buf.getvalue()
    assert "verbose level 2" in out
    assert "verbose level 3" in out
    assert "verbose is 0, 1, 2 or 3" in out
    assert session.verbose == 0


def test_agent_prefs_roundtrip(tmp_path, monkeypatch):
    from agentlib import prefs
    from agentlib.prefs import bootstrap as prefs_bootstrap
    from agentlib.llm.profile import default_primary_llm_profile

    pref_path = tmp_path / ".agent.json"
    prefs.set_agent_prefs_path_override(str(pref_path))
    app = build_test_app(monkeypatch)
    app.settings = AgentSettings.defaults()
    payload = prefs_bootstrap.build_agent_prefs_payload(
        settings=app.settings,
        core_tools=app.registry.core_tools,
        plugin_toolsets=app.registry.plugin_toolsets,
        primary_profile=default_primary_llm_profile(),
        second_opinion_on=True,
        cloud_ai_enabled=True,
        enabled_tools=set(app.registry.core_tools) - {"run_command"},
        reviewer_hosted_profile=None,
        reviewer_ollama_model="mymodel:latest",
        session_save_path="/tmp/x.json",
        system_prompt_override=None,
        system_prompt_path_override=None,
        verbose_level=1,
    )
    prefs.write_agent_prefs_file(payload)
    raw = prefs.load_agent_prefs()
    assert raw is not None
    st = prefs_bootstrap.session_defaults_from_prefs(
        raw,
        migrate_prefs=lambda p: prefs.apply_prefs_to_settings(app.settings, p),
        settings=app.settings,
        core_tools=app.registry.core_tools,
        plugin_toolsets=app.registry.plugin_toolsets,
        normalize_tool_name=app.registry.normalize_tool_name,
        merge_prompt_templates=lambda p: p,
        load_skills_from_dir=lambda p: {},
        resolved_prompt_templates_dir=lambda _p=None: "",
        resolved_skills_dir=lambda _p=None: "",
        resolved_tools_dir=lambda _p=None: "",
        default_prompt_templates_dir=lambda: "",
        default_skills_dir=lambda: "",
        load_plugin_toolsets=lambda tools_dir=None: None,
        register_tool_aliases=lambda: None,
    )
    assert st["second_opinion_enabled"] is True
    assert st["cloud_ai_enabled"] is True
    assert "run_command" not in st["enabled_tools"]
    assert st["reviewer_ollama_model"] == "mymodel:latest"
    assert st["save_context_path"] == "/tmp/x.json"
    assert st["verbose"] == 1
    data = json.loads(pref_path.read_text(encoding="utf-8"))
    assert data["version"] == 4
    assert "system_prompt" not in data
    assert "system_prompt_path" not in data
    assert data.get("verbose") == 1
    prefs.set_agent_prefs_path_override(None)


def test_prefs_ollama_openai_agent_blobs_apply_to_settings(monkeypatch):
    from agentlib.prefs import bootstrap as prefs_bootstrap

    app = build_test_app(monkeypatch)
    app.settings = AgentSettings.defaults()
    prefs = {
        "version": 4,
        "ollama": {"host": "http://o.test:11434"},
        "openai": {"base_url": "https://api.x/v1"},
        "agent": {"progress": False},
    }
    _ = prefs_bootstrap.session_defaults_from_prefs(
        prefs,
        migrate_prefs=lambda p: __import__("agentlib.prefs").prefs.apply_prefs_to_settings(app.settings, p),
        settings=app.settings,
        core_tools=app.registry.core_tools,
        plugin_toolsets=app.registry.plugin_toolsets,
        normalize_tool_name=app.registry.normalize_tool_name,
        merge_prompt_templates=lambda p: p,
        load_skills_from_dir=lambda p: {},
        resolved_prompt_templates_dir=lambda _p=None: "",
        resolved_skills_dir=lambda _p=None: "",
        resolved_tools_dir=lambda _p=None: "",
        default_prompt_templates_dir=lambda: "",
        default_skills_dir=lambda: "",
        load_plugin_toolsets=lambda tools_dir=None: None,
        register_tool_aliases=lambda: None,
    )
    assert app.settings.get_str(("ollama", "host"), "") == "http://o.test:11434"
    assert app.settings.get_str(("openai", "base_url"), "") == "https://api.x/v1"
    assert app.settings.get_bool(("agent", "progress"), True) is False


def test_prefs_stored_env_overrides_existing_settings(monkeypatch):
    from agentlib.prefs import bootstrap as prefs_bootstrap
    from agentlib import prefs as prefs_mod

    app = build_test_app(monkeypatch)
    app.settings = AgentSettings.defaults()
    app.settings.set(("ollama", "host"), "http://from-shell:1")
    prefs = {"version": 4, "ollama": {"host": "http://from-file:2"}}
    _ = prefs_bootstrap.session_defaults_from_prefs(
        prefs,
        migrate_prefs=lambda p: prefs_mod.apply_prefs_to_settings(app.settings, p),
        settings=app.settings,
        core_tools=app.registry.core_tools,
        plugin_toolsets=app.registry.plugin_toolsets,
        normalize_tool_name=app.registry.normalize_tool_name,
        merge_prompt_templates=lambda p: p,
        load_skills_from_dir=lambda p: {},
        resolved_prompt_templates_dir=lambda _p=None: "",
        resolved_skills_dir=lambda _p=None: "",
        resolved_tools_dir=lambda _p=None: "",
        default_prompt_templates_dir=lambda: "",
        default_skills_dir=lambda: "",
        load_plugin_toolsets=lambda tools_dir=None: None,
        register_tool_aliases=lambda: None,
    )
    # Prefs apply (no shell env precedence anymore).
    assert app.settings.get_str(("ollama", "host"), "") == "http://from-file:2"


def test_cli_config_overrides_default_agent_json_path(tmp_path, monkeypatch):
    from agentlib import prefs
    from agentlib.cli import parse_and_apply_cli_config_flag

    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"version": 3, "second_opinion_enabled": True}), encoding="utf-8")
    prefs.set_agent_prefs_path_override(None)
    # Apply via argv parsing helper (same logic as main()).
    rem = parse_and_apply_cli_config_flag(["--config", str(cfg), "hello"])
    assert rem == ["hello"]
    assert prefs.agent_prefs_path() == str(cfg)
    loaded = prefs.load_agent_prefs()
    assert isinstance(loaded, dict)
    assert loaded.get("second_opinion_enabled") is True


def test_prefs_system_prompt_inline_roundtrip(tmp_path, monkeypatch):
    from agentlib import prefs
    from agentlib.prefs import bootstrap as prefs_bootstrap
    from agentlib.llm.profile import default_primary_llm_profile

    pref_path = tmp_path / "prefs.json"
    prefs.set_agent_prefs_path_override(str(pref_path))
    app = build_test_app(monkeypatch)
    payload = prefs_bootstrap.build_agent_prefs_payload(
        settings=app.settings,
        core_tools=app.registry.core_tools,
        plugin_toolsets=app.registry.plugin_toolsets,
        primary_profile=default_primary_llm_profile(),
        second_opinion_on=False,
        cloud_ai_enabled=False,
        enabled_tools=set(app.registry.core_tools),
        reviewer_hosted_profile=None,
        reviewer_ollama_model=None,
        session_save_path=None,
        system_prompt_override="You are a penguin. JSON only.",
        system_prompt_path_override=None,
    )
    prefs.write_agent_prefs_file(payload)
    st = prefs_bootstrap.session_defaults_from_prefs(
        prefs.load_agent_prefs(),
        migrate_prefs=lambda p: prefs.apply_prefs_to_settings(app.settings, p),
        settings=app.settings,
        core_tools=app.registry.core_tools,
        plugin_toolsets=app.registry.plugin_toolsets,
        normalize_tool_name=app.registry.normalize_tool_name,
        merge_prompt_templates=lambda p: p,
        load_skills_from_dir=lambda p: {},
        resolved_prompt_templates_dir=lambda _p=None: "",
        resolved_skills_dir=lambda _p=None: "",
        resolved_tools_dir=lambda _p=None: "",
        default_prompt_templates_dir=lambda: "",
        default_skills_dir=lambda: "",
        load_plugin_toolsets=lambda tools_dir=None: None,
        register_tool_aliases=lambda: None,
    )
    assert st["system_prompt"] == "You are a penguin. JSON only."
    assert st["system_prompt_path"] is None
    prefs.set_agent_prefs_path_override(None)


def test_prefs_system_prompt_path_roundtrip(tmp_path, monkeypatch):
    from agentlib import prefs
    from agentlib.prefs import bootstrap as prefs_bootstrap
    from agentlib.llm.profile import default_primary_llm_profile

    pf = tmp_path / "mysys.txt"
    pf.write_text("Loaded from path.\n", encoding="utf-8")
    pref_path = tmp_path / "prefs.json"
    prefs.set_agent_prefs_path_override(str(pref_path))
    app = build_test_app(monkeypatch)
    payload = prefs_bootstrap.build_agent_prefs_payload(
        settings=app.settings,
        core_tools=app.registry.core_tools,
        plugin_toolsets=app.registry.plugin_toolsets,
        primary_profile=default_primary_llm_profile(),
        second_opinion_on=False,
        cloud_ai_enabled=False,
        enabled_tools=set(app.registry.core_tools),
        reviewer_hosted_profile=None,
        reviewer_ollama_model=None,
        session_save_path=None,
        system_prompt_override=None,
        system_prompt_path_override=str(pf),
    )
    prefs.write_agent_prefs_file(payload)
    st = prefs_bootstrap.session_defaults_from_prefs(
        prefs.load_agent_prefs(),
        migrate_prefs=lambda p: prefs.apply_prefs_to_settings(app.settings, p),
        settings=app.settings,
        core_tools=app.registry.core_tools,
        plugin_toolsets=app.registry.plugin_toolsets,
        normalize_tool_name=app.registry.normalize_tool_name,
        merge_prompt_templates=lambda p: p,
        load_skills_from_dir=lambda p: {},
        resolved_prompt_templates_dir=lambda _p=None: "",
        resolved_skills_dir=lambda _p=None: "",
        resolved_tools_dir=lambda _p=None: "",
        default_prompt_templates_dir=lambda: "",
        default_skills_dir=lambda: "",
        load_plugin_toolsets=lambda tools_dir=None: None,
        register_tool_aliases=lambda: None,
    )
    assert st["system_prompt_path"] == str(pf)
    assert st["system_prompt"] == "Loaded from path.\n"
    prefs.set_agent_prefs_path_override(None)


def test_show_lists_changed_settings_one_setting_a_group_or_all(tmp_path, monkeypatch):
    _app, session = build_test_session(monkeypatch, verbose=0, prefs_path=str(tmp_path / "x.json"))

    def run(line):
        return session.execute_line(line).get("output") or ""

    assert "streaming" not in run("/show")  # nothing changed yet
    run("/set streaming off")
    run("/set ollama.host http://h:1")
    changed = run("/show")
    assert "streaming = off" in changed and "ollama.host = http://h:1" in changed
    assert "max_agent_steps" not in changed
    assert run("/show streaming").startswith("streaming = off")
    group = run("/show ollama")
    assert "ollama.host = http://h:1" in group and "ollama.debug = off" in group
    everything = run("/show all")
    assert "max_agent_steps = 30" in everything and "Most model calls in one request." in everything
    assert "No setting named 'streeming'. Did you mean: streaming?" in run("/show streeming")


def test_set_checks_names_types_and_values(tmp_path, monkeypatch):
    _app, session = build_test_session(monkeypatch, verbose=0, prefs_path=str(tmp_path / "x.json"))

    def run(line):
        return session.execute_line(line).get("output") or ""

    assert "max_agent_steps = 12" in run("/set max_agent_steps 12")
    assert session.settings.get_int(("agent", "max_agent_steps")) == 12
    assert "needs a whole number" in run("/set max_agent_steps many")
    assert "streaming is on or off" in run("/set streaming true")
    assert "tool_call_mode is one of: native, json" in run("/set tool_call_mode xml")
    assert "No setting named 'nope'" in run("/set nope 1")
    assert "Usage: /set streaming VALUE   (now: on)" in run("/set streaming")
    assert "max_agent_steps = 30" in run("/reset max_agent_steps")
    # Settings another command owns are not given a second route.
    assert "/mcp enable" in run("/set mcp_enabled on")
    assert "/set model NAME" in run("/set ollama.model x")


def test_old_set_forms_point_to_the_new_ones(tmp_path, monkeypatch):
    _app, session = build_test_session(monkeypatch, verbose=0, prefs_path=str(tmp_path / "x.json"))

    def run(line):
        return session.execute_line(line).get("output") or ""

    assert "/set NAME on" in run("/set enable streaming")
    assert "/tools" in run("/set tools web enable")
    assert "/save" in run("/set save")
    assert "/set NAME VALUE" in run("/set agent set max_agent_steps 5")
    assert "/prompt" in run("/set system_prompt show")
    assert session.settings.get_bool(("agent", "streaming")) is True


def test_thinking_and_show_thinking_are_separate_settings(tmp_path, monkeypatch):
    _app, session = build_test_session(monkeypatch, verbose=0, prefs_path=str(tmp_path / "x.json"))

    def run(line):
        return session.execute_line(line).get("output") or ""

    assert run("/show thinking").startswith("thinking = off")
    assert "thinking = high" in run("/set thinking high")
    assert _app.ollama_request_think_value() == "high"
    assert "show_thinking = off" in run("/set show_thinking off")
    # Asking the model to think and showing its reasoning are separate switches.
    assert _app.ollama_request_think_value() == "high"
    assert session.settings.get_bool(("agent", "show_thinking"), True) is False
    assert "thinking is one of" in run("/set thinking level high")
    run("/set thinking off")
    assert _app.ollama_request_think_value() is False


def test_tools_enable_and_disable_a_toolset(monkeypatch):
    lines = ["/tools enable dev", "/tools disable dev", "/tools enable dev", "/quit"]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(monkeypatch, verbose=0)
        run_session_lines(session, lines)
    out = buf.getvalue()
    assert "Toolset enabled: dev" in out
    assert "Toolset disabled: dev" in out
    assert "dev" in session.enabled_toolsets


def test_interactive_settings_tools_lists_toolsets_and_describe(tmp_path, monkeypatch):
    lines = [
        "/tools",
        "/tools describe run_pytest",
        "/tools describe dev",
        "/quit",
    ]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(monkeypatch, verbose=0, prefs_path=str(tmp_path / "x.json"))
        run_session_lines(session, lines)
    out = buf.getvalue()
    assert "Toolsets (plugins)" in out
    assert "Tool: run_pytest" in out
    assert "Toolset: dev" in out


def test_interactive_settings_save_command(tmp_path, monkeypatch):
    from agentlib import prefs

    pref_path = tmp_path / "saved.json"
    lines = ["/save", "/quit"]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(
            monkeypatch,
            verbose=0,
            second_opinion_enabled=True,
            prefs_path=str(pref_path),
            write_prefs=True,
        )
        run_session_lines(session, lines)
    assert "Saved settings" in buf.getvalue()
    data = json.loads(pref_path.read_text(encoding="utf-8"))
    assert data["version"] == 4
    assert data["second_opinion_enabled"] is True
    # Default prompt templates should not be snapshotted into system_prompt unless explicitly set/pinned.
    assert "system_prompt" not in data
    assert "system_prompt_path" not in data
    # Default settings groups should not be snapshotted unless changed.
    assert "ollama" not in data
    assert "openai" not in data
    assert "agent" not in data
    prefs.set_agent_prefs_path_override(None)


def test_interactive_settings_save_command_full_snapshot(tmp_path, monkeypatch):
    from agentlib import prefs

    pref_path = tmp_path / "saved_full.json"
    lines = ["/save full", "/quit"]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, _session = build_test_session(
            monkeypatch,
            verbose=0,
            second_opinion_enabled=False,
            prefs_path=str(pref_path),
            write_prefs=True,
        )
        run_session_lines(_session, lines)
    data = json.loads(pref_path.read_text(encoding="utf-8"))
    assert data["version"] == 4
    # Snapshot should include settings groups.
    assert isinstance(data.get("ollama"), dict) and "host" in data["ollama"]
    assert isinstance(data.get("openai"), dict) and "base_url" in data["openai"]
    assert isinstance(data.get("agent"), dict) and "progress" in data["agent"]
    prefs.set_agent_prefs_path_override(None)


def test_save_writes_changed_settings_and_they_load_again(tmp_path, monkeypatch):
    from agentlib import prefs

    pref_path = tmp_path / "saved_ctx.json"
    lines = ["/set context_tokens 123", "/set context_manager off", "/set thinking low", "/save", "/quit"]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(
            monkeypatch,
            verbose=0,
            prefs_path=str(pref_path),
            write_prefs=True,
        )
        run_session_lines(session, lines)
    data = json.loads(pref_path.read_text(encoding="utf-8"))
    assert data["agent"] == {"context_tokens": 123, "context_manager": False, "thinking": "low"}
    fresh = AgentSettings.defaults()
    assert fresh.apply_prefs(data) == []
    assert fresh.changed_names() == ["thinking", "context_manager", "context_tokens"]
    prefs.set_agent_prefs_path_override(None)


def test_ctrl_c_cancels_request_but_keeps_repl_running(tmp_path, monkeypatch):
    from agentlib.repl.loop import run_interactive_repl_loop

    def boom(*args, **kwargs):  # noqa: ARG001
        raise KeyboardInterrupt()

    _app, session = build_test_session(monkeypatch, verbose=0, prefs_path=str(tmp_path / "x.json"))
    monkeypatch.setattr(_app, "call_ollama_chat", boom)
    # Rebuild deps cache since we patched the method after session creation.
    session._conversation_turn_deps = _app.conversation_turn_deps()

    lines = iter(["hello", "/quit"])

    def repl_read_line(_prompt: str, _idx: int = 0) -> str:
        return next(lines)

    buf = io.StringIO()
    with redirect_stdout(buf):
        run_interactive_repl_loop(
            session,
            install_readline=lambda: None,
            repl_read_line=repl_read_line,
            flush_repl_history=lambda: None,
            agent_progress=lambda _m: None,
            max_input_bytes=131072,
        )
    out = buf.getvalue()
    assert "[Cancelled]" in out


def test_cli_disable_enable_tool_flags(monkeypatch):
    from tests.harness import j, run_main

    out = run_main(
        monkeypatch,
        ["-disable_tool", "search_web", "-enable_tool", "search_web", "hello"],
        [
            j(action="answer", answer="draft"),
            j(action="answer", answer="hi"),
        ],
        web_verification=True,
    )
    assert out == "hi"


def test_normalize_tool_user_aliases():
    assert REGISTRY.normalize_tool_name("web search") == "search_web"
    assert REGISTRY.normalize_tool_name("shell") == "run_command"
    assert REGISTRY.normalize_tool_name("Search-Web") == "search_web"
    assert REGISTRY.normalize_tool_name("nope_tool_xyz") is None


def test_interactive_settings_tools_command(monkeypatch):
    lines = ["/tools", "/quit"]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(monkeypatch, verbose=0)
        run_session_lines(session, lines)
    out = buf.getvalue()
    assert "search_web" in out
    assert "run_command" in out
    assert "[on]" in out


def test_cli_list_tools(monkeypatch):
    out = run_main(monkeypatch, ["--list-tools"], [])
    assert "search_web" in out
    assert "shell" in out.lower() or "run_command" in out


def test_cli_enable_tool_accepts_user_alias(monkeypatch):
    out = run_main(
        monkeypatch,
        ["-disable_tool", "search_web", "-enable_tool", "web", "hello"],
        [
            j(action="answer", answer="draft"),
            j(action="answer", answer="hi"),
        ],
        web_verification=True,
    )
    assert out == "hi"


def test_cli_unknown_tool_prints_hint(monkeypatch):
    out = run_main(monkeypatch, ["-enable_tool", "notatool"], [])
    assert "Unknown tool" in out
    assert "list-tools" in out or "/set tools" in out


def test_tools_enable_and_disable_by_phrase_or_id(monkeypatch):
    lines = [
        "/tools disable web search",
        "/tools enable web search",
        "/tools disable search_web",
        "/tools enable search_web",
        "/tools frobnicate",
        "/quit",
    ]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(monkeypatch, verbose=0)
        run_session_lines(session, lines)
    out = buf.getvalue()
    assert out.count("Tool disabled: search_web") == 2
    assert out.count("Tool enabled: search_web") == 2
    assert "Usage:" in out and "/tools describe NAME" in out








def test_route_requires_websearch_skips_when_search_web_disabled(monkeypatch):
    from agentlib import routing

    et = frozenset({"fetch_page", "run_command"})  # any set without search_web
    called = []

    def no_chat(*a, **k):
        called.append(1)
        return "{}"

    # If search_web isn't enabled, routing must return None without calling the model.
    assert (
        routing.route_requires_websearch(
            "today's news",
            "2026-01-01",
            primary_profile=None,
            enabled_tools=et,
            transcript_messages=None,
            coerce_enabled_tools=lambda x: set(x or set()),
            call_ollama_chat=no_chat,
            parse_agent_json=lambda _s: {},
            scalar_to_str=lambda x, default="": str(x) if x is not None else default,
            router_transcript_max_messages=80,
        )
        is None
    )
    assert called == []


def test_set_model_and_reviewer(monkeypatch):
    _app, session = build_test_session(monkeypatch, verbose=0)

    def run(line):
        return session.execute_line(line).get("output") or ""

    out = run("/set model hosted https://api.example/v1 fake-model sk-test")
    assert "https://api.example/v1" in out and session.primary_profile.backend == "hosted"
    assert "URL must start with http" in run("/set model hosted api.example fake-model")
    assert "tinyllama:latest" in run("/set reviewer tinyllama:latest")
    assert session.second_opinion_on and session.reviewer_ollama_model == "tinyllama:latest"
    assert "https://review.example/v1" in run("/set reviewer hosted https://review.example/v1 rev-model")
    assert session.reviewer_hosted_profile.model == "rev-model"
    assert "reviewer = off" in run("/set reviewer off")
    assert not session.second_opinion_on
    assert "reviewer = " in run("/set reviewer on") and session.second_opinion_on
    out = run("/set model local-llm:latest")
    assert "local-llm:latest" in out and session.primary_profile.backend == "ollama"
    run("/reset model")
    assert _app.settings.get_str(("ollama", "model")) == "qwen3.6:latest"
    run("/reset reviewer")
    assert not session.second_opinion_on and session.reviewer_hosted_profile is None


def test_interactive_use_skill_unknown(monkeypatch):
    lines = [
        "/skill not_a_skill hello",
        "/quit",
    ]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(monkeypatch, verbose=0)
        run_session_lines(session, lines)
    out = buf.getvalue().lower()
    assert "unknown skill" in out


def test_interactive_skill_list(monkeypatch):
    lines = [
        "/skill list",
        "/quit",
    ]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(monkeypatch, verbose=0)
        run_session_lines(session, lines)
    out = buf.getvalue()
    assert ("Skills:" in out) or ("(no skills loaded)" in out)


def test_interactive_skill_help_and_prompt_template_help(monkeypatch):
    lines = [
        "/skill help",
        "/set prompt_template help",
        "/quit",
    ]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(monkeypatch, verbose=0)
        run_session_lines(session, lines)
    out = buf.getvalue().lower()
    assert "/skill" in out and "prompt_template" in out


def test_interactive_help_is_top_level(monkeypatch):
    lines = [
        "/help",
        "/quit",
    ]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(monkeypatch, verbose=0)
        run_session_lines(session, lines)
    out = buf.getvalue()
    assert "/quit" in out
    assert "/show model" in out


def test_parse_while_repl_tokens_and_judge_bit():
    toks = shlex.split('/while --max 3 "pytest ok" do "fix code"')
    m, c, body = parse_while_repl_tokens(toks)
    assert m == 3 and c == "pytest ok" and body == ["fix code"]
    toks2 = shlex.split("/while 'x' do 'y'")
    assert parse_while_repl_tokens(toks2) == (50, "x", ["y"])
    toks3 = shlex.split('/while "c" do "p1", "p2"')
    assert parse_while_repl_tokens(toks3)[2] == ["p1", "p2"]
    toks4 = shlex.split('/while "c" do "a" , "b" , "c"')
    assert parse_while_repl_tokens(toks4)[2] == ["a", "b", "c"]
    with pytest.raises(ValueError):
        parse_while_repl_tokens(["/while"])
    with pytest.raises(ValueError):
        parse_while_repl_tokens(shlex.split("/while --max 0 'a' do 'b'"))
    assert parse_while_judge_bit("1") == 1
    assert parse_while_judge_bit("0") == 0
    assert parse_while_judge_bit("noise 1 trailing") == 1


def test_interactive_show_model_and_reviewer(monkeypatch):
    lines = ["/show model", "/show reviewer", "/quit"]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(monkeypatch, verbose=0)
        session.settings.set(("ollama", "model"), "custom-llm:latest")
        run_session_lines(session, lines)
    out = buf.getvalue()
    assert "model = ollama (" in out and "custom-llm:latest" in out
    assert "reviewer = off" in out


def test_interactive_show_models_lists_local_ollama_models(monkeypatch):
    lines = ["/show models", "/quit"]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(monkeypatch, verbose=0)
        session._fetch_ollama_local_model_names = lambda: ["qwen3.6:latest", "laguna-xs.2:latest"]
        run_session_lines(session, lines)
    out = buf.getvalue()
    assert "qwen3.6:latest" in out
    assert "laguna-xs.2:latest" in out


def test_interactive_show_model_info_calls_ollama_api_show(monkeypatch):
    calls: list[tuple[str, dict]] = []

    def fake_post(url, json=None, timeout=None, **kwargs):  # noqa: ARG001
        calls.append((url, dict(json or {})))

        class R:
            def raise_for_status(self):
                return None

            def json(self):
                return {"modelfile": "FROM dummy", "license": "mit"}

        return R()

    monkeypatch.setattr(requests, "post", fake_post)
    lines = ["/show model my-m:latest info", "/quit"]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(monkeypatch, verbose=0)
        session.primary_profile = LlmProfile(backend="ollama")
        run_session_lines(session, lines)
    out = buf.getvalue()
    assert "/api/show" in calls[0][0]
    assert calls[0][1].get("name") == "my-m:latest"
    assert "modelfile" in out and "FROM dummy" in out


def test_interactive_show_model_info_rejects_hosted_primary(monkeypatch):
    lines = ["/show model x:latest info", "/quit"]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(monkeypatch, verbose=0)
        session.primary_profile = LlmProfile(
            backend="hosted", base_url="https://api.example/v1", model="gpt-4o-mini"
        )
        run_session_lines(session, lines)
    out = buf.getvalue().lower()
    assert "not ollama" in out or "local ollama" in out


def test_interactive_source_reads_and_executes_lines(tmp_path, monkeypatch):
    script = tmp_path / "script.txt"
    script.write_text(
        "\n".join(
            [
                "/set model sourced-llm:latest",
                "/show model",
                "/quit",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lines = [f"/source {script}", "should not run", "/quit"]
    buf = io.StringIO()
    with redirect_stdout(buf):
        _app, session = build_test_session(monkeypatch, verbose=0)
        run_session_lines(session, lines)
    out = buf.getvalue()
    assert "model = " in out and "sourced-llm:latest" in out


# --- transcripts ---


def test_transcript_web_three_early_answers_before_tools(monkeypatch):
    out = run_main(
        monkeypatch,
        ["need web"],
        [
            j(action="answer", answer="g1"),
            j(action="answer", answer="g2"),
            j(action="answer", answer="g3"),
            j(action="tool_call", tool="search_web", parameters={"query": "need web"}),
            j(action="tool_call", tool="fetch_page", parameters={"url": "https://u.test"}),
            j(action="answer", answer="done"),
        ],
        route_web="need web",
        stub_search_web=lambda q: WEB,
        stub_fetch_page=lambda url: f"Fetched URL: {url}\nFinal URL: {url}\n\nz",
    )
    assert out == "done"


def test_transcript_download_success(monkeypatch):
    out = run_main(
        monkeypatch,
        ["get it"],
        [
            j(
                action="tool_call",
                tool="download_file",
                parameters={"url": "https://files.example/a.tgz", "path": "a.tgz"},
            ),
            j(action="answer", answer="ok"),
        ],
        stub_download_file=lambda url, path: f"Downloaded {url} -> {path}",
    )
    assert out == "ok"


def test_transcript_call_python_with_globals_parameter(monkeypatch):
    out = run_main(
        monkeypatch,
        ["run"],
        [
            j(
                action="tool_call",
                tool="call_python",
                parameters={"code": "y = x + 1", "globals": {"x": 41}},
            ),
            j(action="answer", answer="done"),
        ],
        stub_call_python=lambda code, globals=None: '{"y": 42}',
    )
    assert out == "done"


def test_transcript_uppercase_CURL_run_command_runs_under_web_required(monkeypatch):
    """Current implementation only blocks lowercase curl/wget (word-boundary match)."""
    seen = []

    def rc(cmd):
        seen.append(cmd)
        return "STDOUT:\nran\nSTDERR:\n"

    out = run_main(
        monkeypatch,
        ["q"],
        [
            j(action="tool_call", tool="search_web", parameters={"query": "q"}),
            j(
                action="tool_call",
                tool="run_command",
                parameters={"command": "CURL -s https://example.com"},
            ),
            j(action="tool_call", tool="fetch_page", parameters={"url": "https://example.com"}),
            j(action="answer", answer="x"),
        ],
        route_web="q",
        stub_search_web=lambda q: WEB.replace("a.example", "example"),
        stub_fetch_page=lambda url: f"Fetched URL: {url}\nFinal URL: {url}\n\nb",
        stub_run_command=rc,
    )
    assert out == "x"
    assert seen and "CURL" in seen[0]


def test_transcript_write_replace_read_answer(monkeypatch):
    body = "ONE\nTWO\nTHREE\n"

    def rf(path):
        return "ONE\nFIXED\nTHREE\n"

    out = run_main(
        monkeypatch,
        ["patch file"],
        [
            j(action="tool_call", tool="write_file", parameters={"path": "w.txt", "content": body}),
            j(
                action="tool_call",
                tool="replace_text",
                parameters={"path": "w.txt", "pattern": "TWO", "replacement": "FIXED"},
            ),
            j(action="tool_call", tool="read_file", parameters={"path": "w.txt"}),
            j(action="answer", answer="ONE\nFIXED\nTHREE\n"),
        ],
        stub_write_file=lambda p, c: "ok",
        stub_replace_text=lambda path, pattern, replacement, replace_all=True: "ok",
        stub_read_file=rf,
    )
    assert "FIXED" in out


def test_transcript_router_after_answer_forces_search_then_fetch(monkeypatch):
    out = run_main(
        monkeypatch,
        ["verify me"],
        [
            j(action="answer", answer="draft"),
            j(action="tool_call", tool="search_web", parameters={"query": "verify me"}),
            j(action="tool_call", tool="fetch_page", parameters={"url": "https://u"}),
            j(action="answer", answer="final"),
        ],
        route_web=None,
        route_after_answer="must search",
        stub_search_web=lambda q: WEB,
        stub_fetch_page=lambda url: f"Fetched URL: {url}\nFinal URL: {url}\n\nbody",
    )
    assert out == "final"


# --- real filesystem (no mocks) ---


def test_write_file_and_read_file_roundtrip(tmp_path, monkeypatch):
    from agentlib.tools import builtins as tool_builtins

    p = tmp_path / "round.txt"
    monkeypatch.chdir(tmp_path)
    tool_builtins.write_file(str(p), "alpha\nbeta\n")
    assert tool_builtins.read_file(str(p)) == "alpha\nbeta\n"


def test_replace_text_on_real_file(tmp_path, monkeypatch):
    from agentlib.tools import builtins as tool_builtins

    monkeypatch.chdir(tmp_path)
    p = tmp_path / "r.txt"
    p.write_text("aa OLD bb OLD cc", encoding="utf-8")
    msg = tool_builtins.replace_text(str(p), "OLD", "NEW", replace_all=True)
    assert p.read_text(encoding="utf-8") == "aa NEW bb NEW cc"
    assert "2 occurrences" in msg


def test_replace_text_no_match_does_not_rewrite_file(tmp_path, monkeypatch):
    from agentlib.tools import builtins as tool_builtins

    monkeypatch.chdir(tmp_path)
    p = tmp_path / "q.txt"
    body = "line one\n    choice = input(\"x\").strip()\n\n    if choice == '1':\n"
    p.write_text(body, encoding="utf-8")
    msg = tool_builtins.replace_text(
        str(p),
        r"DOES_NOT_EXIST_LITERAL_XYZ",
        "REPLACED",
        replace_all=True,
    )
    assert "No matches" in msg
    assert p.read_text(encoding="utf-8") == body


def test_replace_text_single_occurrence_message(tmp_path, monkeypatch):
    from agentlib.tools import builtins as tool_builtins

    monkeypatch.chdir(tmp_path)
    p = tmp_path / "one.txt"
    p.write_text("only ONE here", encoding="utf-8")
    msg = tool_builtins.replace_text(str(p), "ONE", "two", replace_all=True)
    assert "1 occurrence" in msg
    assert "two" in p.read_text(encoding="utf-8")


def test_list_directory_real(tmp_path, monkeypatch):
    from agentlib.tools import builtins as tool_builtins

    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    (tmp_path / "b.txt").write_text("y", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    lines = tool_builtins.list_directory(str(tmp_path)).splitlines()
    assert lines == ["sub/", "a.txt  (1 B)", "b.txt  (1 B)"]
    assert tool_builtins.list_directory(str(tmp_path / "sub")).endswith("is an empty directory.")
    assert tool_builtins.list_directory(str(tmp_path / "nope")).startswith("List dir error:")


# --- weak / dedupe helpers ---


def test_is_tool_result_weak_instant_answer_without_url():
    r = "[DuckDuckGo instant answer]\nSome text without link"
    assert turn_support.is_tool_result_weak_for_dedup(r) is True

