"""
Shared test harness: mock Ollama + stub tools for agent.main().
"""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from typing import Any, Callable, List, Optional

import pytest


def build_test_app(monkeypatch: pytest.MonkeyPatch):
    """
    Create a fresh app instance for tests.

    Tests should not depend on `agent.py` internals; `agent.py` is a shim.
    """
    from agentlib.app import default_app
    from agentlib import AgentSettings

    app = default_app()
    app.settings = AgentSettings.defaults()
    # Keep tests deterministic: ignore the developer's ~/.agent.json entirely.
    monkeypatch.setattr(app, "load_prefs", lambda: None)
    return app


def build_test_session(
    monkeypatch: pytest.MonkeyPatch,
    *,
    verbose: int = 0,
    second_opinion_enabled: bool = False,
    cloud_ai_enabled: bool = False,
    save_context_path: Optional[str] = None,
    enabled_tools: Optional[set[str]] = None,
    prefs_path: Optional[str] = None,
    write_prefs: bool = False,
):
    """
    Create a fresh AgentSession for interactive-command tests.

    This is intentionally lower-level than `AgentApp.run_interactive`: tests should exercise
    `AgentSession.execute_line` directly and keep only minimal coverage for the REPL loop itself.
    """
    from agentlib.llm.profile import default_primary_llm_profile
    from agentlib.llm import usage as llm_usage
    from agentlib import prompt_templates_io
    from agentlib.skills.loader import load_skills_from_dir
    from agentlib import prefs as prefs_mod

    app = build_test_app(monkeypatch)
    if prefs_path is not None:
        prefs_mod.set_agent_prefs_path_override(str(prefs_path))

    enabled_tools_use = enabled_tools if enabled_tools is not None else set(app.registry.core_tools)

    # Real app wiring (AgentApp.build_session) with network/disk/LLM-touching pieces stubbed.
    session = app.build_session(
        verbose=verbose,
        second_opinion_enabled=second_opinion_enabled,
        cloud_ai_enabled=cloud_ai_enabled,
        save_context_path=save_context_path,
        enabled_tools=enabled_tools_use,
        enabled_toolsets=frozenset(),
        primary_profile=default_primary_llm_profile(),
        reviewer_hosted_profile=None,
        reviewer_ollama_model=None,
        skills_map=load_skills_from_dir(app.default_skills_dir()),
        prompt_templates=prompt_templates_io.load_prompt_templates_from_dir(
            app.default_prompt_templates_dir()
        ),
        prompt_template_default="coding",
        prompt_templates_dir=app.default_prompt_templates_dir(),
        skills_dir=app.default_skills_dir(),
        tools_dir=app.default_tools_dir(),
        context_cfg={},
        system_prompt_override=None,
        system_prompt_path=None,
        session_prompt_template=None,
        fetch_ollama_local_model_names=lambda: [],
        format_last_ollama_usage_for_repl=lambda: llm_usage.format_last_ollama_usage_for_repl(
            None, app._chars_per_token_estimator
        ),
        match_skill_detail=lambda u, sm: (None, None),
        ml_select_skill_id=lambda *_a, **_k: (None, "disabled"),
        skill_plan_steps=lambda **_k: (None, "disabled"),
        deliverable_skip_mandatory_web=lambda _q: False,
        user_wants_written_deliverable=lambda _q: False,
        write_agent_prefs_file=(prefs_mod.write_agent_prefs_file if write_prefs else (lambda _payload: None)),
        agent_prefs_path=(prefs_mod.agent_prefs_path if write_prefs else (lambda: "")),
        repl_completion_ollama_models=(),
    )
    return app, session


def run_session_lines(session, lines: list[str]) -> None:
    """
    Drive `AgentSession.execute_line` like the REPL loop would:
    print any `SessionLineResult.output` and stop on quit.
    """
    for line in lines:
        res = session.execute_line(line)
        out = res.get("output") or ""
        if out:
            print(out)
        if res.get("quit"):
            break


def build_agent_json_deps(app) -> object:
    """Create `AgentJsonDeps` wired to an app's registry."""
    from agentlib.agent_json import AgentJsonDeps
    from agentlib.tools import turn_support

    return AgentJsonDeps(
        all_known_tools=app.registry.all_known_tools,
        coerce_enabled_tools=app.registry.coerce_enabled_tools,
        merge_tool_param_aliases=turn_support.merge_tool_param_aliases,
    )


def normalize_cli_stdout_for_tests(stdout: str) -> str:
    """Strip Draft/Final labels so tests can assert on answer body only."""
    s = (stdout or "").strip()
    if not s:
        return s
    from agentlib.sink import DRAFT_LABEL, FINAL_LABEL

    if FINAL_LABEL in s:
        return s.split(FINAL_LABEL, 1)[-1].strip()
    if s.startswith(DRAFT_LABEL):
        return s.split(DRAFT_LABEL, 1)[-1].strip()
    return s


def run_main(
    monkeypatch: pytest.MonkeyPatch,
    argv: List[str],
    responses: List[str],
    *,
    route_web: Optional[str] = None,
    route_after_answer: Optional[str] = None,
    stub_search_web: Optional[Callable[..., str]] = None,
    stub_search_web_fetch_top: Optional[Callable[..., str]] = None,
    stub_fetch_page: Optional[Callable[..., str]] = None,
    stub_write_file: Optional[Callable[..., str]] = None,
    stub_read_file: Optional[Callable[..., str]] = None,
    stub_run_command: Optional[Callable[..., str]] = None,
    stub_list_directory: Optional[Callable[..., str]] = None,
    stub_tail_file: Optional[Callable[..., str]] = None,
    stub_replace_text: Optional[Callable[..., str]] = None,
    stub_download_file: Optional[Callable[..., str]] = None,
    stub_call_python: Optional[Callable[..., str]] = None,
    raw_stdout: bool = False,
    web_verification: Optional[bool] = None,
    tool_call_mode: Optional[str] = None,
) -> str:
    """Run ``agentlib.app.main(argv)`` capturing stdout.

    ``agent.web_verification`` is off by default in the product; here it is switched on when a
    test supplies ``route_web`` / ``route_after_answer`` (or passes ``web_verification=True``).

    By default only the answer body is returned (Draft/Final labels and anything printed
    before ``Final:`` are stripped). Pass ``raw_stdout=True`` to assert on tool/log lines.
    """
    call_i = {"i": 0}

    def fake_call_ollama_chat(
        messages, primary_profile=None, enabled_tools=None, verbose=0, **kwargs
    ):  # noqa: ARG001
        idx = call_i["i"]
        call_i["i"] += 1
        if idx >= len(responses):
            return json.dumps({"action": "error", "error": f"no ollama response #{idx}"})
        return responses[idx]

    def fake_route_requires_websearch(
        user_query,
        today_str,
        primary_profile=None,
        enabled_tools=None,
        transcript_messages=None,
        **kwargs,
    ):  # noqa: ARG001
        return route_web

    def fake_route_after_answer(
        user_query,
        today_str,
        proposed_answer,
        primary_profile=None,
        enabled_tools=None,
        transcript_messages=None,
        **kwargs,
    ):  # noqa: ARG001
        return route_after_answer

    app = build_test_app(monkeypatch)
    if web_verification is None:
        web_verification = route_web is not None or route_after_answer is not None
    app.settings.set(("agent", "web_verification"), bool(web_verification))
    if tool_call_mode is not None:
        app.settings.set(("agent", "tool_call_mode"), tool_call_mode)
    from agentlib.tools import builtins as tool_builtins
    monkeypatch.setattr(app, "call_ollama_chat", fake_call_ollama_chat)
    app._cached_turn_deps = None
    monkeypatch.setattr(app, "route_requires_websearch", fake_route_requires_websearch)
    monkeypatch.setattr(app, "route_requires_websearch_after_answer", fake_route_after_answer)
    if stub_search_web is not None:
        monkeypatch.setattr(
            tool_builtins,
            "search_web",
            lambda query, params=None, settings=None: stub_search_web(query),
        )
    if stub_search_web_fetch_top is not None:
        monkeypatch.setattr(
            tool_builtins,
            "search_web_fetch_top",
            lambda query, params=None, settings=None: stub_search_web_fetch_top(query),
        )
    if stub_fetch_page is not None:
        from agentlib.coercion import scalar_to_str as _scalar_to_str
        from agentlib.tools import turn_support as _turn_support

        def _stub_fetch(url_or_params, settings=None):  # noqa: ARG001
            if isinstance(url_or_params, dict):
                urls = _turn_support.normalize_fetch_urls(
                    url_or_params, scalar_to_str_fn=_scalar_to_str
                )
                if not urls:
                    return stub_fetch_page("")
                if len(urls) == 1:
                    return stub_fetch_page(urls[0])
                return "\n\n---\n\n".join(stub_fetch_page(u) for u in urls)
            return stub_fetch_page(url_or_params or "")

        monkeypatch.setattr(tool_builtins, "fetch_page", _stub_fetch)
    if stub_write_file is not None:
        monkeypatch.setattr(tool_builtins, "write_file", lambda path, content: stub_write_file(path, content))
    if stub_read_file is not None:
        monkeypatch.setattr(tool_builtins, "read_file", lambda path: stub_read_file(path))
    if stub_run_command is not None:
        monkeypatch.setattr(tool_builtins, "run_command", lambda command: stub_run_command(command))
    if stub_list_directory is not None:
        monkeypatch.setattr(tool_builtins, "list_directory", lambda path: stub_list_directory(path))
    if stub_tail_file is not None:
        monkeypatch.setattr(tool_builtins, "tail_file", lambda path, lines=20: stub_tail_file(path, lines=lines))
    if stub_replace_text is not None:
        monkeypatch.setattr(
            tool_builtins,
            "replace_text",
            lambda path, pattern, replacement, replace_all=True: stub_replace_text(
                path, pattern, replacement, replace_all=replace_all
            ),
        )
    if stub_download_file is not None:
        monkeypatch.setattr(tool_builtins, "download_file", lambda url, path: stub_download_file(url, path))
    if stub_call_python is not None:
        monkeypatch.setattr(tool_builtins, "call_python", lambda code, globals=None: stub_call_python(code, globals=globals))

    from agentlib.app import main as app_main

    buf = io.StringIO()
    with redirect_stdout(buf):
        app_main(argv, app=app)
    if raw_stdout:
        return buf.getvalue()
    return normalize_cli_stdout_for_tests(buf.getvalue())


def j(**kwargs: Any) -> str:
    """Shorthand for model JSON lines."""
    return json.dumps(kwargs, separators=(",", ":"))
