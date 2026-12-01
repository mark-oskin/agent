from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentlib.session import AgentSession


def fork_embedded_session(parent_session: "AgentSession", *, app):
    """
    Clone ``parent_session`` message history and session-local settings into a new
    ``AgentSession`` that shares ``app`` (registry, prefs-backed wiring).

    The child's ``session_save_path`` is cleared so forks do not overwrite the parent's
    context auto-save file (``/context start_log``).
    """
    _, session = build_embedded_session(
        verbose=int(parent_session.verbose),
        primary_profile=parent_session.primary_profile,
        app=app,
    )
    session.inherit_fork_state_from(parent_session)
    return session


def build_embedded_session(
    *,
    verbose: int = 0,
    primary_profile=None,
    app=None,
    python_fork_agent=None,
    python_fork_background_agent=None,
    python_delegate_line=None,
    python_host_command=None,
    python_enqueue_line=None,
    mcp_notify=None,
):
    """
    Create an `AgentSession` suitable for embedding in other Python programs.

    This is the same wiring the CLI uses for interactive mode
    (``AgentApp.build_session``), but without the stdin loop. Callers can drive the session via:

      session.execute_line("...")              # normal
      session.execute_line("...", emit=emit)   # typed events stream as they occur

    Slash commands (e.g. `/set ...`, `/run_command ...`, `/call_python ...`, ``/load`` / ``/unload``)
    and shell shorthand ``! CMD`` work the same way in embedded mode.

    Optional ``python_fork_agent`` / ``python_fork_background_agent`` / ``python_delegate_line`` / ``python_host_command`` hooks
    enable ``/call_python`` helpers (``fork_agent``, ``ai(..., agent_name)``, ``list_agents``, etc.)
    in multi-agent hosts.

    Parameters
    ----------
    primary_profile:
        Override the prefs primary LLM profile for this session only. For local Ollama,
        use ``LlmProfile(backend=\"ollama\", model=\"name:tag\")`` to pin a model.
    app:
        Reuse an existing ``AgentApp`` (same registry/settings); omit on first session.
    mcp_notify:
        Optional ``callable(text)`` that receives ``[mcp] …`` status lines (connection errors,
        background reconnect results) instead of stderr; may be called from any thread.
        Full-screen hosts should pass one. Installed on the app (``AgentApp.set_mcp_notifier``).
    """
    from agentlib import prompt_templates_io
    from agentlib.app import default_app
    from agentlib.llm.profile import default_primary_llm_profile
    from agentlib.skills.loader import load_skills_from_dir

    reuse_app = app is not None
    if not reuse_app:
        app = default_app()
    if mcp_notify is not None:
        app.set_mcp_notifier(mcp_notify)
    raw_prefs, st = app.load_session_defaults(reload_plugins=not reuse_app)

    skills_map = st.get("skills")
    if not isinstance(skills_map, dict) or not skills_map:
        skills_map = load_skills_from_dir(app.resolved_skills_dir(raw_prefs))

    templates = st.get("prompt_templates")
    if not isinstance(templates, dict) or not templates:
        templates = prompt_templates_io.load_prompt_templates_from_dir(
            app.resolved_prompt_templates_dir(raw_prefs)
        )

    template_default = (st.get("prompt_template_default") or "").strip() or "coding"
    system_prompt, system_prompt_path, prompt_template = app.resolve_session_prompt(
        st, templates, template_default
    )

    session = app.build_session(
        verbose=int(verbose),
        second_opinion_enabled=bool(st.get("second_opinion_enabled", False)),
        cloud_ai_enabled=bool(st.get("cloud_ai_enabled", False)),
        save_context_path=st.get("save_context_path"),
        enabled_tools=set(st.get("enabled_tools") or set(app.registry.core_tools)),
        enabled_toolsets=set(st.get("enabled_toolsets") or set()),
        primary_profile=primary_profile
        if primary_profile is not None
        else (st.get("primary_profile") or default_primary_llm_profile()),
        reviewer_hosted_profile=st.get("reviewer_hosted_profile"),
        reviewer_ollama_model=st.get("reviewer_ollama_model"),
        skills_map=skills_map,
        prompt_templates=templates,
        prompt_template_default=template_default,
        prompt_templates_dir=app.resolved_prompt_templates_dir(raw_prefs),
        skills_dir=app.resolved_skills_dir(raw_prefs),
        tools_dir=app.resolved_tools_dir(raw_prefs),
        context_cfg=st.get("context_manager"),
        system_prompt_override=system_prompt,
        system_prompt_path=system_prompt_path,
        session_prompt_template=prompt_template,
        python_fork_agent=python_fork_agent,
        python_fork_background_agent=python_fork_background_agent,
        python_delegate_line=python_delegate_line,
        python_host_command=python_host_command,
        python_enqueue_line=python_enqueue_line,
    )
    session.seed_mcp_tools_if_connected()
    return app, session
