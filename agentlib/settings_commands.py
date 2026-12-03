"""The settings commands: ``/set``, ``/show``, ``/reset``, ``/save``, ``/lock``, ``/tools``,
``/prompt`` and ``/template``.

Three rules shape them:

- A setting is a name with a value: ``/set NAME VALUE``, ``/show NAME``, ``/reset NAME``.
  A bare name is a core setting (``streaming``); ``PREFIX.KEY`` belongs to a component
  (``ollama.host``, ``options.temperature``, or an extension id such as ``code_pipeline``).
- A collection of named things is a noun command with the verb second (``/tools enable web``).
- An action is its own command (``/save``, ``/lock``).

Each setting has exactly one name and each command one spelling. Extensions add settings by
declaring them (``registry.register_settings``); they then work with the same three commands.
"""

from __future__ import annotations

import json
import os
import shlex
from typing import TYPE_CHECKING, List, Optional, Tuple

import requests

from agentlib import prompts as agent_prompts
from agentlib.coercion import coerce_verbose_level
from agentlib.llm.calls import DEFAULT_TOOL_CALL_MODE
from agentlib.llm.discovery import fetch_ollama_model_show
from agentlib.llm.profile import preserved_request_options
from agentlib.llm.request_options import parse_request_option_scalar_value
from agentlib.settings import (
    DEFAULT_SETTINGS,
    SETTING_CHOICES,
    SETTING_HELP,
    format_setting_value,
    resolve_setting_name,
    setting_name,
)

if TYPE_CHECKING:
    from agentlib.session import AgentSession, SessionLineResult

SAVE_HINT = "(/save to keep it)"

# Settings with their own logic. They are not plain keys of the prefs groups.
SPECIAL_SETTINGS = {
    "model": "The model that answers: an Ollama model name, or: hosted URL MODEL [API_KEY].",
    "reviewer": "The second-opinion model: off, on, an Ollama model name, or: hosted URL MODEL [API_KEY].",
    "verbose": "Diagnostic output level, 0 to 3.",
    "options": "Generation options sent with each request, set one at a time as options.NAME.",
}

# Prefs keys that another command owns; /set points there instead of offering a second route.
MANAGED_SETTINGS = {
    "ollama.model": "/set model NAME",
    "ollama.reviewer_model": "/set reviewer NAME",
    "mcp_enabled": "/mcp enable or /mcp disable",
    "mcp_servers": "/mcp add or /mcp remove",
}

# First words of the old /set grammar, and what replaced each.
_OLD_SET_FORMS = {
    "enable": "/set NAME on  (for a tool: /tools enable NAME)",
    "disable": "/set NAME off  (for a tool: /tools disable NAME)",
    "agent": "/set NAME VALUE, /show NAME, /reset NAME",
    "ollama": "/set ollama.NAME VALUE, /show ollama",
    "openai": "/set openai.NAME VALUE, /show openai",
    "tools": "/tools",
    "system_prompt": "/prompt",
    "prompt_template": "/template",
    "context": "/set context_manager on|off, /set context_tokens N (see /show all)",
    "primary": "/set model hosted URL MODEL [API_KEY], /set options.NAME VALUE",
    "second_opinion": "/set reviewer off|on|NAME",
    "extensions": "/set ID.NAME VALUE, /show ID",
    "save": "/save",
    "lock": "/lock",
}

SET_USAGE = (
    "Usage:\n"
    "  /set NAME VALUE     change a setting (switches take on or off)\n"
    "  /show [NAME|all]    print one setting, the changed ones, or all of them\n"
    "  /reset NAME         put a setting back to its default\n"
    "  /save [full]        write the settings to the prefs file\n"
    "  /lock               freeze settings for the rest of this session\n"
    "Related: /tools, /prompt, /template, /mcp\n"
    "Examples:\n"
    "  /set model qwen3:8b\n"
    "  /set streaming off\n"
    "  /set thinking high\n"
    "  /set options.temperature 0.2\n"
    "  /set ollama.host http://localhost:11434"
)


def _out(text: str) -> "SessionLineResult":
    from agentlib.session import SessionLineResult

    return SessionLineResult(output=(text or "").rstrip("\n"))


def _split(session: "AgentSession", line: str, cmd: str) -> Tuple[Optional[List[str]], Optional["SessionLineResult"]]:
    try:
        return shlex.split(line), None
    except ValueError as e:
        return None, _out(f"{cmd}: {e}")


def _locked(session: "AgentSession") -> Optional["SessionLineResult"]:
    if session.settings_locked:
        return _out(session._SETTINGS_LOCK_MSG)
    return None


# --- names ---------------------------------------------------------------------------------


def _norm(name: str) -> str:
    return (name or "").strip().lower().replace("-", "_")


def _extension_key(session: "AgentSession", name: str) -> Optional[Tuple[str, str]]:
    """``(ext_id, key)`` when ``name`` is ``ID.KEY`` for an extension that has settings."""
    if "." not in name:
        return None
    ext_id, key = name.split(".", 1)
    for known in session.settings.extension_ids():
        if known.lower() == ext_id:
            return known, key
    return None


def setting_names(session: "AgentSession") -> List[str]:
    """Every name ``/set`` accepts right now, for ``/show all`` and Tab completion."""
    names = [n for n in SPECIAL_SETTINGS if n != "options"]
    names += [
        setting_name(g, k)
        for g in ("agent", "ollama", "openai")
        for k in DEFAULT_SETTINGS[g]
        if setting_name(g, k) not in MANAGED_SETTINGS
    ]
    names += [f"options.{k}" for k in sorted(session.primary_profile.request_options)]
    for ext_id in session.settings.extension_ids():
        names += [f"{ext_id}.{k}" for k in sorted(session.settings.extension_values(ext_id))]
    return names


def _unknown(session: "AgentSession", name: str) -> str:
    import difflib

    close = difflib.get_close_matches(name, setting_names(session), n=3, cutoff=0.6)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    return f"No setting named {name!r}.{hint} /show all lists them."


# --- reading -------------------------------------------------------------------------------


def _model_value(session: "AgentSession") -> str:
    return session._format_session_primary_llm_line(session.primary_profile)


def _reviewer_value(session: "AgentSession") -> str:
    if not session.second_opinion_on:
        return "off"
    return session._format_session_reviewer_line(
        session.reviewer_hosted_profile, session.reviewer_ollama_model
    )


def _value_text(session: "AgentSession", name: str) -> Optional[str]:
    """Current value of one setting as text, or None when there is no such setting."""
    if name == "model":
        return _model_value(session)
    if name == "reviewer":
        return _reviewer_value(session)
    if name == "verbose":
        return str(session.verbose)
    if name.startswith("options."):
        ro = session.primary_profile.request_options
        key = name.split(".", 1)[1]
        return format_setting_value(ro[key]) if key in ro else None
    path = resolve_setting_name(name)
    if path is not None:
        return format_setting_value(session.settings.get(path))
    ext = _extension_key(session, name)
    if ext is not None:
        values = session.settings.extension_values(ext[0])
        return format_setting_value(values[ext[1]]) if ext[1] in values else None
    return None


def _help_text(session: "AgentSession", name: str) -> str:
    if name in SPECIAL_SETTINGS:
        return SPECIAL_SETTINGS[name]
    if name.startswith("options."):
        return "Generation option sent with each request."
    if name in SETTING_HELP:
        return SETTING_HELP[name]
    ext = _extension_key(session, name)
    return session.settings.extension_help(*ext) if ext else ""


def _row(session: "AgentSession", name: str, *, describe: bool) -> str:
    line = f"{name} = {_value_text(session, name)}"
    about = _help_text(session, name) if describe else ""
    return f"{line:<40}  {about}".rstrip() if about else line


def _changed_names(session: "AgentSession") -> List[str]:
    changed = set(session.settings.changed_names())
    out = ["model", "reviewer"]
    if session.verbose:
        out.append("verbose")
    for name in setting_names(session):
        if name in SPECIAL_SETTINGS:
            continue
        ext = _extension_key(session, name)
        if name.startswith("options."):
            out.append(name)
        elif ext is not None:
            default = session.settings._extension_defaults.get(ext[0], {}).get(ext[1], None)
            if session.settings.extension_values(ext[0]).get(ext[1]) != default:
                out.append(name)
        elif name in changed:
            out.append(name)
    return out


def cmd_show(session: "AgentSession", line: str) -> "SessionLineResult":
    toks, err = _split(session, line, "/show")
    if err:
        return err
    args = toks[1:]
    if args and args[0].lower() in ("help", "-h", "--help"):
        return _out(
            "Usage:\n"
            "  /show               settings that differ from their defaults\n"
            "  /show all           every setting, with a one-line description\n"
            "  /show NAME          one setting (or a group: /show ollama, /show options)\n"
            "  /show models        local Ollama models on this machine\n"
            "  /show model NAME info   details of one local Ollama model"
        )
    if not args:
        rows = [_row(session, n, describe=False) for n in _changed_names(session)]
        return _out("\n".join(rows) + "\n(/show all lists every setting)")
    name = _norm(args[0])
    if name == "all":
        return _out("\n".join(_row(session, n, describe=True) for n in setting_names(session)))
    if name == "models":
        try:
            names = session._fetch_ollama_local_model_names()
        except Exception as e:
            return _out(f"/show models error: {e}")
        return _out("\n".join(names) if names else "(no models returned)")
    if name == "model" and len(args) >= 3 and args[-1].lower() == "info":
        return _show_model_info(session, " ".join(args[1:-1]))
    if len(args) > 1:
        return _out("Usage: /show [NAME|all]   (try /show help)")
    if name in MANAGED_SETTINGS:
        return _out(f"{name} = {format_setting_value(session.settings.get(resolve_setting_name(name)))}")
    if _value_text(session, name) is not None:
        row = _row(session, name, describe=True)
        choices = SETTING_CHOICES.get(name)
        return _out(row + (f"\nValues: {', '.join(choices)}" if choices else ""))
    group = [n for n in setting_names(session) if n.startswith(name + ".")]
    if group:
        return _out("\n".join(_row(session, n, describe=True) for n in group))
    if name == "options":
        return _out("(no generation options set; add one with /set options.NAME VALUE)")
    return _out(_unknown(session, name))


def _show_model_info(session: "AgentSession", model_name: str) -> "SessionLineResult":
    if getattr(session.primary_profile, "backend", "") != "ollama":
        return _out("/show model NAME info only works when the model is a local Ollama one.")
    base = (session.settings.get_str(("ollama", "host"), "") or "http://localhost:11434").rstrip("/")
    try:
        data = fetch_ollama_model_show(base, model_name.strip(), http_post=requests.post, timeout=60)
    except Exception as e:
        return _out(f"/show model … info error: {e}")
    return _out(json.dumps(data, ensure_ascii=False, indent=2))


# --- writing -------------------------------------------------------------------------------


def _hosted_profile(session: "AgentSession", args: List[str], what: str):
    """Profile for ``hosted URL MODEL [API_KEY]``; raises ValueError with the usage."""
    if len(args) < 3:
        raise ValueError(f"Usage: /set {what} hosted URL MODEL [API_KEY]")
    url, model = args[1], args[2]
    if not url.startswith(("http://", "https://")):
        raise ValueError("The URL must start with http:// or https://")
    return session._LlmProfile(
        backend="hosted", base_url=url, model=model, api_key=args[3] if len(args) > 3 else ""
    )


def _set_model(session: "AgentSession", args: List[str]) -> str:
    kept = preserved_request_options(session.primary_profile)
    if args[0].lower() == "hosted":
        profile = _hosted_profile(session, args, "model")
        note = "" if profile.api_key.strip() else "\nNote: no API key given; requests will fail until one is set."
    else:
        if len(args) != 1:
            raise ValueError("Usage: /set model NAME   or   /set model hosted URL MODEL [API_KEY]")
        session._settings_set(("ollama", "model"), args[0])
        profile = session._default_primary_llm_profile()
        note = ""
    profile.request_options = kept
    session.primary_profile = profile
    return f"model = {_model_value(session)}  {SAVE_HINT}{note}"


def _set_reviewer(session: "AgentSession", args: List[str]) -> str:
    first = args[0].lower()
    if first == "off" and len(args) == 1:
        session.second_opinion_on = False
    elif first == "on" and len(args) == 1:
        session.second_opinion_on = True
    elif first == "hosted":
        session.reviewer_hosted_profile = _hosted_profile(session, args, "reviewer")
        session.reviewer_ollama_model = None
        session.second_opinion_on = True
    elif len(args) == 1:
        session.reviewer_hosted_profile = None
        session.reviewer_ollama_model = args[0]
        session.second_opinion_on = True
    else:
        raise ValueError("Usage: /set reviewer off|on|NAME   or   /set reviewer hosted URL MODEL [API_KEY]")
    return f"reviewer = {_reviewer_value(session)}  {SAVE_HINT}"


def _set_verbose(session: "AgentSession", args: List[str]) -> str:
    if len(args) != 1 or not args[0].isdigit() or int(args[0]) > 3:
        raise ValueError("verbose is 0, 1, 2 or 3")
    session.verbose = coerce_verbose_level(int(args[0]))
    return session._verbose_ack_message(session.verbose)


def cmd_set(session: "AgentSession", line: str) -> "SessionLineResult":
    toks, err = _split(session, line, "/set")
    if err:
        return err
    args = toks[1:]
    if not args or args[0].lower() in ("help", "-h", "--help"):
        return _out(SET_USAGE)
    blocked = _locked(session)
    if blocked:
        return blocked
    name, value_args = _norm(args[0]), args[1:]
    if name in MANAGED_SETTINGS:
        return _out(f"{name} is changed with {MANAGED_SETTINGS[name]}.")
    known = (
        name in ("model", "reviewer", "verbose")
        or name.startswith("options.")
        or resolve_setting_name(name) is not None
        or _extension_key(session, name) is not None
    )
    if not known:
        if name in _OLD_SET_FORMS:
            return _out(f"/set {name} is gone. Use: {_OLD_SET_FORMS[name]}")
        return _out(_unknown(session, name))
    if not value_args:
        return _out(f"Usage: /set {name} VALUE   (now: {_value_text(session, name)})")
    try:
        if name == "model":
            return _out(_set_model(session, value_args))
        if name == "reviewer":
            return _out(_set_reviewer(session, value_args))
        if name == "verbose":
            return _out(_set_verbose(session, value_args))
        text = " ".join(value_args)
        if name.startswith("options."):
            key = name.split(".", 1)[1]
            if not key:
                raise ValueError("Usage: /set options.NAME VALUE")
            session.primary_profile.request_options[key] = parse_request_option_scalar_value(text)
        elif resolve_setting_name(name) is not None:
            path = resolve_setting_name(name)
            session._settings_set(path, session.settings.set_from_text(name, text))
        else:
            ext_id, key = _extension_key(session, name)
            session.settings.extension_set_from_text(ext_id, key, text)
            name = f"{ext_id}.{_norm(key)}"
    except ValueError as e:
        return _out(str(e))
    return _out(f"{name} = {_value_text(session, name)}  {SAVE_HINT}")


def cmd_reset(session: "AgentSession", line: str) -> "SessionLineResult":
    toks, err = _split(session, line, "/reset")
    if err:
        return err
    if len(toks) != 2 or toks[1].lower() in ("help", "-h", "--help"):
        return _out("Usage: /reset NAME   (put one setting back to its default)")
    blocked = _locked(session)
    if blocked:
        return blocked
    name = _norm(toks[1])
    if name in MANAGED_SETTINGS:
        return _out(f"{name} is changed with {MANAGED_SETTINGS[name]}.")
    try:
        if name == "model":
            kept = preserved_request_options(session.primary_profile)
            session.settings.reset("ollama.model")
            session.primary_profile = session._default_primary_llm_profile()
            session.primary_profile.request_options = kept
        elif name == "reviewer":
            session.second_opinion_on = False
            session.reviewer_hosted_profile = None
            session.reviewer_ollama_model = None
        elif name == "verbose":
            session.verbose = 0
        elif name == "options":
            session.primary_profile.request_options.clear()
            return _out(f"options cleared  {SAVE_HINT}")
        elif name.startswith("options."):
            if session.primary_profile.request_options.pop(name.split(".", 1)[1], None) is None:
                return _out(_unknown(session, name))
            return _out(f"{name} removed  {SAVE_HINT}")
        elif resolve_setting_name(name) is not None:
            session.settings.reset(name)
        elif _extension_key(session, name) is not None:
            session.settings.extension_reset(*_extension_key(session, name))
        else:
            return _out(_unknown(session, name))
    except ValueError as e:
        return _out(str(e))
    return _out(f"{name} = {_value_text(session, name)}  {SAVE_HINT}")


def cmd_save(session: "AgentSession", line: str) -> "SessionLineResult":
    toks, err = _split(session, line, "/save")
    if err:
        return err
    args = [t.lower() for t in toks[1:]]
    if args not in ([], ["full"]):
        return _out("Usage: /save [full]   (full writes every setting, not only the changed ones)")
    blocked = _locked(session)
    if blocked:
        return blocked
    try:
        payload = session._build_agent_prefs_payload(
            primary_profile=session.primary_profile,
            second_opinion_on=session.second_opinion_on,
            cloud_ai_enabled=session.cloud_ai_enabled,
            enabled_tools=session.enabled_tools,
            enabled_toolsets=session.enabled_toolsets,
            reviewer_hosted_profile=session.reviewer_hosted_profile,
            reviewer_ollama_model=session.reviewer_ollama_model,
            session_save_path=session.session_save_path,
            system_prompt_override=(
                session.session_system_prompt if session._system_prompt_explicit else None
            ),
            system_prompt_path_override=(
                session.session_system_prompt_path if session._system_prompt_explicit else None
            ),
            prompt_templates=session.prompt_templates if session._prompt_templates_explicit else None,
            prompt_template_default=(
                session.template_default if session._prompt_template_default_explicit else None
            ),
            verbose_level=session.verbose,
            full_snapshot=bool(args),
        )
        session._write_agent_prefs_file(payload)
    except OSError as e:
        return _out(f"/save error: {e}")
    return _out(f"Saved settings to {session._agent_prefs_path()!r}.")


def cmd_lock(session: "AgentSession", line: str) -> "SessionLineResult":
    if session.settings_locked:
        return _out("Settings are already locked for this session.")
    session.settings_locked = True
    return _out(
        "Settings, tools, prompts and MCP servers are locked for this session. "
        "There is no unlock; start a new session to change them."
    )


# --- /tools --------------------------------------------------------------------------------

_TOOLS_USAGE = (
    "Usage:\n"
    "  /tools                 list tools and toolsets\n"
    "  /tools enable NAME     turn a tool or toolset on\n"
    "  /tools disable NAME    turn a tool or toolset off\n"
    "  /tools describe NAME   what a tool does and its arguments\n"
    "  /tools reload          load the plugin toolsets again"
)


def _tools_list(session: "AgentSession") -> str:
    reg = session._registry
    lines = [reg.format_settings_tools_list(session.enabled_tools)]
    toolsets = reg.plugin_toolsets
    if toolsets:
        lines.append("\nToolsets (plugins):")
        for nm in sorted(toolsets):
            ts_on = nm in session.enabled_toolsets
            desc = str((toolsets.get(nm) or {}).get("description") or "").strip()
            lines.append(f"  [{'on' if ts_on else 'off'}] {nm}" + (f" — {desc}" if desc else ""))
            for tid in sorted(reg.plugin_tools_for_toolset(nm)):
                on = ts_on and tid in session.enabled_tools
                why = "" if on else (" (toolset off)" if not ts_on else " (tool disabled)")
                lines.append(f"       - {'on' if on else 'off'} {tid}{why}")
    lines.append("\n/tools enable NAME · /tools disable NAME · /tools describe NAME")
    return "\n".join(lines)


def _tools_switch(session: "AgentSession", phrase: str, enable: bool) -> str:
    reg = session._registry
    nm = phrase.strip().lower()
    word = "enabled" if enable else "disabled"
    if nm in reg.plugin_toolsets:
        tools = reg.plugin_tools_for_toolset(nm)
        if enable:
            session.enabled_toolsets.add(nm)
            session.enabled_tools.update(tools)
        else:
            session.enabled_toolsets.discard(nm)
            session.enabled_tools.difference_update(tools)
        return f"Toolset {word}: {nm}  {SAVE_HINT}"
    tool = reg.normalize_tool_name(phrase)
    if not tool:
        return reg.format_unknown_tool_hint(phrase)
    if enable:
        session.enabled_tools.add(tool)
    else:
        session.enabled_tools.discard(tool)
    return f"Tool {word}: {tool}  {SAVE_HINT}"


def _tools_describe(session: "AgentSession", name: str) -> str:
    reg = session._registry
    nm = name.strip().lower()
    if nm in reg.plugin_toolsets:
        desc = str((reg.plugin_toolsets.get(nm) or {}).get("description") or "").strip()
        tools = "\n".join("  - " + t for t in sorted(reg.plugin_tools_for_toolset(nm)))
        return f"Toolset: {nm}\nDescription: {desc or '(none)'}\nTools:\n{tools}"
    return reg.describe_tool_call_contract(name.strip())


def cmd_tools(session: "AgentSession", line: str) -> "SessionLineResult":
    toks, err = _split(session, line, "/tools")
    if err:
        return err
    verb = toks[1].lower() if len(toks) > 1 else "list"
    rest = " ".join(toks[2:])
    if verb == "list" and not rest:
        return _out(_tools_list(session))
    if verb == "describe" and rest:
        return _out(_tools_describe(session, rest))
    if verb in ("enable", "disable") and rest:
        return _locked(session) or _out(_tools_switch(session, rest, verb == "enable"))
    if verb == "reload" and not rest:
        blocked = _locked(session)
        if blocked:
            return blocked
        session._registry.load_plugin_toolsets(session.tools_dir)
        session._registry.register_aliases()
        if getattr(session, "_host_app", None) is not None:
            try:
                session._mcp_refresh_connections(announce=False)
            except Exception:
                pass
        return _out(f"Reloaded plugin toolsets from {session.tools_dir!r}.")
    return _out(_TOOLS_USAGE)


# --- /prompt -------------------------------------------------------------------------------

_PROMPT_USAGE = (
    "Usage:\n"
    "  /prompt show         the system prompt in effect\n"
    "  /prompt set TEXT     replace it with TEXT\n"
    "  /prompt file PATH    replace it with the contents of a file\n"
    "  /prompt save PATH    write the prompt in effect to a file\n"
    "  /prompt pin          freeze the prompt in effect as this session's prompt\n"
    "  /prompt reset        back to the built-in prompt"
)


def _effective_prompt(session: "AgentSession", *, for_show: bool = False) -> str:
    kwargs: dict = {}
    if for_show:
        hosted = session.reviewer_hosted_profile
        kwargs["include_second_opinion"] = bool(
            session.second_opinion_on
            or (
                hosted is not None
                and getattr(hosted, "backend", "") == "hosted"
                and (getattr(hosted, "api_key", "") or "").strip()
            )
            or (session.cloud_ai_enabled and session.settings.get_str(("openai", "api_key"), "").strip())
        )
    return agent_prompts.effective_system_instruction_text_for_tools(
        session.session_system_prompt,
        frozenset(session.enabled_tools),
        tool_call_mode=session.settings.get_str(("agent", "tool_call_mode"), DEFAULT_TOOL_CALL_MODE),
        primary_profile=session.primary_profile,
        **kwargs,
    )


def _use_prompt(session: "AgentSession", text: Optional[str], path: Optional[str] = None) -> None:
    session.session_system_prompt = text
    session.session_system_prompt_path = path
    session.session_prompt_template = None
    session._system_prompt_explicit = text is not None


def cmd_prompt(session: "AgentSession", line: str) -> "SessionLineResult":
    toks, err = _split(session, line, "/prompt")
    if err:
        return err
    verb = toks[1].lower() if len(toks) > 1 else ""
    rest = " ".join(toks[2:]).strip()
    if verb == "show" and not rest:
        body = _effective_prompt(session, for_show=True)
        if session.session_system_prompt_path:
            source = f"from file {session.session_system_prompt_path!r}"
        elif session.session_system_prompt is not None:
            source = "set for this session"
        else:
            source = "built-in"
        return _out(f"System prompt ({len(body)} chars, {source}):\n{body}")
    if verb not in ("set", "file", "save", "pin", "reset"):
        return _out(_PROMPT_USAGE)
    blocked = _locked(session)
    if blocked:
        return blocked
    if verb == "pin" and not rest:
        body = _effective_prompt(session)
        _use_prompt(session, body)
        return _out(f"System prompt pinned ({len(body)} chars).  {SAVE_HINT}")
    if verb == "reset" and not rest:
        _use_prompt(session, None)
        return _out("System prompt reset to the built-in one.")
    if verb == "set" and rest:
        _use_prompt(session, rest)
        return _out(f"System prompt set ({len(rest)} chars).  {SAVE_HINT}")
    if verb == "file" and rest:
        path = os.path.expanduser(rest)
        try:
            with open(path, "r", encoding="utf-8") as f:
                body = f.read()
        except OSError as e:
            return _out(f"/prompt file: {e}")
        if not body.strip():
            return _out("That file is empty.")
        _use_prompt(session, body, os.path.abspath(path))
        return _out(f"System prompt loaded from {path!r} ({len(body)} chars).  {SAVE_HINT}")
    if verb == "save" and rest:
        path = os.path.expanduser(rest)
        body = _effective_prompt(session)
        try:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(body)
        except OSError as e:
            return _out(f"/prompt save: {e}")
        return _out(f"Wrote the system prompt ({len(body)} chars) to {path!r}.")
    return _out(_PROMPT_USAGE)


# --- /template -----------------------------------------------------------------------------

_TEMPLATE_USAGE = (
    "Usage:\n"
    "  /template list             the prompt templates\n"
    "  /template show             the template in use\n"
    "  /template use NAME         use a template for this session\n"
    "  /template default NAME     make a template the default\n"
    "  /template set NAME TEXT    create or replace a template\n"
    "  /template delete NAME      delete a template you created"
)


def cmd_template(session: "AgentSession", line: str) -> "SessionLineResult":
    toks, err = _split(session, line, "/template")
    if err:
        return err
    verb = toks[1].lower() if len(toks) > 1 else ""
    name = toks[2].strip() if len(toks) > 2 else ""
    templates = session.prompt_templates
    if verb == "list" and not name:
        rows = []
        for nm in sorted(templates):
            obj = templates.get(nm) or {}
            desc = str(obj.get("description") or "").strip() if isinstance(obj, dict) else ""
            mark = " (in use)" if session.session_prompt_template == nm else (
                " (default)" if session.template_default == nm else ""
            )
            rows.append(f"- {nm}{mark}" + (f": {desc}" if desc else ""))
        return _out("\n".join(rows) or "(no prompt templates)")
    if verb == "show" and not name:
        active = session.session_prompt_template or session.template_default
        body = agent_prompts.resolve_prompt_template_text(active, templates) or ""
        return _out(f"Template in use: {active!r} ({len(body)} chars):\n{body}")
    if verb not in ("use", "default", "set", "delete") or not name:
        return _out(_TEMPLATE_USAGE)
    blocked = _locked(session)
    if blocked:
        return blocked
    if verb == "set":
        text = " ".join(toks[3:]).strip()
        if not text:
            return _out("Usage: /template set NAME TEXT")
        old = templates.get(name) or {}
        desc = str(old.get("description") or "") if isinstance(old, dict) else ""
        templates[name] = {"kind": "overlay", "description": desc, "text": text}
        session._prompt_templates_explicit = True
        return _out(f"Template {name!r} saved for this session.  {SAVE_HINT}")
    if len(toks) != 3:
        return _out(_TEMPLATE_USAGE)
    if name not in templates:
        return _out(f"No template named {name!r}. /template list shows them.")
    if verb == "use":
        text = agent_prompts.resolve_prompt_template_text(name, templates)
        if not text:
            return _out(f"Template {name!r} has no text.")
        session.session_system_prompt = text
        session.session_system_prompt_path = None
        session.session_prompt_template = name
        # Choosing a template is not a prompt override: /save must not store its text as one.
        session._system_prompt_explicit = False
        return _out(f"Using template {name!r} for this session.")
    if verb == "default":
        session.template_default = name
        session._prompt_template_default_explicit = True
        return _out(f"Default template is now {name!r}.  {SAVE_HINT}")
    if os.path.isfile(os.path.join(session.prompt_templates_dir, f"{name}.json")):
        return _out(
            f"Template {name!r} is a file in {session.prompt_templates_dir!r} and is not deleted here. "
            "Override it with /template set, or remove the file."
        )
    templates.pop(name, None)
    if session.session_prompt_template == name:
        session.session_prompt_template = None
    session._prompt_templates_explicit = True
    return _out(f"Deleted template {name!r}.  {SAVE_HINT}")
