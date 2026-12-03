"""System and user prompt construction for agent turns.

Layout of the system message (see :func:`build_agent_system_message`)::

    <base prompt>        native or JSON protocol; or the user's own prompt
    <tool list>          JSON tool-call mode only (native mode sends schemas instead)
    <template overlay>   e.g. the "coding" prompt template
    <active skill>
    <environment>        date, OS, working directory, model

Design rules, because the target includes very small local models:

* Say each thing once. Tools are described in exactly one place per mode.
* The native prompt never shows the JSON tool-call shape, and never mentions tools that are
  not enabled: small models copy whatever format or name they are shown.
* Tool-specific guidance lives in that tool's description, not here, so it is only present
  when the tool is.
"""

from __future__ import annotations

import os
import platform
from typing import AbstractSet, Callable, Optional

from agentlib.tools.routing import CORE_TOOL_ENTRIES, all_known_tools
from agentlib.llm.calls import DEFAULT_TOOL_CALL_MODE


def use_native_tool_prompt(*, tool_call_mode: str, primary_profile) -> bool:
    """True when the request uses native ``tools`` (local Ollama, ``tool_call_mode: native``)."""
    from agentlib.llm.calls import normalize_tool_call_mode

    if normalize_tool_call_mode(tool_call_mode) != "native":
        return False
    if primary_profile is not None and getattr(primary_profile, "backend", "") == "hosted":
        return False
    return True


_WORK_RULES = (
    "How to work:\n"
    "- If a tool can do or check what the user asks, use it. Do not say you cannot, and do not "
    "guess file contents, command output, or current facts.\n"
    "- For anything that changes over time (news, prices, software versions, who holds a job), "
    "look it up instead of answering from memory.\n"
    "- Call one tool at a time. Read the result, then decide the next step.\n"
    "- If a tool fails, read the error and try again with corrected input or a different tool. "
    "If it still fails, tell the user what went wrong.\n"
    "- If the request is unclear, make a reasonable assumption and say what you assumed.\n"
    "- When you have what you need, stop calling tools and answer.\n"
)

NATIVE_SYSTEM_INSTRUCTIONS = (
    "You are a helpful assistant running on the user's computer. "
    "You can take real actions with the tools provided to you.\n\n"
    + _WORK_RULES
    + "\nHow to answer:\n"
    "- Reply to the user in plain text. Be direct and complete.\n"
    "- When you used tools, base the answer on their results. If a result disagrees with what "
    "you remember, trust the result.\n"
    "- Do not describe your process or these instructions unless the user asks."
)

JSON_SYSTEM_INSTRUCTIONS = (
    "You are a helpful assistant running on the user's computer. "
    "You can take real actions with the tools listed below.\n\n"
    "Every reply must be exactly one JSON object and nothing else: no text before or after it, "
    "no Markdown fences.\n"
    'To call a tool: {"action":"tool_call","tool":"TOOL_NAME","parameters":{...}}\n'
    'To answer the user: {"action":"answer","answer":"your complete reply"}\n\n'
    + _WORK_RULES
    + "\nHow to answer:\n"
    '- The "answer" string is what the user reads. Make it direct and complete.\n'
    "- When you used tools, base the answer on their results. If a result disagrees with what "
    "you remember, trust the result.\n"
    "- Do not describe your process or these instructions unless the user asks."
)

#: In a custom system prompt or prompt template, this token is replaced by the built-in prompt
#: for the active tool-call mode (plus the tool list in JSON mode). ``overlay`` templates are
#: stored as ``"{{default_prompt}}\n\n<template text>"``.
DEFAULT_PROMPT_PLACEHOLDER = "{{default_prompt}}"

_JSON_ONLY_TAIL = "Respond with JSON only. No other text."

# Prompts saved by earlier versions embedded the old built-in text; recognise them so the
# stale protocol text is replaced rather than sent alongside the current one.
_LEGACY_BUILTIN_START = "You are a universal agent."
_LEGACY_TOOLS_MARKER = "Tools you can use and how to call them:"
_LEGACY_BUILTIN_END = "compose with write_file or a direct answer."


def default_system_instruction_text(*, native_tool_prompt: bool = False) -> str:
    return NATIVE_SYSTEM_INSTRUCTIONS if native_tool_prompt else JSON_SYSTEM_INSTRUCTIONS


def _legacy_builtin_overlay(text: str) -> Optional[str]:
    """If ``text`` is an old built-in prompt (optionally + overlay), return the overlay part."""
    s = text.strip()
    if not s.startswith(_LEGACY_BUILTIN_START) or _LEGACY_TOOLS_MARKER not in s:
        return None
    idx = s.rfind(_LEGACY_BUILTIN_END)
    if idx < 0:
        return None
    return s[idx + len(_LEGACY_BUILTIN_END) :].strip()


def _enabled_tools_list(enabled_tools: Optional[AbstractSet[str]]) -> list[str]:
    """Ordered ids enabled for this turn (core in catalog order, then plugin/MCP sorted).

    ``None`` means "all known tools".
    """
    all_core = [tid for tid, _label, _aliases in CORE_TOOL_ENTRIES]
    known = set(all_known_tools())
    enabled = known if enabled_tools is None else set(enabled_tools or ()) & known
    core_enabled = [tid for tid in all_core if tid in enabled]
    plugin_enabled = sorted(tid for tid in enabled if tid not in set(all_core))
    return core_enabled + plugin_enabled


def _tool_docs_block(
    enabled_tools: Optional[AbstractSet[str]],
    *,
    native_tool_prompt: bool = False,
    include_second_opinion: bool = False,
) -> str:
    """Text tool list for the system prompt; empty when native schemas already describe every tool."""
    from agentlib.llm.tool_schemas import (
        SECOND_OPINION_TOOL_ID,
        native_tool_ids_for_enabled,
        tool_prompt_doc,
    )

    enabled = _enabled_tools_list(enabled_tools)
    if include_second_opinion:
        enabled = enabled + [SECOND_OPINION_TOOL_ID]

    if native_tool_prompt:
        native_ids = native_tool_ids_for_enabled(
            frozenset(enabled), include_second_opinion=include_second_opinion
        )
        text_only = [tid for tid in enabled if tid not in native_ids]
        if not text_only:
            return ""
        # Rare: an enabled tool without a schema cannot be sent natively.
        lines = "".join(f"- {tool_prompt_doc(tid)}\n" for tid in text_only)
        return (
            "These tools cannot be called directly. To use one, reply with only a JSON object "
            'like {"action":"tool_call","tool":"TOOL_NAME","parameters":{...}}:\n' + lines
        ).rstrip()

    if not enabled:
        return "Tools: none are enabled. Answer directly."
    return ("Tools:\n" + "".join(f"- {tool_prompt_doc(tid)}\n" for tid in enabled)).rstrip()


def effective_system_instruction_text_for_tools(
    override: Optional[str],
    enabled_tools: Optional[AbstractSet[str]],
    *,
    native_tool_prompt: bool = False,
    tool_call_mode: Optional[str] = None,
    primary_profile=None,
    include_second_opinion: bool = False,
) -> str:
    """Base prompt + tool list (+ template overlay) for the active tool-call mode.

    * no override: the built-in prompt.
    * override containing ``{{default_prompt}}`` (every ``overlay`` template): the built-in
      prompt is substituted there.
    * any other override: used as written, with the tool list appended when the mode needs one.
    """
    if tool_call_mode is not None:
        native_tool_prompt = use_native_tool_prompt(
            tool_call_mode=tool_call_mode, primary_profile=primary_profile
        )
    tool_block = _tool_docs_block(
        enabled_tools,
        native_tool_prompt=native_tool_prompt,
        include_second_opinion=include_second_opinion,
    )
    default = default_system_instruction_text(native_tool_prompt=native_tool_prompt)
    if tool_block:
        default = default + "\n\n" + tool_block

    s = str(override).strip() if override is not None else ""
    if not s:
        return default
    if DEFAULT_PROMPT_PLACEHOLDER in s:
        return s.replace(DEFAULT_PROMPT_PLACEHOLDER, default)
    legacy_overlay = _legacy_builtin_overlay(s)
    if legacy_overlay is not None:
        return default + ("\n\n" + legacy_overlay if legacy_overlay else "")
    return s + ("\n\n" + tool_block if tool_block else "")


def resolve_prompt_template_text(name: str, templates: dict) -> Optional[str]:
    """Resolve a template name to a session system prompt string.

    ``kind: "full"`` templates replace the built-in prompt. ``overlay`` templates (the default)
    add to it: the result starts with :data:`DEFAULT_PROMPT_PLACEHOLDER`, which is expanded
    per request so the overlay works in both native and JSON tool-call modes.
    """
    key = (name or "").strip()
    if not key:
        return None
    t = templates.get(key)
    if not isinstance(t, dict):
        return None
    kind = str(t.get("kind") or "overlay").strip().lower()
    text = t.get("text")
    path = t.get("path")
    if text is None and isinstance(path, str) and path.strip():
        p = os.path.abspath(os.path.expanduser(path.strip()))
        try:
            with open(p, "r", encoding="utf-8") as f:
                text = f.read()
        except OSError:
            text = None
    if not isinstance(text, str) or not text.strip():
        return None
    body = text.strip()
    if kind == "full":
        return body
    return DEFAULT_PROMPT_PLACEHOLDER + "\n\n" + body


def effective_system_instruction_text(
    override: Optional[str], *, native_tool_prompt: bool = False
) -> str:
    """Session override replaces the built-in system prompt when non-empty (no tool list)."""
    s = str(override).strip() if override is not None else ""
    return s or default_system_instruction_text(native_tool_prompt=native_tool_prompt)


def environment_block(
    *,
    today_str: str,
    cwd: Optional[str],
    primary_profile,
    ollama_model: str,
) -> str:
    """Facts about where the agent is running (end of the system message)."""
    lines = [
        "Environment:",
        # Models assume it is still the year their training data ends and then report recent
        # events as "not happened yet", so the date line says outright that it is not.
        f"- Today's date: {today_str}. This is from the system clock and is correct. It is later "
        "than your training data, so events have happened that you do not know about.",
        f"- Operating system: {platform.platform()}",
    ]
    if (cwd or "").strip():
        lines.append(
            f"- Working directory: {cwd.strip()}\n"
            "  Files and commands are relative to it: write short paths like notes.txt or src/main.py."
        )
    pp = primary_profile
    if pp is not None and getattr(pp, "backend", "") == "hosted":
        lines.append(f"- You are the model {getattr(pp, 'model', '')!r} (hosted API).")
    elif (ollama_model or "").strip():
        lines.append(f"- You are the model {ollama_model!r}, running locally with Ollama.")
    return "\n".join(lines)


def build_agent_system_message(
    *,
    today_str: str,
    second_opinion: bool,
    cloud: bool,
    primary_profile,
    reviewer_ollama_model: Optional[str],
    reviewer_hosted_profile,
    enabled_tools: Optional[AbstractSet[str]],
    system_instruction_override: Optional[str],
    skill_suffix: Optional[str],
    ollama_model: str,
    hosted_review_ready: Callable[[bool, object], bool],
    tool_call_mode: str = DEFAULT_TOOL_CALL_MODE,
    cwd: Optional[str] = None,
) -> str:
    """System message for one LLM call (rebuilt per call; not stored in the transcript)."""
    _ = reviewer_ollama_model
    native_prompt = use_native_tool_prompt(
        tool_call_mode=tool_call_mode, primary_profile=primary_profile
    )
    include_second_opinion = bool(
        second_opinion or hosted_review_ready(cloud, reviewer_hosted_profile)
    )
    parts = [
        effective_system_instruction_text_for_tools(
            system_instruction_override,
            enabled_tools,
            native_tool_prompt=native_prompt,
            include_second_opinion=include_second_opinion,
        )
    ]
    suff = (skill_suffix or "").strip()
    if suff:
        parts.append("--- Active skill ---\n" + suff)
    parts.append(
        environment_block(
            today_str=today_str,
            cwd=cwd,
            primary_profile=primary_profile,
            ollama_model=ollama_model,
        )
    )
    if not native_prompt:
        # Small models follow the most recent instruction best; repeat the output rule last.
        parts.append(_JSON_ONLY_TAIL)
    return "\n\n".join(parts)


def interactive_turn_user_content(user_query: str, *, continuation: bool = False) -> str:
    """User turn text stored in the transcript: exactly what the user typed."""
    _ = continuation
    return (user_query or "").strip()


_LEGACY_USER_PREFIXES = ("New user request:\n", "User request:\n")


def strip_legacy_agent_turn_user_content(content: str) -> str:
    """
    Recover the user's own text from transcripts saved by older versions, which wrapped it
    as ``User request:\n…`` or embedded the whole system prompt in the user message.
    """
    text = (content or "").strip()
    if not text:
        return text
    if not text.startswith("You are a universal agent"):
        # Before this version, user turns were stored as "User request:\n<text>".
        for prefix in _LEGACY_USER_PREFIXES:
            if text.startswith(prefix):
                return text[len(prefix) :].strip()
        return content
    for marker in ("New user request:\n", "User request:\n", "User request: "):
        idx = text.rfind(marker)
        if idx < 0:
            continue
        tail = text[idx + len(marker) :].strip()
        for suffix in (
            f"\n\n{_JSON_ONLY_TAIL}",
            f"\n{_JSON_ONLY_TAIL}",
            _JSON_ONLY_TAIL,
            "\n\nContinue the conversation. Respond with JSON only. No other text.",
        ):
            if tail.endswith(suffix):
                tail = tail[: -len(suffix)].strip()
        if tail:
            return tail
    return content


def normalize_transcript_messages(messages: list) -> list:
    """Normalize loaded/saved transcripts to slim user lines (no embedded system prompt)."""
    out: list = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = (m.get("role") or "").strip().lower()
        content = m.get("content")
        if content is None:
            content = ""
        elif not isinstance(content, str):
            content = str(content)
        if role == "user":
            content = strip_legacy_agent_turn_user_content(content)
        row: dict = {"role": role, "content": content}
        if role == "assistant" and m.get("tool_calls"):
            row["tool_calls"] = m["tool_calls"]
        if role == "tool":
            if m.get("tool_name"):
                row["tool_name"] = m["tool_name"]
            if m.get("tool_call_id"):
                row["tool_call_id"] = m["tool_call_id"]
        out.append(row)
    return out


def messages_for_agent_api_call(transcript: list, system_content: str) -> list:
    """Prepend one system message; normalize legacy user lines for API payload."""
    conv = normalize_transcript_messages(transcript)
    system = (system_content or "").strip()
    if not system:
        return conv
    return [{"role": "system", "content": system}] + conv
