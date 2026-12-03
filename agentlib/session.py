from __future__ import annotations

import copy
import datetime
import hashlib
import importlib.util
import json
import os
import shlex
import sys
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import AbstractSet, Callable, Iterable, Optional


from agentlib.clipboard_io import ClipboardError, clipboard_read_text, clipboard_write_text
from agentlib.sink import emit_sink_scope, sink_emit, sink_print_compat
from agentlib.tools.registry import ToolRegistry
from agentlib.tools.routing import preferred_web_search_tool
from agentlib.tools.turn_support import resolve_path_under_session
from agentlib.tui_parse import parse_send_command, parse_turn_command
from agentlib.tools import builtins as tool_builtins
from agentlib.context.compaction import (
    approx_message_tokens,
    format_messages_for_summary,
    llm_compress_transcript_for_repl,
)
from agentlib.llm.calls import DEFAULT_TOOL_CALL_MODE
from agentlib.llm.profile import effective_ollama_model_from_profile

from .repl_extensions import MAX_REPL_POST_LOAD_DEPTH, ReplExtensionRegistry
from .runtime import ConversationTurnDeps, run_agent_conversation_turn
from .settings import AgentSettings


# Normalized names after ``--foo-bar`` → ``foo_bar`` (see :func:`_normalize_repl_load_flags`).
_REPL_LOAD_KNOWN_FLAGS = frozenset({"single_lane"})


def _split_repl_load_path_and_flags(parts: list[str]) -> tuple[Optional[str], list[str], list[str]]:
    """Split shlex parts (``['/load', …]``) into path tokens and raw ``--`` option tokens."""
    if len(parts) < 2:
        return ("no file path", [], [])
    rest = parts[1:]
    split_at = len(rest)
    for i, t in enumerate(rest):
        if t.startswith("--"):
            split_at = i
            break
    path_tokens = rest[:split_at]
    raw_flags = rest[split_at:]
    while raw_flags and raw_flags[0] == "--":
        raw_flags = raw_flags[1:]
    if not path_tokens:
        return (
            "no file path before options (put the ``.py`` path before any ``--`` flags, e.g. "
            "``/load ./my_ext.py --some_option``)",
            [],
            raw_flags,
        )
    return (None, path_tokens, raw_flags)


def _normalize_repl_load_flags(raw_flags: list[str]) -> tuple[frozenset, list[str]]:
    """Return ``(known_flags, warning_messages)`` for ``/load`` tail options."""
    normalized: set[str] = set()
    warnings: list[str] = []
    for t in raw_flags:
        if not t.startswith("--"):
            warnings.append(f"expected option starting with '--', ignoring {t!r}")
            continue
        name = t[2:].strip().lower().replace("-", "_")
        if not name:
            warnings.append("empty '--' option ignored")
            continue
        if name not in _REPL_LOAD_KNOWN_FLAGS:
            warnings.append(f"unknown /load option {t!r} (ignored)")
            continue
        normalized.add(name)
    return (frozenset(normalized), warnings)


@dataclass(frozen=True)
class _LoadedReplExtension:
    module_name: str
    path: str
    command_keys: tuple[str, ...]
    help_chunks: tuple[str, ...] = ()
    load_flags: frozenset = field(default_factory=frozenset)

# Sentinel: `_instruction_for_import` failed (usage printed); caller returns an empty command result.
_IMPORT_INSTRUCTION_ERROR = object()


@dataclass
class SessionLineResult:
    output: str = ""
    quit: bool = False
    # When set, hosts (e.g. agent_tui) place this text into the user's input field instead of
    # interpreting it as a new REPL line. Ignored unless the runner supports prefilling prompts.
    prefill_prompt: Optional[str] = None


class AgentSession:
    """Owns interactive session state; parses and executes REPL lines."""

    def __init__(
        self,
        *,
        settings: AgentSettings,
        verbose: int,
        second_opinion_enabled: bool,
        cloud_ai_enabled: bool,
        save_context_path: Optional[str],
        enabled_tools: AbstractSet[str],
        enabled_toolsets: AbstractSet[str],
        primary_profile,
        reviewer_hosted_profile,
        reviewer_ollama_model: Optional[str],
        skills_map: dict,
        prompt_templates: dict,
        prompt_template_default: str,
        prompt_templates_dir: str,
        skills_dir: str,
        tools_dir: str,
        system_prompt_override: Optional[str],
        system_prompt_path: Optional[str],
        session_prompt_template: Optional[str],
        # injected helpers / callbacks (wired by AgentApp.build_session)
        agent_progress: Callable[[str], None],
        fetch_ollama_local_model_names: Callable[[], list[str]],
        format_last_ollama_usage_for_repl: Callable[[], str],
        format_session_primary_llm_line: Callable[[object], str],
        format_session_reviewer_line: Callable[[object, Optional[str]], str],
        print_skill_usage_verbose: Callable[..., None],
        match_skill_detail: Callable[[str, dict], tuple[Optional[str], Optional[str]]],
        ml_select_skill_id: Callable[..., tuple[Optional[str], str]],
        skill_plan_steps: Callable[..., tuple[Optional[list], str]],
        effective_enabled_tools_for_skill: Callable[[AbstractSet[str], dict, Optional[str]], AbstractSet[str]],
        effective_enabled_tools_for_turn: Callable[..., AbstractSet[str]],
        route_requires_websearch: Callable[..., Optional[str]],
        deliverable_skip_mandatory_web: Callable[[str], bool],
        user_wants_written_deliverable: Callable[[str], bool],
        prepare_agent_turn_messages: Callable[..., tuple],
        conversation_turn_deps: ConversationTurnDeps,
        save_context_bundle: Callable[..., None],
        load_context_messages: Callable[[str], list],
        registry: ToolRegistry,
        # prefs / persistence
        build_agent_prefs_payload: Callable[..., dict],
        write_agent_prefs_file: Callable[[dict], None],
        agent_prefs_path: Callable[[], str],
        settings_get: Callable[[tuple, object], object],
        settings_set: Callable[[tuple, object], None],
        # llm profile helpers for /set model and /set reviewer
        LlmProfile_cls,
        default_primary_llm_profile: Callable[[], object],
        describe_llm_profile_short: Callable[[object], str],
        ollama_second_opinion_model: Callable[[], str],
        # thinking helpers
        ollama_request_think_value: Callable[[], object],
        show_thinking_enabled: Callable[[], bool],
        verbose_ack_message: Callable[[int], str],
        parse_while_repl_tokens: Callable[[list[str]], tuple[int, str, list[str]]],
        call_while_condition_judge: Callable[..., int],
        python_fork_agent: Optional[Callable[..., dict]] = None,
        python_fork_background_agent: Optional[Callable[..., dict]] = None,
        python_delegate_line: Optional[Callable[..., dict]] = None,
        python_host_command: Optional[Callable[[dict], dict]] = None,
        python_enqueue_line: Optional[Callable[[str, str], dict]] = None,
        host_app: Optional[object] = None,
        repl_completion_ollama_models: tuple[str, ...] = (),
    ):
        self.settings = settings
        self.verbose = int(verbose)
        self.second_opinion_on = bool(second_opinion_enabled)
        self.cloud_ai_enabled = bool(cloud_ai_enabled)
        self.session_save_path = save_context_path
        self.enabled_tools = set(enabled_tools)
        self.enabled_toolsets = set(enabled_toolsets)
        # When False and agent.mcp_enabled, discovered mcp_* tools are merged into enabled_tools automatically.
        self.mcp_tools_opt_out = False
        # When True, /set, /tools, /prompt, /template and /mcp cannot change prefs, session tool allowlists, or MCP wiring for this session.
        self.settings_locked = False
        self.primary_profile = primary_profile
        self.reviewer_hosted_profile = reviewer_hosted_profile
        self.reviewer_ollama_model = reviewer_ollama_model
        self.skills_map = skills_map if isinstance(skills_map, dict) else {}
        self.prompt_templates = prompt_templates if isinstance(prompt_templates, dict) else {}
        self.template_default = (prompt_template_default or "").strip() or "coding"
        self.prompt_templates_dir = prompt_templates_dir
        self.skills_dir = skills_dir
        self.tools_dir = tools_dir
        self.session_system_prompt = system_prompt_override
        self.session_system_prompt_path = system_prompt_path
        self.session_prompt_template = session_prompt_template
        # Persist system_prompt only when the user explicitly overrides/pins/loads it.
        self._system_prompt_explicit = bool(
            (isinstance(self.session_system_prompt_path, str) and self.session_system_prompt_path.strip())
            or (self.session_system_prompt is not None and str(self.session_system_prompt).strip())
        )
        # If the prompt is coming from a selected/default prompt template, treat it as non-explicit.
        if self.session_prompt_template and not (self.session_system_prompt_path or "").strip():
            self._system_prompt_explicit = False

        # Persist prompt templates/default only when explicitly changed in-session.
        self._prompt_templates_explicit = False
        self._prompt_template_default_explicit = False

        self.messages: list = []
        self.last_reuse_skill_id: Optional[str] = None
        # Last normal (non-slash) user line and last structured model answer for /last_* .
        self.repl_last_user_query: Optional[str] = None
        self.repl_last_assistant_answer: Optional[str] = None
        # Nested agent turns: /send queues until depth returns to 0; /turn runs synchronously.
        self._agent_turn_depth: int = 0
        self._after_turn_send_queue: list[dict] = []

        # injected helpers / callbacks
        self._agent_progress = agent_progress
        self._fetch_ollama_local_model_names = fetch_ollama_local_model_names
        self._format_last_ollama_usage_for_repl = format_last_ollama_usage_for_repl
        self._format_session_primary_llm_line = format_session_primary_llm_line
        self._format_session_reviewer_line = format_session_reviewer_line
        self._print_skill_usage_verbose = print_skill_usage_verbose
        self._match_skill_detail = match_skill_detail
        self._ml_select_skill_id = ml_select_skill_id
        self._skill_plan_steps = skill_plan_steps
        self._effective_enabled_tools_for_skill = effective_enabled_tools_for_skill
        self._effective_enabled_tools_for_turn = effective_enabled_tools_for_turn
        self._route_requires_websearch = route_requires_websearch
        self._deliverable_skip_mandatory_web = deliverable_skip_mandatory_web
        self._user_wants_written_deliverable = user_wants_written_deliverable
        self._prepare_agent_turn_messages = prepare_agent_turn_messages
        # Shallow copy only: ``call_mcp_tool`` (and other callables) close over ``AgentApp``; after MCP sync the
        # app may hold live ``StdioMcpSession`` objects with ``threading.Lock``, which ``deepcopy`` cannot handle.
        # Per-session isolation is handled via ``replace(session_cwd=…)`` and ``_rebind_session_fs_tools``.
        self._conversation_turn_deps = copy.copy(conversation_turn_deps)
        self.session_cwd = os.path.abspath(os.getcwd())
        self._conversation_turn_deps = replace(
            self._conversation_turn_deps,
            session_cwd=self.session_cwd,
            execute_session_command=self._execute_session_command_for_tool,
        )
        self._rebind_session_fs_tools()
        self._save_context_bundle = save_context_bundle
        self._load_context_messages = load_context_messages
        self._registry = registry

        self._build_agent_prefs_payload = build_agent_prefs_payload
        self._write_agent_prefs_file = write_agent_prefs_file
        self._agent_prefs_path = agent_prefs_path
        self._settings_get = settings_get
        self._settings_set = settings_set

        self._LlmProfile = LlmProfile_cls
        self._default_primary_llm_profile = default_primary_llm_profile
        self._describe_llm_profile_short = describe_llm_profile_short
        self._ollama_second_opinion_model = ollama_second_opinion_model

        self._ollama_request_think_value = ollama_request_think_value
        self._show_thinking_enabled = show_thinking_enabled
        self._verbose_ack_message = verbose_ack_message
        self._parse_while_repl_tokens = parse_while_repl_tokens
        self._call_while_condition_judge = call_while_condition_judge
        # Multi-line /call_python support (buffer until closing quote).
        self._call_python_pending: Optional[str] = None
        # REPL extensions from ``/load`` (see ``agentlib.repl_extensions``).
        self._repl_extension_commands: dict[str, Callable[..., SessionLineResult]] = {}
        self._repl_extension_completers: dict[str, Callable[..., list[str]]] = {}
        self._repl_extensions_loaded: list[_LoadedReplExtension] = []
        self._repl_post_load_depth = 0

        self.python_fork_agent = python_fork_agent
        self.python_fork_background_agent = python_fork_background_agent
        self.python_delegate_line = python_delegate_line
        self.python_host_command = python_host_command
        self.python_enqueue_line = python_enqueue_line
        self._host_app = host_app
        self.repl_completion_ollama_models = repl_completion_ollama_models

    def _chars_per_token_estimator(self):
        app = getattr(self, "_host_app", None)
        if app is not None:
            return app._chars_per_token_estimator
        from agentlib.llm.token_estimate import get_default_chars_per_token_estimator

        return get_default_chars_per_token_estimator()

    def _resolve_session_path(self, raw: object) -> str:
        """Resolve a user/tool path against this session's cwd when relative."""
        return resolve_path_under_session(raw, self.session_cwd, self._conversation_turn_deps.scalar_to_str)

    def _session_run_command(self, cmd: object) -> str:
        """Shell runner used by REPL ``/run_command`` / ``!`` (session cwd-aware)."""
        return tool_builtins.run_command(cmd, cwd=self.session_cwd)

    def _session_write_file(self, path: object, content: object) -> str:
        return tool_builtins.write_file(self._resolve_session_path(path), content)

    def _session_read_file(self, path: object, *args, **kwargs) -> str:
        return tool_builtins.read_file(self._resolve_session_path(path), *args, **kwargs)

    def _session_edit_file(self, path: object, *args, **kwargs) -> str:
        return tool_builtins.edit_file(self._resolve_session_path(path), *args, **kwargs)

    def _session_grep(
        self,
        pattern: object,
        path: object = ".",
        glob_pattern: object = None,
        max_matches: object = 200,
        max_files: object = 8000,
        ignore_case: object = False,
    ) -> str:
        raw_path = self._conversation_turn_deps.scalar_to_str(path, ".") or "."
        resolved = self._resolve_session_path(raw_path)
        return tool_builtins.grep(
            pattern,
            resolved,
            glob_pattern,
            max_matches,
            max_files,
            ignore_case,
        )

    def _session_list_directory(self, path: object) -> str:
        return tool_builtins.list_directory(self._resolve_session_path(path))

    def _session_download_file(self, url: object, path: object) -> str:
        return tool_builtins.download_file(url, self._resolve_session_path(path))

    def _session_replace_text(self, path: object, pattern: object, replacement: object, replace_all: object = True) -> str:
        return tool_builtins.replace_text(
            self._resolve_session_path(path),
            pattern,
            replacement,
            replace_all,
        )

    def _execute_slash_command_line_for_tool(self, line: str) -> dict:
        """Run one slash command and merge sink output into ``execute_line`` result for tools."""
        from agentlib.sink import emit_sink_active, sink_capture_scope
        from agentlib.tools.session_control import merge_command_transcript_output

        with sink_capture_scope(tee=emit_sink_active()) as cap:
            res = self.execute_line(line)
        if not isinstance(res, dict):
            return {"type": "command", "output": str(res)}
        cap_text = "".join(cap).strip()
        if res.get("type") == "command":
            merged = merge_command_transcript_output(res.get("output") or "", cap_text)
            out: dict = {**res, "output": merged}
            return out
        if res.get("type") == "turn":
            ans = (res.get("answer") or "").strip()
            merged_ans = merge_command_transcript_output(ans, cap_text)
            return {**res, "answer": merged_ans or ans}
        if cap_text:
            return {"type": "command", "output": cap_text}
        return res

    def _execute_session_command_for_tool(self, line: str) -> str:
        """Native ``session_command`` tool: run REPL slash commands (blocklist + captured output)."""
        from agentlib.tools.session_control import execute_session_slash_command

        return execute_session_slash_command(
            line,
            execute_line=self._execute_slash_command_line_for_tool,
        )

    def set_ask_user(self, ask: Optional[Callable[[str], str]]) -> None:
        """Let the model ask the user a question mid-turn (the ``ask_user`` tool).

        ``ask(question)`` must show the question, block until the user replies, and return the
        reply. Interactive hosts (REPL, TUI) set it; while it is None the tool is not offered.
        """
        self._conversation_turn_deps = replace(self._conversation_turn_deps, ask_user=ask)

    def _rebind_session_fs_tools(self) -> None:
        """Rebuild ConversationTurnDeps tool bindings so filesystem tools honor session cwd."""
        self._conversation_turn_deps = replace(
            self._conversation_turn_deps,
            session_cwd=self.session_cwd,
            write_file=self._session_write_file,
            read_file=self._session_read_file,
            grep=self._session_grep,
            list_directory=self._session_list_directory,
            download_file=self._session_download_file,
            edit_file=self._session_edit_file,
            replace_text=self._session_replace_text,
        )

    def inherit_fork_state_from(self, parent: "AgentSession") -> None:
        """
        Copy the parent's transcript and session-local REPL state into this session.

        Used by :func:`agentlib.embedding.fork_embedded_session` for ``/fork`` /
        ``/fork_background`` child lanes. The child's ``session_save_path`` is cleared so
        forks do not overwrite the parent's context auto-save file (``/context start_log``).
        """
        self.messages = copy.deepcopy(parent.messages)
        self.enabled_tools = set(parent.enabled_tools)
        self.enabled_toolsets = set(parent.enabled_toolsets)
        self.mcp_tools_opt_out = bool(getattr(parent, "mcp_tools_opt_out", False))
        self.settings_locked = bool(getattr(parent, "settings_locked", False))
        self.second_opinion_on = bool(parent.second_opinion_on)
        self.cloud_ai_enabled = bool(parent.cloud_ai_enabled)
        self.session_save_path = None
        self.session_system_prompt = parent.session_system_prompt
        self.session_system_prompt_path = parent.session_system_prompt_path
        self.session_prompt_template = parent.session_prompt_template
        self._system_prompt_explicit = bool(getattr(parent, "_system_prompt_explicit", False))
        self.template_default = parent.template_default
        pt = parent.prompt_templates
        self.prompt_templates = copy.deepcopy(pt) if isinstance(pt, dict) else {}
        self._prompt_templates_explicit = bool(getattr(parent, "_prompt_templates_explicit", False))
        self._prompt_template_default_explicit = bool(
            getattr(parent, "_prompt_template_default_explicit", False)
        )
        self.reviewer_hosted_profile = parent.reviewer_hosted_profile
        self.reviewer_ollama_model = parent.reviewer_ollama_model
        sm = parent.skills_map
        self.skills_map = copy.deepcopy(sm) if isinstance(sm, dict) else sm
        self.last_reuse_skill_id = parent.last_reuse_skill_id
        self.session_cwd = parent.session_cwd
        self._rebind_session_fs_tools()
        self.repl_last_user_query = parent.repl_last_user_query
        self.repl_last_assistant_answer = parent.repl_last_assistant_answer
        self._repl_extensions_loaded = copy.deepcopy(parent._repl_extensions_loaded)
        self._repl_extension_commands = dict(parent._repl_extension_commands)
        self._repl_extension_completers = dict(parent._repl_extension_completers)
        self.python_fork_agent = getattr(parent, "python_fork_agent", None)
        self.python_fork_background_agent = getattr(parent, "python_fork_background_agent", None)
        self.python_delegate_line = getattr(parent, "python_delegate_line", None)
        self.python_enqueue_line = getattr(parent, "python_enqueue_line", None)
        self.python_host_command = getattr(parent, "python_host_command", None)

    def _cmd_cd(self, s: str) -> SessionLineResult:
        """Change this session's working directory for ``run_command`` / ``!`` / tool runs."""
        try:
            toks = shlex.split(s)
        except ValueError as e:
            sink_print_compat(f"/cd: {e}")
            return SessionLineResult()
        if len(toks) < 2:
            sink_print_compat("Usage: /cd <dir>")
            return SessionLineResult()
        raw = shlex.join(toks[1:]).strip()
        if not raw:
            sink_print_compat("Usage: /cd <dir>")
            return SessionLineResult()
        # Relative segments are resolved against this session's cwd, not the process cwd.
        base = (self.session_cwd or os.path.abspath(os.getcwd())).strip()
        target = resolve_path_under_session(raw, base, self._conversation_turn_deps.scalar_to_str)
        if not os.path.isdir(target):
            sink_print_compat(f"/cd: not a directory: {target!r}")
            return SessionLineResult()
        self.session_cwd = target
        self._rebind_session_fs_tools()
        sink_print_compat(f"Working directory: {self.session_cwd}")
        return SessionLineResult()

    def _mcp_servers_normalized(self) -> list:
        raw = self._settings_get(("agent", "mcp_servers"))
        return raw if isinstance(raw, list) else []

    @staticmethod
    def _mcp_entry_name_key(rec: object) -> str:
        if not isinstance(rec, dict):
            return ""
        return str(rec.get("name") or "").strip().lower().replace("-", "_")

    def _mcp_session_enabled_tool_ids(self) -> set[str]:
        from agentlib.tools import mcp_registry

        return {t for t in self.enabled_tools if mcp_registry.is_mcp_tool(t)}

    def _match_skill_for_turn(self, user_query: str) -> tuple[Optional[str], Optional[str]]:
        """Trigger-based skill match for normal turns; off unless ``agent.skill_auto_match_triggers``."""
        if not self.settings.get_bool(("agent", "skill_auto_match_triggers"), False):
            return None, None
        return self._match_skill_detail(user_query, self.skills_map)

    _SETTINGS_LOCK_MSG = (
        "Settings and MCP configuration are locked for this session "
        "(lock is permanent; start a new session to change prefs)."
    )

    def _reject_if_settings_locked(self) -> Optional[SessionLineResult]:
        if self.settings_locked:
            sink_print_compat(self._SETTINGS_LOCK_MSG)
            return SessionLineResult()
        return None

    @staticmethod
    def _mcp_subcommand_read_only(sub: str) -> bool:
        return sub in ("help", "-h", "--help", "list", "status")

    def seed_mcp_tools_if_connected(self) -> int:
        """Merge discovered MCP tool ids into ``enabled_tools`` when global MCP is on and session not opted out."""
        from agentlib.tools import mcp_registry

        if self.settings_locked:
            return 0
        if self.mcp_tools_opt_out:
            return 0
        if not self.settings.get_bool(("agent", "mcp_enabled"), False):
            return 0
        ids = mcp_registry.all_ids()
        if not ids:
            return 0
        before = len(self._mcp_session_enabled_tool_ids())
        self.enabled_tools.update(ids)
        return len(self._mcp_session_enabled_tool_ids()) - before

    def mcp_reconcile_tools(self, *, removed: AbstractSet[str], added: AbstractSet[str]) -> None:
        """Called by ``AgentApp`` after an MCP (re)connect changed the discovered tool ids.

        Ids that no longer exist are dropped. Newly discovered ids are enabled unless this
        session opted out or is settings-locked; ids the user disabled individually stay off.
        May run on the MCP resync thread, so ``enabled_tools`` is replaced, never mutated in place.
        """
        cur = set(self.enabled_tools) - set(removed)
        if (
            added
            and not self.settings_locked
            and not self.mcp_tools_opt_out
            and self.settings.get_bool(("agent", "mcp_enabled"), False)
        ):
            cur |= set(added)
        self.enabled_tools = cur

    def mcp_session_enable_tools(self) -> int:
        """Re-enable MCP tools for this session (all currently discovered ids)."""
        self.mcp_tools_opt_out = False
        return self.seed_mcp_tools_if_connected()

    def mcp_session_disable_tools(self) -> int:
        """Opt out of MCP tools for this session and remove mcp_* from ``enabled_tools``."""
        from agentlib.tools import mcp_registry

        self.mcp_tools_opt_out = True
        removed = {t for t in self.enabled_tools if mcp_registry.is_mcp_tool(t)}
        self.enabled_tools -= removed
        return len(removed)

    def _mcp_refresh_connections(self, *, announce: bool = True) -> None:
        """Apply the current MCP prefs: background reconnect when enabled, immediate teardown when disabled."""
        host = getattr(self, "_host_app", None)
        if host is None:
            sink_print_compat("[mcp] Host app not linked — restart the REPL to reconnect MCP.")
            return
        try:
            if self.settings.get_bool(("agent", "mcp_enabled"), False):
                self.seed_mcp_tools_if_connected()
                host.schedule_mcp_resync()
                if announce:
                    sink_print_compat(
                        "[mcp] Reconnect scheduled in the background (per-server handshake can take a few seconds). "
                        "Run `/mcp status` when you want to see tools and errors."
                    )
                return
            host.sync_mcp()
            sink_print_compat(
                "[mcp] MCP is disabled (agent.mcp_enabled=false); servers were not started. "
                "Run /mcp enable to connect and discover tools."
            )
        except Exception as e:
            sink_print_compat(f"[mcp] refresh failed: {type(e).__name__}: {e}")

    def _cmd_mcp(self, s: str) -> SessionLineResult:
        """`/mcp` — configure Model Context Protocol servers (prefs-backed)."""
        from agentlib.mcp.repl_cmd import MCP_REPL_HELP, parse_mcp_add_http_tokens, parse_mcp_add_stdio_tokens
        from agentlib.tools import mcp_registry

        try:
            toks = shlex.split((s or "").strip())
        except ValueError as e:
            sink_print_compat(f"/mcp: {e}")
            return SessionLineResult()
        if len(toks) < 2:
            sink_print_compat(MCP_REPL_HELP)
            return SessionLineResult()
        sub = toks[1].lower()
        if sub in ("help", "-h", "--help"):
            sink_print_compat(MCP_REPL_HELP)
            return SessionLineResult()

        if not self._mcp_subcommand_read_only(sub):
            blocked = self._reject_if_settings_locked()
            if blocked is not None:
                return blocked

        if sub == "list":
            enabled = self.settings.get_bool(("agent", "mcp_enabled"), False)
            servers = self._mcp_servers_normalized()
            sink_print_compat(
                f"agent.mcp_enabled = {enabled}\nagent.mcp_servers =\n"
                + json.dumps(servers, indent=2, ensure_ascii=False)
            )
            return SessionLineResult()

        if sub == "status":
            enabled = self.settings.get_bool(("agent", "mcp_enabled"), False)
            servers = self._mcp_servers_normalized()
            sink_print_compat(
                f"agent.mcp_enabled = {enabled}\nagent.mcp_servers =\n"
                + json.dumps(servers, indent=2, ensure_ascii=False)
            )
            errs = mcp_registry.last_connect_errors()
            if errs:
                sink_print_compat("Last sync errors:\n" + "\n".join(f"  - {x}" for x in errs))
            else:
                sink_print_compat("Last sync errors: (none recorded)")
            n_tools = len(mcp_registry.all_ids())
            sess_on = len(self._mcp_session_enabled_tool_ids())
            sink_print_compat(f"Discovered MCP tools (this process): {n_tools}")
            sink_print_compat(
                f"MCP tools enabled in this session: {sess_on}"
                + (f" of {n_tools}" if n_tools else " (none discovered yet)")
            )
            if not enabled and servers:
                sink_print_compat(
                    "(With MCP disabled, tool discovery is skipped — run /mcp enable, then /mcp status again.)"
                )
            elif enabled and n_tools and not self.mcp_tools_opt_out and not self.settings_locked:
                added = self.seed_mcp_tools_if_connected()
                if added:
                    sess_on = len(self._mcp_session_enabled_tool_ids())
                    sink_print_compat(
                        f"(Merged {added} newly discovered MCP tool(s) into this session; "
                        f"now {sess_on} of {n_tools} enabled.)"
                    )
            elif enabled and n_tools and self.mcp_tools_opt_out and sess_on == 0:
                sink_print_compat("(This session opted out of MCP tools — use /mcp session on to re-enable.)")
            return SessionLineResult()

        if sub in ("session", "tools"):
            if len(toks) < 3:
                sink_print_compat("Usage: /mcp session on | off")
                return SessionLineResult()
            act = toks[2].lower()
            if act in ("on", "enable", "true", "yes"):
                added = self.mcp_session_enable_tools()
                n = len(mcp_registry.all_ids())
                sink_print_compat(
                    f"MCP tools enabled for this session (+{added} id(s); {len(self._mcp_session_enabled_tool_ids())} of {n} discovered)."
                )
                return SessionLineResult()
            if act in ("off", "disable", "false", "no"):
                removed = self.mcp_session_disable_tools()
                sink_print_compat(f"MCP tools disabled for this session (removed {removed} id(s) from enabled_tools).")
                return SessionLineResult()
            sink_print_compat("Usage: /mcp session on | off")
            return SessionLineResult()

        if sub == "reload":
            self._mcp_refresh_connections()
            return SessionLineResult()

        if sub == "enable":
            self._settings_set(("agent", "mcp_enabled"), True)
            sink_print_compat(
                "MCP enabled  (/save to keep it). "
                "Shared MCP servers will connect; this session enables discovered MCP tools by default "
                "(use /mcp session off to opt out)."
            )
            added = self.seed_mcp_tools_if_connected()
            if added:
                sink_print_compat(f"Enabled {added} MCP tool(s) in this session (already discovered).")
            self._mcp_refresh_connections()
            return SessionLineResult()

        if sub == "disable":
            self._settings_set(("agent", "mcp_enabled"), False)
            sink_print_compat(
                "MCP disabled  (/save to keep it). "
                "Shared MCP connections cleared; per-session enabled_tools entries for mcp_* are unchanged."
            )
            self._mcp_refresh_connections()
            return SessionLineResult()

        if sub == "remove":
            if len(toks) < 3:
                sink_print_compat("Usage: /mcp remove NAME")
                return SessionLineResult()
            target = self._mcp_entry_name_key({"name": toks[2]})
            if not target:
                sink_print_compat("/mcp remove: invalid NAME")
                return SessionLineResult()
            servers = self._mcp_servers_normalized()
            new = [x for x in servers if self._mcp_entry_name_key(x) != target]
            if len(new) == len(servers):
                sink_print_compat(f"/mcp remove: no server named {toks[2]!r}")
                return SessionLineResult()
            self._settings_set(("agent", "mcp_servers"), new)
            sink_print_compat(f"Removed MCP server {toks[2]!r}. (/save to keep it)")
            self._mcp_refresh_connections()
            return SessionLineResult()

        if sub == "add":
            if len(toks) < 4:
                sink_print_compat("Usage: /mcp add stdio … | /mcp add http …\nTry /mcp help")
                return SessionLineResult()
            kind = toks[2].lower()
            if kind == "stdio":
                spec, err = parse_mcp_add_stdio_tokens(toks)
            elif kind == "http":
                spec, err = parse_mcp_add_http_tokens(toks)
            else:
                sink_print_compat("/mcp add: transport must be stdio or http (see /mcp help)")
                return SessionLineResult()
            if spec is None:
                sink_print_compat(err)
                return SessionLineResult()
            name_key = spec["name"]
            servers = self._mcp_servers_normalized()
            new = [x for x in servers if self._mcp_entry_name_key(x) != name_key]
            new.append(spec)
            self._settings_set(("agent", "mcp_servers"), new)
            sink_print_compat(
                f"MCP server {spec['name']!r} configured ({spec.get('transport')} upsert). "
                "(/save to keep it)"
            )
            self._mcp_refresh_connections()
            return SessionLineResult()

        sink_print_compat(f"/mcp: unknown subcommand {toks[1]!r}. Try /mcp help")
        return SessionLineResult()

    def _cmd_compact(self, s: str) -> SessionLineResult:
        """``/compact`` — LLM-compress transcript, then replace ``messages`` (same scratch reset as ``/clear``)."""
        try:
            parts = shlex.split(s.strip())
        except ValueError as e:
            sink_print_compat(f"/compact: {e}")
            return SessionLineResult()
        if len(parts) > 2:
            sink_print_compat("Usage: /compact [N% | WORDS]   (default: 10% of current size; try /compact help)")
            return SessionLineResult()
        arg = parts[1] if len(parts) > 1 else ""
        if arg.lower() in ("help", "-h", "--help"):
            sink_print_compat(
                "/compact — ask the primary LLM to compress chat history, then replace messages "
                "(same reset as /clear for skill reuse and /last snapshots).\n"
                "  /compact        target ~10% of current estimated token size\n"
                "  /compact 25%    target ~25% of current estimated token size\n"
                "  /compact 400    compressed summary at most 400 words\n"
            )
            return SessionLineResult()

        text = format_messages_for_summary(self.messages)
        if not text.strip():
            sink_print_compat("/compact: nothing to compress (no user/assistant text in history).")
            return SessionLineResult()

        est = self._chars_per_token_estimator()
        approx0 = approx_message_tokens(self.messages, estimator=est)
        if approx0 < 1:
            approx0 = 1

        kind: str
        val: int
        if not arg:
            target_toks = max(1, min(approx0, int(approx0 * 0.10)))
            kind, val = "approx_tokens", target_toks
        elif arg.endswith("%"):
            try:
                pct = float(arg[:-1].strip())
            except ValueError:
                sink_print_compat("/compact: invalid percent; use e.g. 25%")
                return SessionLineResult()
            if not (0.0 < pct <= 100.0):
                sink_print_compat("/compact: percent must be greater than 0 and at most 100.")
                return SessionLineResult()
            target_toks = max(1, min(approx0, int(approx0 * pct / 100.0)))
            kind, val = "approx_tokens", target_toks
        elif arg.isdigit():
            w = int(arg, 10)
            if w < 1:
                sink_print_compat("/compact: word count must be at least 1.")
                return SessionLineResult()
            kind, val = "max_words", w
        else:
            sink_print_compat("Usage: /compact [N% | WORDS]   (try /compact help)")
            return SessionLineResult()

        default_om = self.settings.get_str(("ollama", "model"), "qwen3.6:latest")
        om = effective_ollama_model_from_profile(self.primary_profile, default_om)

        self._agent_progress("Compressing conversation with the primary LLM…")
        try:
            compressed = llm_compress_transcript_for_repl(
                profile=self.primary_profile,
                transcript=text,
                constraint_kind=kind,
                constraint_value=val,
                call_hosted_chat_plain=self._conversation_turn_deps.call_hosted_chat_plain,
                call_ollama_plaintext=self._conversation_turn_deps.call_ollama_plaintext,
                ollama_model=om,
                chars_per_token_estimator=est,
            )
        except Exception as e:
            sink_print_compat(f"/compact failed: {type(e).__name__}: {e}")
            return SessionLineResult()

        if not (compressed or "").strip():
            sink_print_compat("/compact: model returned empty text; history unchanged.")
            return SessionLineResult()

        self.messages.clear()
        self.last_reuse_skill_id = None
        self.repl_last_user_query = None
        self.repl_last_assistant_answer = None

        body = (
            "The following is a compressed transcript of the prior session "
            "(produced by /compact). Continue from this context.\n\n"
            f"{compressed.strip()}"
        )
        self.messages.append({"role": "system", "content": body})

        approx1 = approx_message_tokens(self.messages, estimator=est)
        if kind == "max_words":
            detail = f"max {val} words"
        else:
            detail = f"~{val} target tokens"
        sink_print_compat(
            f"/compact: replaced history (~{approx0} → ~{approx1} est. tokens; {detail})."
        )
        return SessionLineResult()

    def _resolve_call_python_argv_paths(self, argv: list[str]) -> list[str]:
        """Resolve relative paths after ``-f`` / ``--file`` / ``<`` against ``session_cwd``."""
        base = (self.session_cwd or "").strip()
        if not base:
            return argv
        root = os.path.abspath(os.path.expanduser(base))

        def fix(raw: str) -> str:
            if not isinstance(raw, str) or not raw.strip():
                return raw
            exp = os.path.expanduser(raw.strip())
            if os.path.isabs(exp):
                return os.path.normpath(exp)
            return os.path.normpath(os.path.join(root, exp))

        out = list(argv)
        i = 1
        while i < len(out):
            if i + 1 < len(out) and out[i] in ("-f", "--file"):
                out[i + 1] = fix(out[i + 1])
                i += 2
                continue
            if out[i] == "<" and i + 1 < len(out):
                out[i + 1] = fix(out[i + 1])
                i += 2
                continue
            i += 1
        return out

    def _agent_loop_budget(self) -> tuple[int, int, int, int]:
        s = self.settings
        return (
            max(1, s.get_int(("agent", "max_agent_steps"), 30)),
            max(1, s.get_int(("agent", "max_agent_steps_web"), 15)),
            max(1, s.get_int(("agent", "max_tool_calls_web"), 15)),
            max(1, s.get_int(("agent", "max_fetch_page_web"), 15)),
        )

    def host_ctl(self, op: str, arg: Optional[str] = None) -> dict:
        """
        Multi-agent host RPC (optional). Used by ``/list``, ``/switch``, ``/last answer|question``,
        legacy ``/last_*``, and ``/call_python`` helpers when a host (e.g. ``agent_tui``) wires
        ``python_host_command``.
        """
        h = self.python_host_command
        want_local_last = (
            h is None
            and op in ("last_answer", "last_question")
            and (arg is None or not str(arg).strip())
        )
        if want_local_last:
            if op == "last_answer":
                v = self.repl_last_assistant_answer
                hint = "(no last assistant answer yet)"
            else:
                v = self.repl_last_user_query
                hint = "(no last user question yet)"
            text = v.strip() if isinstance(v, str) and v.strip() else hint
            return {"ok": True, "text": text}
        if h is None:
            return {
                "ok": False,
                "error": "Multi-agent host not available (e.g. run agent_tui.py for /list and /switch).",
            }
        try:
            return h({"op": op, "arg": arg, "session": self})
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def _sink_host_ctl_result(self, r: dict) -> SessionLineResult:
        if r.get("ok"):
            return self._emit_repl_command_text(r.get("text") or "")
        return self._emit_repl_command_text(r.get("error") or "failed")

    @staticmethod
    def _is_self_agent_name(name: str) -> bool:
        return (name or "").strip().casefold() == "self"

    def _format_dispatch_result(self, agent_name: str, res: dict) -> str:
        """Human-readable summary of one ``execute_line`` result for /turn or queued /send."""
        lab = "self" if self._is_self_agent_name(agent_name) else (agent_name or "?").strip()
        if res.get("quit"):
            return f"[turn → {lab}] quit requested"
        if res.get("type") == "turn":
            ans = res.get("answer")
            if isinstance(ans, str) and ans.strip():
                return ans.strip()
            return f"[turn → {lab}] (turn finished with no answer)"
        if res.get("type") == "command":
            out = (res.get("output") or "").strip()
            return out or f"[turn → {lab}] OK"
        return f"[turn → {lab}] done"

    def _execute_line_on_self(self, line: str) -> dict:
        """Run one REPL line or user prompt on this session (may nest agent turns)."""
        s = (line or "").strip()
        if not s:
            return {"type": "noop", "quit": False}
        if s.startswith("/") or s.startswith("!"):
            return self.execute_line(s)
        from agentlib.llm import streaming as llm_streaming

        answered, final_answer = self._execute_user_request(s)
        return {
            "type": "turn",
            "quit": False,
            "answered": bool(answered),
            "answer": final_answer,
            "answer_streamed": llm_streaming.assistant_answer_was_streamed(),
        }

    def _execute_turn_for_agent(self, agent_name: str, cmd: str) -> dict:
        """Blocking dispatch to ``self`` or another agent (``python_delegate_line``)."""
        # During an in-flight turn (e.g. session_command → /turn self), run in-process on
        # this session — do not use the TUI delegate (avoids duplicate "You" lines and
        # recursive session_command → /turn self loops).
        if self._is_self_agent_name(agent_name) and self._agent_turn_depth > 0:
            return self._execute_line_on_self(cmd)
        dl = self.python_delegate_line
        if dl is not None:
            try:
                return dl(agent_name, cmd)
            except BaseException as e:
                return {
                    "type": "command",
                    "quit": False,
                    "output": f"/turn: {type(e).__name__}: {e}",
                }
        if self._is_self_agent_name(agent_name):
            return self._execute_line_on_self(cmd)
        return {
            "type": "command",
            "quit": False,
            "output": (
                f"/turn to {agent_name!r} requires a multi-agent host (e.g. agent_tui.py) "
                "with delegate hook configured."
            ),
        }

    def _run_send_async_now(self, agent_name: str, cmds: list[str]) -> str:
        """Enqueue or delegate without waiting (used when no agent turn is in progress)."""
        eq = self.python_enqueue_line
        dl = self.python_delegate_line
        if eq is None and dl is None:
            if self._is_self_agent_name(agent_name):
                import threading

                def _bg() -> None:
                    for cmd in cmds:
                        self._execute_line_on_self(cmd)

                threading.Thread(target=_bg, name="send-self", daemon=True).start()
                return f"Started on self ({len(cmds)} command(s))."
            return (
                "/send requires a multi-agent host (e.g. agent_tui.py); "
                "enqueue/delegate hook not configured."
            )
        if eq is not None:
            lines: list[str] = []
            for cmd in cmds:
                try:
                    r = eq(agent_name, cmd)
                except BaseException as e:
                    return f"/send: {type(e).__name__}: {e}"
                if isinstance(r, dict) and r.get("ok"):
                    lab = str(r.get("label") or agent_name)
                    if r.get("queued"):
                        lines.append(f"[queued → {lab}] {cmd}")
                    else:
                        lines.append(f"[started → {lab}] {cmd}")
                elif isinstance(r, dict):
                    return str(r.get("error") or "/send failed")
                else:
                    lines.append(f"[send] scheduled: {cmd}")
            return "\n".join(lines) if lines else "OK"
        lines = []
        for cmd in cmds:
            try:
                res = dl(agent_name, cmd)
            except BaseException as e:
                return f"/send: {type(e).__name__}: {e}"
            if isinstance(res, dict) and res.get("type") == "turn":
                ans = res.get("answer")
                n = len(ans) if isinstance(ans, str) else 0
                lines.append(f"[sent → {agent_name}] turn answered ({n} chars).")
            elif isinstance(res, dict) and (res.get("output") or "").strip():
                lines.append(str(res.get("output")).strip())
            else:
                lines.append(f"[sent → {agent_name}] command finished.")
        return "\n".join(lines) if lines else "OK"

    def _schedule_send(self, agent_name: str, cmds: list[str]) -> str:
        """Async send: queue during an in-flight turn, else start immediately."""
        if self._agent_turn_depth > 0:
            self._after_turn_send_queue.append(
                {"agent": agent_name.strip(), "cmds": list(cmds)}
            )
            lab = "self" if self._is_self_agent_name(agent_name) else agent_name.strip()
            return (
                f"Queued for {lab} after current turn ({len(cmds)} command(s))."
            )
        return self._run_send_async_now(agent_name, cmds)

    def _flush_after_turn_send_queue(self) -> None:
        """Run queued ``/send`` items after the outermost agent turn completes."""
        while self._after_turn_send_queue:
            item = self._after_turn_send_queue.pop(0)
            agent = str(item.get("agent") or "").strip()
            cmds = item.get("cmds") or []
            if not agent or not cmds:
                continue
            msg = self._run_send_async_now(agent, list(cmds))
            if msg.strip():
                sink_print_compat(msg.strip())

    def _cmd_turn_to_agent(self, s: str) -> SessionLineResult:
        """Blocking: run command(s) on ``self`` or another agent and return output."""
        parsed = parse_turn_command(s)
        if parsed is None:
            sink_print_compat(
                'Usage: /turn AGENT COMMAND…  or  /turn AGENT "cmd1,cmd2,…"\n'
                "  AGENT may be self (this session) or another agent label in a multi-agent host.\n"
                "  Plain text runs a full agent turn; slash lines run as REPL commands."
            )
            return SessionLineResult()
        agent_name, cmds = parsed
        chunks: list[str] = []
        for cmd in cmds:
            res = self._execute_turn_for_agent(agent_name, cmd)
            if res.get("quit"):
                chunks.append(self._format_dispatch_result(agent_name, res))
                return self._emit_repl_command_text("\n\n".join(chunks))
            chunks.append(self._format_dispatch_result(agent_name, res))
        return self._emit_repl_command_text("\n\n".join(chunks) if chunks else "OK")

    def _cmd_send_to_agent(self, s: str) -> SessionLineResult:
        """Async: queue for after the current turn, or enqueue/delegate immediately."""
        parsed = parse_send_command(s)
        if parsed is None:
            sink_print_compat(
                'Usage: /send AGENT COMMAND…  or  /send AGENT "cmd1,cmd2,…"\n'
                "  AGENT may be self. Use /turn for blocking execution with output."
            )
            return SessionLineResult()
        agent_name, cmds = parsed
        msg = self._schedule_send(agent_name, cmds)
        return self._emit_repl_command_text(msg)

    def execute_line(self, line: str, *, emit: Optional[Callable[[dict], None]] = None) -> dict:
        """
        Execute one REPL line.

        - When `emit` is provided, an emit sink is installed for this line so thinking, progress,
          tool output, and REPL command text stream incrementally via typed emit events (same schema as before).
        - Returns a structured dict for embedding callers (CLI can ignore most fields).
        """
        raw_line = (line or "").rstrip("\n")
        s0 = raw_line.strip()
        if not s0:
            return {"type": "noop", "quit": False}

        # Multi-line /call_python -c: allow pasting code with literal newlines by buffering
        # until shlex sees a closing quote.
        if self._call_python_pending is not None:
            combined = self._call_python_pending + "\n" + raw_line
            kind, payload = self._split_call_python_rest(combined.strip())
            if kind == "error" and isinstance(payload, str) and "No closing quotation" in payload:
                self._call_python_pending = combined
                return {"type": "command", "quit": False, "output": ""}
            self._call_python_pending = None
            s0 = combined.strip()
        else:
            # Start buffering if the user opened a quote but didn't close it yet.
            if s0.lower().startswith("/call_python"):
                kind, payload = self._split_call_python_rest(s0)
                if kind == "error" and isinstance(payload, str) and "No closing quotation" in payload:
                    self._call_python_pending = raw_line
                    return {"type": "command", "quit": False, "output": ""}

        imp = self._instruction_for_import(s0)
        if imp is _IMPORT_INSTRUCTION_ERROR:
            return {"type": "command", "quit": False, "output": ""}
        if isinstance(imp, str):
            if emit is None:
                answered, final_answer = self._execute_user_request(imp)
                self.repl_last_user_query = imp
                self.repl_last_assistant_answer = (
                    final_answer.strip()
                    if isinstance(final_answer, str) and final_answer.strip()
                    else None
                )
                from agentlib.llm import streaming as llm_streaming

                return {
                    "type": "turn",
                    "quit": False,
                    "answered": bool(answered),
                    "answer": final_answer,
                    "answer_streamed": llm_streaming.assistant_answer_was_streamed(),
                }
            with emit_sink_scope(emit):
                answered, final_answer = self._execute_user_request(imp)
                self.repl_last_user_query = imp
                self.repl_last_assistant_answer = (
                    final_answer.strip()
                    if isinstance(final_answer, str) and final_answer.strip()
                    else None
                )
                from agentlib.llm import streaming as llm_streaming

                return {
                    "type": "turn",
                    "quit": False,
                    "answered": bool(answered),
                    "answer": final_answer,
                    "answer_streamed": llm_streaming.assistant_answer_was_streamed(),
                }

        if emit is None:
            # Preserve legacy behavior (prints inside handlers).
            if s0.startswith("/"):
                res = self._execute_command_line(s0)
                d: dict = {"type": "command", "quit": bool(res.quit), "output": res.output}
                if res.prefill_prompt is not None:
                    d["prefill_prompt"] = res.prefill_prompt
                return d
            if s0.startswith("!"):
                res = self._cmd_run_shell_bang(s0)
                return {"type": "command", "quit": bool(res.quit), "output": res.output}
            answered, final_answer = self._execute_user_request(s0)
            self.repl_last_user_query = s0
            self.repl_last_assistant_answer = (
                final_answer.strip()
                if isinstance(final_answer, str) and final_answer.strip()
                else None
            )
            from agentlib.llm import streaming as llm_streaming

            return {
                "type": "turn",
                "quit": False,
                "answered": bool(answered),
                "answer": final_answer,
                "answer_streamed": llm_streaming.assistant_answer_was_streamed(),
            }

        with emit_sink_scope(emit):
            if s0.startswith("/"):
                res = self._execute_command_line(s0)
                payload = {"type": "command", "quit": bool(res.quit), "output": res.output}
                if res.prefill_prompt is not None:
                    payload["prefill_prompt"] = res.prefill_prompt
            elif s0.startswith("!"):
                res = self._cmd_run_shell_bang(s0)
                payload = {"type": "command", "quit": bool(res.quit), "output": res.output}
            else:
                answered, final_answer = self._execute_user_request(s0)
                self.repl_last_user_query = s0
                self.repl_last_assistant_answer = (
                    final_answer.strip()
                    if isinstance(final_answer, str) and final_answer.strip()
                    else None
                )
                from agentlib.llm import streaming as llm_streaming

                payload = {
                    "type": "turn",
                    "quit": False,
                    "answered": bool(answered),
                    "answer": final_answer,
                    "answer_streamed": llm_streaming.assistant_answer_was_streamed(),
                }
            return payload

    def _today_str(self) -> str:
        return datetime.date.today().strftime("%Y-%m-%d (%A)")

    def _instruction_for_import(self, s: str) -> object:
        """If line is `/import FILE`, return the synthetic user message; else ``None``. On parse/validation errors, return ``_IMPORT_INSTRUCTION_ERROR`` after printing."""
        st = (s or "").strip()
        # Only shell-split strings that are actually `/import` commands. Running
        # ``shlex.split`` on arbitrary long prompts (e.g. from ``ai(...)``) breaks on
        # unbalanced quotes and was mis-reported as ``/import: No closing quotation``.
        parts = st.split(None, 1)
        first = parts[0].lower() if parts else ""
        if first != "/import":
            return None
        try:
            toks = shlex.split(st)
        except ValueError as e:
            sink_print_compat(f"/import: {e}")
            return _IMPORT_INSTRUCTION_ERROR
        if not toks or toks[0].lower() != "/import":
            return None
        if len(toks) < 2:
            sink_print_compat("Usage: /import <file>")
            return _IMPORT_INSTRUCTION_ERROR
        raw = os.path.expanduser(shlex.join(toks[1:]).strip())
        if not raw:
            sink_print_compat("Usage: /import <file>")
            return _IMPORT_INSTRUCTION_ERROR
        path = self._resolve_session_path(raw)
        if not os.path.isfile(path):
            sink_print_compat(f"/import: not a file: {path!r}")
            return _IMPORT_INSTRUCTION_ERROR
        display = os.path.normpath(os.path.abspath(path))
        return (
            f"The file {display} contains some knowledge that you have learned in the past "
            "on how to do things.  You should read it and import it into this conversation we are having."
        )

    def _web_router_query(self, user_query: str, today_str: str, enabled_tools) -> Optional[str]:
        """Search query the turn must run first, or None.

        Only when ``agent.web_verification`` is on: the router is an extra model call per turn.
        """
        if not self.settings.get_bool(("agent", "web_verification"), False):
            return None
        if self._deliverable_skip_mandatory_web(user_query):
            return None
        return self._route_requires_websearch(
            user_query,
            today_str,
            self.primary_profile,
            enabled_tools,
            transcript_messages=self.messages,
        )

    def _execute_user_request(self, user_query: str) -> tuple[bool, Optional[str]]:
        """One normal REPL turn: append messages and run the agent loop."""
        from agentlib.llm import streaming as llm_streaming

        self._agent_turn_depth += 1
        try:
            return self._execute_user_request_body(user_query)
        finally:
            self._agent_turn_depth -= 1
            if self._agent_turn_depth <= 0:
                self._agent_turn_depth = 0
                self._flush_after_turn_send_queue()

    def _execute_user_request_body(self, user_query: str) -> tuple[bool, Optional[str]]:
        from agentlib.llm import streaming as llm_streaming

        llm_streaming.reset_assistant_answer_streamed()
        today_str = self._today_str()
        deliverable_wanted = self._user_wants_written_deliverable(user_query)
        sid0, tr0 = self._match_skill_for_turn(user_query)
        et_turn0 = self._effective_enabled_tools_for_skill(
            frozenset(self.enabled_tools), self.skills_map, sid0
        )
        et_turn = self._effective_enabled_tools_for_turn(
            base_enabled_tools=et_turn0,
            enabled_toolsets=self.enabled_toolsets,
            user_query=user_query,
        )
        if self._agent_turn_depth > 1:
            et_turn = frozenset(t for t in et_turn if t != "session_command")
        if self.verbose >= 1:
            d0 = (
                f"trigger match: longest substring {tr0!r} (skill {sid0!r})"
                if sid0 and tr0
                else "trigger match: no skill (no trigger substring matched)"
            )
            self._print_skill_usage_verbose(
                self.verbose,
                source="repl",
                skill_id=sid0,
                base_tools=self.enabled_tools,
                effective_tools=et_turn,
                detail=d0,
            )
        sprompt0 = (self.skills_map.get(sid0) or {}).get("prompt") if sid0 else None
        router_query = self._web_router_query(user_query, today_str, et_turn)
        web_required = bool(router_query)
        agent_system_message, turn_user = self._prepare_agent_turn_messages(
            user_query,
            today_str,
            self.second_opinion_on,
            self.cloud_ai_enabled,
            primary_profile=self.primary_profile,
            reviewer_ollama_model=self.reviewer_ollama_model,
            reviewer_hosted_profile=self.reviewer_hosted_profile,
            enabled_tools=et_turn,
            system_instruction_override=self.session_system_prompt,
            skill_suffix=sprompt0,
            cwd=self.session_cwd,
        )
        self.messages.append({"role": "user", "content": turn_user})
        _mw = preferred_web_search_tool(et_turn)
        if router_query and _mw:
            from agentlib.llm.tool_schemas import web_search_required_user_content

            self.messages.append(
                {
                    "role": "user",
                    "content": web_search_required_user_content(
                        _mw,
                        router_query,
                        tool_call_mode=self.settings.get_str(
                            ("agent", "tool_call_mode"), DEFAULT_TOOL_CALL_MODE
                        ),
                        primary_profile=self.primary_profile,
                    ),
                }
            )
        ms, msw, mtcw, mfpw = self._agent_loop_budget()
        answered, final_answer = run_agent_conversation_turn(
            self.messages,
            user_query,
            today_str,
            self._conversation_turn_deps,
            web_required=web_required,
            deliverable_wanted=deliverable_wanted,
            verbose=self.verbose,
            second_opinion_enabled=self.second_opinion_on,
            cloud_ai_enabled=self.cloud_ai_enabled,
            primary_profile=self.primary_profile,
            reviewer_hosted_profile=self.reviewer_hosted_profile,
            reviewer_ollama_model=self.reviewer_ollama_model,
            enabled_tools=et_turn,
            interactive_tool_recovery=True,
            print_answer=False,
            max_agent_steps=ms,
            max_agent_steps_web=msw,
            max_tool_calls_web=mtcw,
            max_fetch_page_web=mfpw,
            agent_system_message=agent_system_message,
        )
        if self.session_save_path:
            try:
                self._save_context_bundle(
                    self.session_save_path,
                    self.messages,
                    user_query,
                    final_answer,
                    answered,
                )
            except OSError as e:
                sink_emit({"type": "warning", "text": f"Warning: could not save context: {e}"})
        return bool(answered), final_answer

    def _run_with_selected_skill(
        self, req: str, sid: str, *, source: str, selection_rationale: str
    ) -> None:
        self.last_reuse_skill_id = sid
        src = (source or "").strip().lower()
        if src == "reuse":
            self._agent_progress("/skill reuse: using stored skill; starting…")
        elif src == "explicit":
            self._agent_progress("/skill: explicit skill selected; starting…")
        else:
            self._agent_progress("/skill auto: skill selected; starting…")
        et_turn0 = self._effective_enabled_tools_for_skill(
            frozenset(self.enabled_tools), self.skills_map, sid
        )
        et_turn = self._effective_enabled_tools_for_turn(
            base_enabled_tools=et_turn0,
            enabled_toolsets=self.enabled_toolsets,
            user_query=req,
        )
        rec = self.skills_map.get(sid) or {}
        skill_prompt = (rec.get("prompt") or "").strip() if isinstance(rec, dict) else ""
        if src == "reuse":
            sink_print_compat(
                f"/skill reuse: using skill {sid!r} (model skill selection skipped). "
                f"{selection_rationale}".strip()
            )
        elif src == "explicit":
            sink_print_compat(f"/skill: using skill {sid!r}. {selection_rationale}".strip())
        else:
            sink_print_compat(f"/skill auto selected {sid!r}. {selection_rationale}".strip())
        if self.verbose >= 1:
            self._print_skill_usage_verbose(
                self.verbose,
                source=f"skill_{src or 'auto'}",
                skill_id=sid,
                base_tools=self.enabled_tools,
                effective_tools=et_turn,
                detail=(
                    "reuse: same skill id as last /skill auto|reuse|<id>"
                    if src == "reuse"
                    else (
                        f"explicit skill id: {sid!r}"
                        if src == "explicit"
                        else f"model skill_id (not trigger): rationale={selection_rationale!r}"
                    )
                ),
            )
        today_str = self._today_str()
        deliverable_wanted = self._user_wants_written_deliverable(req)
        router_query = self._web_router_query(req, today_str, et_turn)
        web_required = bool(router_query)
        steps, raw_plan = self._skill_plan_steps(
            user_request=req,
            today_str=today_str,
            skill_id=sid,
            skills_map=self.skills_map,
            primary_profile=self.primary_profile,
            _enabled_tools=et_turn,
            verbose=self.verbose,
            _system_prompt_override=self.session_system_prompt,
        )
        if steps:
            wf = ((rec.get("workflow") or {}) if isinstance(rec, dict) else {}) or {}
            step_prompt = (wf.get("step_prompt") or "").strip()
            sink_print_compat(f"Skill workflow: executing {len(steps)} step(s).", flush=True)
            self._agent_progress(f"Running {len(steps)}-step skill workflow…")
            if self.verbose >= 1:
                rp = raw_plan or ""
                cap = 1200
                preview = rp if len(rp) <= cap else rp[:cap] + "…"
                sink_print_compat(f"[*] [skills:planner] raw ({len(rp)} chars): {preview}")
            step_answers: list[str] = []
            for i, st in enumerate(steps, start=1):
                title = st.get("title") or f"step {i}"
                details = st.get("details") or ""
                success = st.get("success") or ""
                step_user = (
                    f"{req}\n\n"
                    f"Step {i}/{len(steps)}: {title}\n"
                    + (f"Details: {details}\n" if details else "")
                    + (f"Success: {success}\n" if success else "")
                    + ("\n" + step_prompt if step_prompt else "")
                )
                et_step = self._effective_enabled_tools_for_skill(
                    frozenset(self.enabled_tools), self.skills_map, sid
                )
                tit_one = (title or "")[:120]
                if len(title or "") > 120:
                    tit_one += "…"
                self._agent_progress(f"Workflow step {i}/{len(steps)}: {tit_one}")
                sprompt0 = skill_prompt
                step_system, step_user_msg = self._prepare_agent_turn_messages(
                    step_user,
                    today_str,
                    self.second_opinion_on,
                    self.cloud_ai_enabled,
                    primary_profile=self.primary_profile,
                    reviewer_ollama_model=self.reviewer_ollama_model,
                    reviewer_hosted_profile=self.reviewer_hosted_profile,
                    enabled_tools=et_step,
                    system_instruction_override=self.session_system_prompt,
                    skill_suffix=sprompt0,
                    cwd=self.session_cwd,
                )
                self.messages.append({"role": "user", "content": step_user_msg})
                _mw_step = preferred_web_search_tool(et_step)
                if router_query and _mw_step and i == 1:
                    from agentlib.llm.tool_schemas import web_search_required_user_content

                    self.messages.append(
                        {
                            "role": "user",
                            "content": web_search_required_user_content(
                                _mw_step,
                                router_query,
                                tool_call_mode=self.settings.get_str(
                                    ("agent", "tool_call_mode"), DEFAULT_TOOL_CALL_MODE
                                ),
                                primary_profile=self.primary_profile,
                            ),
                        }
                    )
                ms, msw, mtcw, mfpw = self._agent_loop_budget()
                answered, final_answer = run_agent_conversation_turn(
                    self.messages,
                    step_user,
                    today_str,
                    self._conversation_turn_deps,
                    web_required=web_required if i == 1 else False,
                    deliverable_wanted=deliverable_wanted,
                    verbose=self.verbose,
                    second_opinion_enabled=self.second_opinion_on,
                    cloud_ai_enabled=self.cloud_ai_enabled,
                    primary_profile=self.primary_profile,
                    reviewer_hosted_profile=self.reviewer_hosted_profile,
                    reviewer_ollama_model=self.reviewer_ollama_model,
                    enabled_tools=et_step,
                    interactive_tool_recovery=True,
                    print_answer=False,
                    max_agent_steps=ms,
                    max_agent_steps_web=msw,
                    max_tool_calls_web=mtcw,
                    max_fetch_page_web=mfpw,
                    agent_system_message=step_system,
                )
                self._agent_progress(f"Step {i}/{len(steps)} finished.")
                if final_answer:
                    step_answers.append(final_answer)
                    self.messages.append(
                        {
                            "role": "assistant",
                            "content": json.dumps({"action": "answer", "answer": final_answer}),
                        }
                    )
            if step_answers:
                sink_print_compat(step_answers[-1])
            return

        self._agent_progress("Running a single agent turn with the selected skill…")
        skill_system, skill_user = self._prepare_agent_turn_messages(
            req,
            today_str,
            self.second_opinion_on,
            self.cloud_ai_enabled,
            primary_profile=self.primary_profile,
            reviewer_ollama_model=self.reviewer_ollama_model,
            reviewer_hosted_profile=self.reviewer_hosted_profile,
            enabled_tools=et_turn,
            system_instruction_override=self.session_system_prompt,
            skill_suffix=skill_prompt,
            cwd=self.session_cwd,
        )
        self.messages.append({"role": "user", "content": skill_user})
        _mw2 = preferred_web_search_tool(et_turn)
        if router_query and _mw2:
            from agentlib.llm.tool_schemas import web_search_required_user_content

            self.messages.append(
                {
                    "role": "user",
                    "content": web_search_required_user_content(
                        _mw2,
                        router_query,
                        tool_call_mode=self.settings.get_str(
                            ("agent", "tool_call_mode"), DEFAULT_TOOL_CALL_MODE
                        ),
                        primary_profile=self.primary_profile,
                    ),
                }
            )
        ms, msw, mtcw, mfpw = self._agent_loop_budget()
        run_agent_conversation_turn(
            self.messages,
            req,
            today_str,
            self._conversation_turn_deps,
            web_required=web_required,
            deliverable_wanted=deliverable_wanted,
            verbose=self.verbose,
            second_opinion_enabled=self.second_opinion_on,
            cloud_ai_enabled=self.cloud_ai_enabled,
            primary_profile=self.primary_profile,
            reviewer_hosted_profile=self.reviewer_hosted_profile,
            reviewer_ollama_model=self.reviewer_ollama_model,
            enabled_tools=et_turn,
            interactive_tool_recovery=True,
            max_agent_steps=ms,
            max_agent_steps_web=msw,
            max_tool_calls_web=mtcw,
            max_fetch_page_web=mfpw,
            agent_system_message=skill_system,
        )

    def _repl_register_extension_command(
        self,
        key: str,
        handler: Callable[..., SessionLineResult],
        *,
        complete: Optional[Callable[..., list[str]]] = None,
    ) -> None:
        k = key.lower()
        from agentlib.repl.command_registry import core_command_names

        if k in core_command_names():
            # Built-in commands are matched first, so the extension's handler would never run.
            raise ValueError(f"{k} is a built-in command; an extension cannot replace it")
        self._repl_extension_commands[k] = handler
        if complete is not None:
            self._repl_extension_completers[k] = complete

    def _repl_extension_help_text(self) -> str:
        """Extra ``/help`` lines from loaded REPL extensions (see :meth:`ReplExtensionRegistry.register_help`)."""
        chunks: list[str] = []
        for rec in self._repl_extensions_loaded:
            for c in rec.help_chunks:
                if isinstance(c, str) and c.strip():
                    chunks.append(c.strip())
        if not chunks:
            return ""
        lines = ["  Loaded extensions (/load):"]
        for chunk in chunks:
            for raw in chunk.splitlines():
                ln = raw.strip()
                if ln:
                    lines.append("  " + ln)
        return "\n".join(lines) + "\n"

    def _repl_unwind_extension_commands(self, keys: tuple[str, ...]) -> None:
        for k in keys:
            self._repl_extension_commands.pop(k, None)
            self._repl_extension_completers.pop(k, None)

    def _repl_unload_all_extensions(self) -> None:
        seen: set[str] = set()
        for rec in reversed(self._repl_extensions_loaded):
            if rec.module_name not in seen:
                sys.modules.pop(rec.module_name, None)
                seen.add(rec.module_name)
        self._repl_extensions_loaded.clear()
        self._repl_extension_commands.clear()
        self._repl_extension_completers.clear()

    def _repl_drop_loaded_extension_path(self, resolved_path: Path) -> int:
        """Unload extension records that match ``resolved_path`` (same file re-``/load``ed).

        Returns how many prior records were removed.
        """
        key = str(resolved_path)
        n_before = len(self._repl_extensions_loaded)
        kept: list[_LoadedReplExtension] = []
        for rec in self._repl_extensions_loaded:
            if rec.path == key:
                self._repl_unwind_extension_commands(rec.command_keys)
            else:
                kept.append(rec)
        self._repl_extensions_loaded = kept
        return n_before - len(kept)

    def _repl_run_post_load_lines(self, lines: list[str]) -> None:
        self._repl_post_load_depth += 1
        try:
            if self._repl_post_load_depth > MAX_REPL_POST_LOAD_DEPTH:
                sink_print_compat(
                    f"/load: post-load nesting exceeded ({MAX_REPL_POST_LOAD_DEPTH}); skipping further post-load lines."
                )
                return
            for raw in lines:
                ln = (raw or "").strip()
                if not ln:
                    continue
                res = self.execute_line(ln)
                out = (res.get("output") or "").strip() if isinstance(res, dict) else ""
                if out:
                    sink_print_compat(out)
        finally:
            self._repl_post_load_depth -= 1

    def _try_dispatch_repl_extension(self, s: str) -> Optional[SessionLineResult]:
        """Dispatch ``/extname …`` to a loaded extension handler.

        Split only the leading command token; do **not** ``shlex.split`` the full line — user prose
        often contains apostrophes (e.g. ``doesn't``) which breaks shell parsing and drops dispatch.
        """
        if not self._repl_extension_commands:
            return None
        stripped = (s or "").strip()
        if not stripped.startswith("/"):
            return None
        i = 1
        n = len(stripped)
        while i < n and not stripped[i].isspace():
            i += 1
        key = stripped[:i].lower()
        handler = self._repl_extension_commands.get(key)
        if handler is None:
            return None
        rest = stripped[i:].lstrip()
        try:
            return handler(self, rest)
        except BaseException:
            sink_print_compat(traceback.format_exc())
            return SessionLineResult()

    def _repl_load_describe_extension_options(self, path: Path) -> SessionLineResult:
        """Import ``path`` ephemerally and print ``describe_repl_load_options()`` if present."""
        path = path.resolve()
        if not path.is_file():
            sink_print_compat(f"/load: not a file: {path}")
            return SessionLineResult()
        digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
        module_name = f"repl_ext_doc_{digest}"
        sys.modules.pop(module_name, None)
        spec = importlib.util.spec_from_file_location(module_name, str(path))
        if spec is None or spec.loader is None:
            sink_print_compat(f"/load: could not load spec for {path!r}")
            return SessionLineResult()
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(module_name, None)
            sink_print_compat(traceback.format_exc())
            return SessionLineResult()
        fn = getattr(mod, "describe_repl_load_options", None)
        if callable(fn):
            try:
                text = fn()
            except BaseException:
                sys.modules.pop(module_name, None)
                sink_print_compat(traceback.format_exc())
                return SessionLineResult()
            sys.modules.pop(module_name, None)
            if text is not None:
                sink_print_compat(str(text).rstrip())
                return SessionLineResult()
        sys.modules.pop(module_name, None)
        sink_print_compat(
            f"{path.name}: no ``describe_repl_load_options()`` hook (or it returned ``None``).\n"
            "Extension authors can define ``def describe_repl_load_options() -> str:`` to document "
            "``/load`` flags for this file. See also the module docstring and project README."
        )
        return SessionLineResult()

    def _cmd_repl_load(self, s: str) -> SessionLineResult:
        try:
            parts = shlex.split(s.strip())
        except ValueError as e:
            sink_print_compat(f"/load: {e}")
            return SessionLineResult()
        if len(parts) < 2:
            sink_print_compat(
                "/load FILE.py [ … --OPTIONS ]\n\n"
                "Load a Python file that defines ``register_repl(session, registry)``.\n"
                "Tokens after the first ``--`` following the path are treated as ``/load`` options; "
                "normalized names appear on ``registry.load_flags`` (e.g. ``--foo-bar`` → ``foo_bar``).\n"
                "The registry can ``register_command('name', handler)`` for ``/name`` lines and "
                "``register_help('…')`` to append lines to ``/help``, and "
                "``register_settings(ID, defaults)`` to add settings (``/set ID.NAME VALUE``).\n"
                "Return ``None``, a single str, or a list of str lines to run via ``execute_line`` after loading.\n\n"
                "Documentation for a specific file (does not register the extension):\n"
                "  /load FILE.py --help     or  /load FILE.py -h\n"
                "  /load info FILE.py\n\n"
                "If the module defines ``describe_repl_load_options() -> str``, that text is printed; "
                "otherwise a short default message is shown.\n\n"
                "Use ``/unload`` to drop all loaded extensions."
            )
            return SessionLineResult()
        if parts[1].lower() == "info":
            if len(parts) < 3:
                sink_print_compat("Usage: /load info FILE.py")
                return SessionLineResult()
            path_tokens = parts[2:]
            path_raw = shlex.join(path_tokens) if len(path_tokens) > 1 else path_tokens[0]
            path = Path(self._resolve_session_path(path_raw)).resolve()
            return self._repl_load_describe_extension_options(path)
        rest = parts[1:]
        help_idx: Optional[int] = None
        for i, t in enumerate(rest):
            if t in ("--help", "-h"):
                help_idx = i
                break
        if help_idx is not None:
            prefix = rest[:help_idx]
            trailing = rest[help_idx + 1 :]
            if trailing:
                sink_print_compat("/load: tokens after --help are ignored for documentation.")
            fake_parts = ["/load", *prefix]
            err, path_tokens, _raw_before_help = _split_repl_load_path_and_flags(fake_parts)
            if err:
                sink_print_compat(f"/load: {err}")
                return SessionLineResult()
            path_raw = shlex.join(path_tokens) if len(path_tokens) > 1 else path_tokens[0]
            path = Path(self._resolve_session_path(path_raw)).resolve()
            return self._repl_load_describe_extension_options(path)
        err, path_tokens, raw_flags = _split_repl_load_path_and_flags(parts)
        if err:
            sink_print_compat(f"/load: {err}")
            return SessionLineResult()
        load_flags, flag_warn = _normalize_repl_load_flags(raw_flags)
        for w in flag_warn:
            sink_print_compat(f"/load: {w}")
        path_raw = shlex.join(path_tokens) if len(path_tokens) > 1 else path_tokens[0]
        path = Path(self._resolve_session_path(path_raw)).resolve()
        if not path.is_file():
            sink_print_compat(f"/load: not a file: {path}")
            return SessionLineResult()
        if self._repl_drop_loaded_extension_path(path):
            sink_print_compat("/load: replacing earlier registration of the same file.")
        digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
        module_name = f"repl_ext_{digest}"
        if module_name in sys.modules:
            del sys.modules[module_name]
        spec = importlib.util.spec_from_file_location(module_name, str(path))
        if spec is None or spec.loader is None:
            sink_print_compat(f"/load: could not load spec for {path!r}")
            return SessionLineResult()
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(module_name, None)
            sink_print_compat(traceback.format_exc())
            return SessionLineResult()
        register_fn = getattr(mod, "register_repl", None)
        if not callable(register_fn):
            sys.modules.pop(module_name, None)
            sink_print_compat(
                f"/load: module {path.name!r} has no callable ``register_repl(session, registry)``."
            )
            return SessionLineResult()
        reg = ReplExtensionRegistry(session=self, script_path=str(path), load_flags=load_flags)
        try:
            post = register_fn(self, reg)
        except BaseException:
            self._repl_unwind_extension_commands(tuple(dict.fromkeys(reg.command_keys())))
            sys.modules.pop(module_name, None)
            sink_print_compat(traceback.format_exc())
            return SessionLineResult()
        if post is None:
            post_lines: list[str] = []
        elif isinstance(post, str):
            post_lines = [post] if post.strip() else []
        elif isinstance(post, (list, tuple)):
            post_lines = [str(x) for x in post if str(x).strip()]
        else:
            self._repl_unwind_extension_commands(tuple(dict.fromkeys(reg.command_keys())))
            sys.modules.pop(module_name, None)
            sink_print_compat("/load: register_repl must return None, str, or list[str].")
            return SessionLineResult()
        keys = tuple(dict.fromkeys(reg.command_keys()))
        help_chunks = reg.help_chunks()
        self._repl_extensions_loaded.append(
            _LoadedReplExtension(module_name, str(path), keys, help_chunks=help_chunks, load_flags=load_flags)
        )
        sink_print_compat(f"/load: registered extension from {str(path)!r} ({len(keys)} command(s)).")
        if post_lines:
            self._repl_run_post_load_lines(post_lines)
        return SessionLineResult()

    def _cmd_repl_unload(self, s: str) -> SessionLineResult:
        parts = shlex.split(s.strip())
        if len(parts) > 1:
            sink_print_compat("Usage: /unload")
            return SessionLineResult()
        if not self._repl_extensions_loaded:
            sink_print_compat("(No REPL extensions loaded.)")
            return SessionLineResult()
        self._repl_unload_all_extensions()
        sink_print_compat("Unloaded all REPL extensions.")
        return SessionLineResult()

    def _cmd_repl_extensions(self, s: str) -> SessionLineResult:
        if not self._repl_extensions_loaded:
            sink_print_compat("(No REPL extensions loaded.)")
            return SessionLineResult()
        for rec in self._repl_extensions_loaded:
            keys = ", ".join(rec.command_keys) if rec.command_keys else "(no slash commands)"
            extra = ""
            if rec.load_flags:
                extra = f"  [{', '.join(sorted(rec.load_flags))}]"
            sink_print_compat(f"  {rec.path}  →  {keys}{extra}")
        return SessionLineResult()

    def _execute_command_line(self, s: str) -> SessionLineResult:
        from agentlib.repl.command_registry import dispatch_repl_command

        res = dispatch_repl_command(self, s)
        if res is not None:
            return res
        ext_res = self._try_dispatch_repl_extension(s)
        if ext_res is not None:
            return ext_res
        sink_print_compat(f"Unknown command {s.split()[0]!r}. Try /help.")
        return SessionLineResult()

    def _cmd_fork(self, s: str) -> SessionLineResult:
        """`/fork` — same as TUI entry handler; required for agent_send / delegate paths."""
        from agentlib.tui_parse import parse_fork_command

        hook = self.python_fork_agent
        if hook is None:
            sink_print_compat("/fork requires a multi-agent host (e.g. agent_tui.py); fork hook not configured.")
            return SessionLineResult()
        parsed = parse_fork_command((s or "").strip())
        if parsed is None:
            sink_print_compat('Usage: /fork NAME  or  /fork NAME "cmd1,cmd2,…"')
            return SessionLineResult()
        name, cmds = parsed
        try:
            r = hook(name, cmds)
        except Exception as e:
            sink_print_compat(f"/fork: {type(e).__name__}: {e}")
            return SessionLineResult()
        out = ""
        if isinstance(r, dict):
            if r.get("ok") and r.get("reused"):
                lab = r.get("label") or name
                return self._emit_repl_command_text(
                    f"Reused existing lane {lab!r} (no duplicate fork)."
                )
            try:
                out = json.dumps(r, ensure_ascii=False)
            except (TypeError, ValueError):
                out = str(r)
        elif r is not None:
            out = str(r)
        return SessionLineResult(output=out)

    def _cmd_fork_background(self, s: str) -> SessionLineResult:
        """`/fork_background` — same as TUI entry handler; required for agent_send / delegate paths."""
        from agentlib.tui_parse import parse_fork_background_command

        hook = self.python_fork_background_agent
        if hook is None:
            sink_print_compat(
                "/fork_background requires a multi-agent host (e.g. agent_tui.py); fork hook not configured."
            )
            return SessionLineResult()
        parsed = parse_fork_background_command((s or "").strip())
        if parsed is None:
            sink_print_compat('Usage: /fork_background NAME  or  /fork_background NAME "cmd1,cmd2,…"')
            return SessionLineResult()
        name, cmds = parsed
        try:
            r = hook(name, cmds)
        except Exception as e:
            sink_print_compat(f"/fork_background: {type(e).__name__}: {e}")
            return SessionLineResult()
        out = ""
        if isinstance(r, dict):
            try:
                out = json.dumps(r, ensure_ascii=False)
            except (TypeError, ValueError):
                out = str(r)
        elif r is not None:
            out = str(r)
        return SessionLineResult(output=out)

    def _cmd_clipboard(self, s: str) -> SessionLineResult:
        """`/clipboard copy`, `/clipboard copy all`, `/clipboard paste` (paste returns `prefill_prompt`; host injects into input)."""

        def usage() -> None:
            sink_print_compat("/clipboard copy | copy all | paste")

        try:
            parts = shlex.split((s or "").strip())
        except ValueError as e:
            sink_print_compat(f"/clipboard: {e}")
            return SessionLineResult()

        if len(parts) < 2:
            usage()
            return SessionLineResult()

        sub = parts[1].lower()
        if sub == "copy":
            if len(parts) == 3 and parts[2].lower() == "all":
                try:
                    snap = json.dumps(self.messages, indent=2, ensure_ascii=False, default=str)
                except (TypeError, ValueError) as e:
                    sink_print_compat(f"/clipboard copy all: serialize error: {e}")
                    return SessionLineResult()
                try:
                    clipboard_write_text(snap)
                except ClipboardError as e:
                    sink_print_compat(f"/clipboard: {e}")
                    return SessionLineResult()
                sink_print_compat(f"Copied session to clipboard ({len(snap)} characters).")
                return SessionLineResult()
            if len(parts) != 2:
                usage()
                return SessionLineResult()
            ans = self.repl_last_assistant_answer
            if not isinstance(ans, str) or not ans.strip():
                sink_print_compat("(Nothing to copy: no last assistant answer in this lane yet.)")
                return SessionLineResult()
            try:
                clipboard_write_text(ans)
            except ClipboardError as e:
                sink_print_compat(f"/clipboard: {e}")
                return SessionLineResult()
            sink_print_compat(f"Copied last answer to clipboard ({len(ans)} characters).")
            return SessionLineResult()

        if sub == "paste":
            if len(parts) != 2:
                usage()
                return SessionLineResult()
            try:
                clip = clipboard_read_text()
            except ClipboardError as e:
                sink_print_compat(f"/clipboard: {e}")
                return SessionLineResult()
            line = (clip or "").replace("\x00", "").rstrip("\r\n")
            if not line.strip():
                sink_print_compat("(Clipboard is empty.)")
                return SessionLineResult()
            return SessionLineResult(
                output=f"Pasted from clipboard ({len(line)} characters) — edit below, press Enter when ready.",
                prefill_prompt=line,
            )

        usage()
        return SessionLineResult()

    def _cmd_context(self, s: str) -> SessionLineResult:
        try:
            parts = shlex.split(s.strip())
        except ValueError as e:
            sink_print_compat(f"/context: {e}")
            return SessionLineResult()
        if len(parts) < 3:
            sink_print_compat("/context load|save|start_log FILE")
            return SessionLineResult()
        sub = parts[1].lower()
        path = " ".join(parts[2:]) if len(parts) > 3 else parts[2]
        if sub == "load":
            return self._context_load_path(path)
        if sub == "save":
            return self._context_snapshot_save_path(path)
        if sub == "start_log":
            return self._context_start_log_path(path)
        sink_print_compat("/context load|save|start_log FILE")
        return SessionLineResult()

    def _cmd_last(self, s: str) -> SessionLineResult:
        try:
            parts = shlex.split(s.strip())
        except ValueError as e:
            sink_print_compat(f"/last: {e}")
            return SessionLineResult()
        if len(parts) < 2:
            sink_print_compat("/last answer|question [NAME]")
            return SessionLineResult()
        sub = parts[1].lower()
        arg = parts[2] if len(parts) > 2 else None
        if len(parts) > 3:
            arg = " ".join(parts[2:])
        if sub == "answer":
            return self._sink_host_ctl_result(self.host_ctl("last_answer", arg))
        if sub == "question":
            return self._sink_host_ctl_result(self.host_ctl("last_question", arg))
        sink_print_compat("/last answer|question [NAME]")
        return SessionLineResult()

    def _cmd_source(self, s: str) -> SessionLineResult:
        """
        Read a file of commands/prompts and execute them line-by-line.

        Similar to bash `source`: each non-empty line is processed as if typed into the REPL.
        """
        try:
            toks = shlex.split(s)
        except ValueError as e:
            sink_print_compat(f"/source: {e}")
            return SessionLineResult()
        if len(toks) < 2:
            sink_print_compat("Usage: /source <file>")
            return SessionLineResult()
        path = os.path.expanduser(" ".join(toks[1:]).strip())
        if not path:
            sink_print_compat("Usage: /source <file>")
            return SessionLineResult()
        try:
            with open(path, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
        except OSError as e:
            sink_print_compat(f"/source error: {e}")
            return SessionLineResult()

        executed = 0
        for raw in lines:
            line = (raw or "").rstrip("\n")
            if not line.strip():
                continue
            executed += 1
            res = self.execute_line(line)
            out = (res or {}).get("output") or ""
            if out:
                sink_print_compat(out)
            if bool((res or {}).get("quit", False)):
                return SessionLineResult(quit=True)
        sink_print_compat(f"Sourced {executed} line(s) from {path!r}.")
        return SessionLineResult()

    def _repl_shell_run(self, cmd: str) -> SessionLineResult:
        cmd = (cmd or "").strip()
        if not cmd:
            sink_print_compat("/run_command: missing command.")
            return SessionLineResult()

        sink_print_compat(self._session_run_command(cmd))
        return SessionLineResult()

    def _cmd_run_shell_bang(self, s: str) -> SessionLineResult:
        """``! COMMAND`` → same shell execution as ``/run_command COMMAND``."""
        t = (s or "").strip()
        if not t.startswith("!"):
            sink_print_compat("Internal error: expected line starting with '!'.")
            return SessionLineResult()
        cmd = t[1:].lstrip()
        if not cmd:
            sink_print_compat(
                "Usage: ! <shell command>\n"
                "(same as /run_command). Try /run_command help."
            )
            return SessionLineResult()
        return self._repl_shell_run(cmd)

    def _cmd_run_command(self, s: str) -> SessionLineResult:
        """Run a local shell command (``run_command`` tool backend; shell=True)."""
        t = (s or "").strip()
        low = t.lower()
        prefix = "/run_command"
        if not low.startswith(prefix):
            sink_print_compat("/run_command: invalid invocation.")
            return SessionLineResult()
        rest = t[len(prefix) :].lstrip()
        if not rest or rest.lower() in ("help", "-h", "--help", "-?"):
            sink_print_compat(
                "/run_command — run a shell command on this machine (subprocess, shell=True)\n\n"
                "Usage:\n"
                "  /run_command help\n"
                "  /run_command COMMAND       Everything after the command name is passed to your shell\n\n"
                "Shorthand:\n"
                "  ! COMMAND                  Same as /run_command COMMAND\n\n"
                "Working directory:\n"
                "  Commands run in this session's cwd (see /cd).\n\n"
                "Uses the same backend as the agent run_command tool; local/trusted use only."
            )
            return SessionLineResult()
        return self._repl_shell_run(rest)

    def _split_call_python_rest(self, s: str) -> tuple[str, object]:
        """Return (kind, payload): help | error | code | file.

        For ``file``, payload is ``list[str]``: ``[PATH, ARG, ...]`` from ``shlex.split`` (script path
        plus tokens forwarded as ``sys.argv`` for the executed script).
        """
        prefix = "/call_python"
        t = (s or "").strip()
        low = t.lower()
        if not low.startswith(prefix):
            return ("bad", None)
        rest = t[len(prefix) :].strip()
        if not rest or rest.lower() in ("help", "-h", "--help", "-?"):
            return ("help", None)
        try:
            parts = shlex.split(rest)
        except ValueError as e:
            return ("error", str(e))
        if not parts:
            return ("help", None)
        if parts[0] == "-c":
            if len(parts) < 2:
                return ("error", "/call_python -c requires Python source")
            # Allow multi-line code to be passed as a single CLI argument by embedding
            # `\n` sequences inside quotes: /call_python -c "line1\nline2".
            # Decode common escapes so users don't need literal newlines (which the REPL
            # would interpret as separate commands).
            raw = " ".join(parts[1:])
            try:
                decoded = bytes(raw, "utf-8").decode("unicode_escape")
            except Exception:
                decoded = raw
            return ("code", decoded)
        return ("file", parts)

    def _cmd_call_python(self, s: str) -> SessionLineResult:
        """
        Execute Python in this interpreter (full ``__builtins__`` — trusted users only).

        Injected globals: ``ai``, ``fork_agent``, ``list_agents``, ``switch_agent``, ``last_answer``,
        ``last_question``, ``session`` (this AgentSession),
        ``print`` (routes through emit/sink like other REPL output).

        ``ai(line)`` runs ``execute_line(line)`` on this session (LLM turns and ``/`` commands).
        ``ai(line, agent_name)`` forwards to ``python_delegate_line`` when configured (multi-agent UIs).

        ``fork_agent(name[, commands])`` calls ``python_fork_agent`` when configured.

        ``send(agent_name, cmd)`` forwards one or more commands (``cmd`` string, or iterable of strings)
        to another lane asynchronously when ``python_enqueue_line`` is wired; otherwise falls back to
        synchronous ``python_delegate_line``.

        ``list_agents()``, ``switch_agent(name)``, ``last_answer(name=None)``, ``last_question(name=None)``
        call ``session.host_ctl(...)`` when ``python_host_command`` is wired (e.g. ``agent_tui``).
        """
        kind, payload = self._split_call_python_rest(s)
        if kind == "help":
            sink_print_compat(
                "/call_python — run Python in the agent process\n\n"
                "Usage:\n"
                "  /call_python help\n"
                "  /call_python -c CODE          Python source (quote for spaces; supports \\n escapes)\n"
                "  /call_python PATH.py [ARG ...]  UTF-8 script; remaining tokens become sys.argv (after script path)\n"
                "                                  Relative paths after -f, --file, or < use this session's cwd (see /cd)\n\n"
                "Multi-line:\n"
                "  You can paste multi-line Python by opening a quote after -c and closing it on a later line.\n\n"
                "Globals:\n"
                "  ai(cmd)                       Same as typing ``cmd`` here (LLM or ``/command``).\n"
                "  ai(cmd, agent_name)           Target another agent when multi-agent hooks exist.\n"
                "  fork_agent(name [, cmds])     Fork a lane when ``python_fork_agent`` is wired.\n"
                "  send(name, cmd | cmds)       Async dispatch (queued during an in-flight turn).\n"
                "  turn(name, cmd | cmds)       Blocking dispatch; returns output (use turn('self', '…')).\n"
                "  list_agents()                 Snapshots lanes when ``python_host_command`` is wired.\n"
                "  switch_agent(name)            Focus lane by label (host).\n"
                "  last_answer([name]) · last_question([name])   Same as ``/last answer|question`` (host).\n"
                "  session.host_ctl(op, arg)     Low-level host RPC (same ops as slash commands).\n"
                "  session                       This AgentSession.\n"
                "  print(...)                    Routed like REPL output (emit when streaming).\n"
            )
            return SessionLineResult()
        if kind == "bad":
            sink_print_compat("/call_python: invalid invocation.")
            return SessionLineResult()
        if kind == "error":
            sink_print_compat(f"/call_python: {payload}")
            return SessionLineResult()

        session = self

        def ai(cmd: str, agent_name: Optional[str] = None) -> dict:
            line = (cmd or "").strip()
            if not line:
                return {"type": "noop", "quit": False}
            sub = (agent_name or "").strip()
            if sub:
                dl = session.python_delegate_line
                if dl is None:
                    sink_print_compat(
                        "ai(..., agent_name) requires a multi-agent host "
                        "(e.g. agent_tui.py); delegate hook not configured."
                    )
                    return {"type": "command", "quit": False, "output": "delegate unavailable"}
                return dl(sub, line)
            return session.execute_line(line)

        def fork_agent(name: str, commands: Optional[Iterable[str]] = None) -> dict:
            hook = session.python_fork_agent
            cmds = None if commands is None else list(commands)
            if hook is None:
                sink_print_compat(
                    "fork_agent() requires a multi-agent host (e.g. agent_tui.py); hook not configured."
                )
                return {"type": "fork", "ok": False, "error": "fork unavailable"}
            return hook(str(name).strip(), cmds)

        def list_agents() -> dict:
            return session.host_ctl("list_agents")

        def switch_agent(name: str) -> dict:
            return session.host_ctl("switch", str(name).strip())

        def last_answer(agent_name: Optional[str] = None) -> dict:
            a = (agent_name or "").strip()
            return session.host_ctl("last_answer", a if a else None)

        def last_question(agent_name: Optional[str] = None) -> dict:
            a = (agent_name or "").strip()
            return session.host_ctl("last_question", a if a else None)

        def _cmds_from_send_arg(cmd) -> list[str]:
            if isinstance(cmd, str):
                sline = cmd.strip()
                return [sline] if sline else []
            try:
                return [str(x).strip() for x in cmd if str(x).strip()]
            except TypeError:
                return []

        def send(agent_name: str, cmd) -> dict:
            nm = str(agent_name or "").strip()
            if not nm:
                sink_print_compat("send() requires a non-empty agent name.")
                return {"type": "command", "quit": False, "output": "bad send"}
            cmds = _cmds_from_send_arg(cmd)
            if not cmds:
                sink_print_compat("send() requires a non-empty command.")
                return {"type": "command", "quit": False, "output": "bad send"}
            out = session._schedule_send(nm, cmds)
            return {"type": "command", "quit": False, "output": out}

        def turn(agent_name: str, cmd) -> dict:
            nm = str(agent_name or "").strip()
            if not nm:
                sink_print_compat("turn() requires a non-empty agent name.")
                return {"type": "command", "quit": False, "output": "bad turn"}
            cmds = _cmds_from_send_arg(cmd)
            if not cmds:
                sink_print_compat("turn() requires a non-empty command.")
                return {"type": "command", "quit": False, "output": "bad turn"}
            chunks: list[str] = []
            for line in cmds:
                res = session._execute_turn_for_agent(nm, line)
                chunks.append(session._format_dispatch_result(nm, res))
                if res.get("quit"):
                    break
            return {"type": "command", "quit": False, "output": "\n\n".join(chunks) if chunks else "OK"}

        g = {
            "__builtins__": __builtins__,
            "__name__": "__call_python__",
            "ai": ai,
            "fork_agent": fork_agent,
            "send": send,
            "turn": turn,
            "list_agents": list_agents,
            "switch_agent": switch_agent,
            "last_answer": last_answer,
            "last_question": last_question,
            "session": session,
            "print": sink_print_compat,
        }

        try:
            if kind == "code":
                assert payload is not None
                filename = "<call_python -c>"
                src = payload
            else:
                assert isinstance(payload, list) and payload
                parts = payload
                path = Path(parts[0]).expanduser()
                if not path.is_file():
                    sink_print_compat(f"/call_python: not a file: {path}")
                    return SessionLineResult()
                filename = str(path.resolve())
                src = path.read_text(encoding="utf-8")
                argv_for_script = self._resolve_call_python_argv_paths([filename] + [str(x) for x in parts[1:]])
            code = compile(src, filename, "exec")
            # Use the same mapping for globals and locals so imports and top-level defs
            # live in ``g``. With ``exec(code, g, {})``, CPython treats the code like a class
            # body and binds module-level imports into the empty locals dict, so functions
            # (whose __globals__ is ``g``) see NameError for stdlib/third-party names.
            saved_argv = sys.argv
            if kind == "file":
                sys.argv = argv_for_script
            try:
                exec(code, g, g)
            finally:
                if kind == "file":
                    sys.argv = saved_argv
        except SystemExit as e:
            # Scripts often end with ``raise SystemExit(main())``; treat clean exits as success.
            code = e.code
            if code is None or code == 0 or code is False:
                return SessionLineResult()
            sink_print_compat(f"/call_python: script exited with status {code!r}")
            return SessionLineResult()
        except BaseException:
            sink_print_compat(traceback.format_exc())
            return SessionLineResult()

        return SessionLineResult()

    def _emit_repl_command_text(self, text: str) -> SessionLineResult:
        """Return ``output`` for the host (REPL loop, TUI, ``session_command``). Do not also ``sink_print`` — hosts with ``emit=`` would show the line twice."""
        t = (text or "").rstrip("\n")
        return SessionLineResult(output=t)

    def _cmd_while(self, s: str) -> SessionLineResult:
        try:
            wtoks = shlex.split(s)
        except ValueError as e:
            sink_print_compat(f"/while: {e}")
            return SessionLineResult()
        if len(wtoks) == 1 or (len(wtoks) == 2 and wtoks[1].lower() in ("help", "-h", "--help")):
            sink_print_compat(
                "Usage:\n"
                "  /while [--max N] <condition> do <action>\n"
                "  <condition> and <action> are shlex-quoted; use double or single quotes (use the other kind for quotes inside).\n"
                "  Like C while (CONDITION) { … }: the judge returns whether CONDITION is TRUE or FALSE right now.\n"
                "    1 = TRUE — stay in the loop (run <action>, then re-check).\n"
                "    0 = FALSE — exit the loop (do not run <action>).\n"
                "  Default --max is 50 iterations (each iteration: one judge + at most one body).\n"
                "\n"
                "  Body: one or more comma-separated quoted prompts (shlex; add a space before each comma if your\n"
                "  shell glues commas, e.g.  \"a\" , \"b\"  or  \"a\", \"b\"  both work).\n"
                "  Examples:\n"
                '    /while "pytest is still failing" do "fix from output and run pytest"\n'
                "    /while 'work remains' do 'step A', 'step B', 'step C'\n"
                "    /while --max 10 'server not yet returning 200' do 'patch and curl until OK'\n"
            )
            return SessionLineResult()
        try:
            max_while, while_cond, body_prompts = self._parse_while_repl_tokens(wtoks)
        except ValueError as e:
            sink_print_compat(f"/while: {e}")
            return SessionLineResult()
        try:
            abort_while = False
            for wit in range(1, max_while + 1):
                try:
                    bit = self._call_while_condition_judge(
                        while_cond,
                        self.messages,
                        primary_profile=self.primary_profile,
                        verbose=self.verbose,
                    )
                except KeyboardInterrupt:
                    self._agent_progress("Cancelled /while (condition check).")
                    sink_print_compat("\n[Cancelled]\n")
                    break
                if bit == 0:
                    sink_print_compat(
                        f"/while: condition false (judge returned 0). Exiting after check {wit}/{max_while}."
                    )
                    break
                n_steps = len(body_prompts)
                for si, bp in enumerate(body_prompts, start=1):
                    uq = f"[ /while iteration {wit}/{max_while} step {si}/{n_steps} ]\n{bp}"
                    self._agent_progress(f"/while: iteration {wit}/{max_while} step {si}/{n_steps}")
                    try:
                        self._execute_user_request(uq)
                    except KeyboardInterrupt:
                        self._agent_progress("Cancelled /while (body).")
                        sink_print_compat("\n[Cancelled]\n")
                        abort_while = True
                        break
                if abort_while:
                    break
            else:
                sink_print_compat(f"/while: reached --max {max_while} without judge returning 0 (exit).")
        except Exception as e:
            sink_print_compat(f"/while error: {e}")
        return SessionLineResult()

    def _cmd_skill(self, s: str) -> SessionLineResult:
        try:
            toks = shlex.split(s)
        except ValueError as e:
            sink_print_compat(f"/skill: {e}")
            return SessionLineResult()
        if len(toks) < 2 or toks[1].lower() in ("help", "-h", "--help"):
            sink_print_compat(
                "Usage:\n"
                "  /skill list\n"
                "  /skill auto <request>\n"
                "  /skill reuse <request>\n"
                "  /skill <skill-id> <request>\n"
            )
            return SessionLineResult()
        sub = toks[1].strip()
        if sub.lower() in ("list", "ls"):
            if not self.skills_map:
                sink_print_compat("(no skills loaded)")
            else:
                sink_print_compat("Skills:")
                for sid in sorted(self.skills_map.keys()):
                    rec = self.skills_map.get(sid) or {}
                    desc = (rec.get("description") or "").strip() if isinstance(rec, dict) else ""
                    sink_print_compat(f"- {sid}" + (f": {desc}" if desc else ""))
            return SessionLineResult()
        if sub.lower() == "auto":
            req = " ".join(toks[2:]).strip()
            if not req:
                sink_print_compat("Usage: /skill auto <request>")
                return SessionLineResult()
            sid, why = self._ml_select_skill_id(
                req, self.skills_map, primary_profile=self.primary_profile, verbose=self.verbose
            )
            if not sid:
                sink_print_compat(f"/skill auto: no skill selected. {why}".strip())
                return SessionLineResult()
            self._run_with_selected_skill(req, sid, source="auto", selection_rationale=why)
            return SessionLineResult()
        if sub.lower() == "reuse":
            req = " ".join(toks[2:]).strip()
            if not req:
                sink_print_compat("Usage: /skill reuse <request>")
                return SessionLineResult()
            if not self.last_reuse_skill_id:
                sink_print_compat("/skill reuse: no stored skill. Run /skill auto <request> or /skill <id> <request> first.")
                return SessionLineResult()
            sid2 = self.last_reuse_skill_id
            if sid2 not in self.skills_map:
                sink_print_compat(
                    f"/skill reuse: stored skill {sid2!r} is not in the current skill set. "
                    "Run /skill auto again (check skills_dir / /save)."
                )
                self.last_reuse_skill_id = None
                return SessionLineResult()
            self._run_with_selected_skill(
                req,
                sid2,
                source="reuse",
                selection_rationale="Follow-up; model skill selector skipped; same id as last skill run.",
            )
            return SessionLineResult()
        # explicit id
        sid = sub
        req = " ".join(toks[2:]).strip()
        if not sid or not req:
            sink_print_compat("Usage: /skill <skill> <request>")
            return SessionLineResult()
        if sid not in self.skills_map:
            sink_print_compat(
                f"/skill: unknown skill {sid!r}. "
                "Run /save if you changed skills_dir, or check your skills directory."
            )
            return SessionLineResult()
        self._run_with_selected_skill(req, sid, source="explicit", selection_rationale="Explicit skill id; model skill selector skipped.")
        return SessionLineResult()

    def _cmd_skill_backcompat(self, s: str) -> SessionLineResult:
        low = s.lower()
        if low.startswith("/use-skills"):
            try:
                toks = shlex.split(s)
            except ValueError as e:
                sink_print_compat(f"/use-skills: {e}")
                return SessionLineResult()
            if len(toks) < 2:
                sink_print_compat("Usage: /use-skills <user request>")
                return SessionLineResult()
            req = " ".join(toks[1:]).strip()
            if not req:
                sink_print_compat("Usage: /use-skills <user request>")
                return SessionLineResult()
            sid, why = self._ml_select_skill_id(
                req, self.skills_map, primary_profile=self.primary_profile, verbose=self.verbose
            )
            if not sid:
                sink_print_compat(f"/use-skills: no skill selected. {why}".strip())
                return SessionLineResult()
            self._run_with_selected_skill(req, sid, source="auto", selection_rationale=why)
            return SessionLineResult()
        if low.startswith("/use-skill"):
            try:
                toks = shlex.split(s)
            except ValueError as e:
                sink_print_compat(f"/use-skill: {e}")
                return SessionLineResult()
            if len(toks) < 3:
                sink_print_compat("Usage: /use-skill <skill> <user request>")
                return SessionLineResult()
            sid = toks[1].strip()
            req = " ".join(toks[2:]).strip()
            if not sid or not req:
                sink_print_compat("Usage: /use-skill <skill> <user request>")
                return SessionLineResult()
            if sid not in self.skills_map:
                sink_print_compat(
                    f"/use-skill: unknown skill {sid!r}. "
                    "Run /save if you changed skills_dir, or check your skills directory."
                )
                return SessionLineResult()
            self._run_with_selected_skill(req, sid, source="explicit", selection_rationale="Explicit skill id; model skill selector skipped.")
            return SessionLineResult()
        if low.startswith("/reuse-skill"):
            try:
                toks = shlex.split(s)
            except ValueError as e:
                sink_print_compat(f"/reuse-skill: {e}")
                return SessionLineResult()
            if len(toks) < 2:
                sink_print_compat("Usage: /reuse-skill <follow-up request (same skill as last /use-skills or /reuse-skill)>")
                return SessionLineResult()
            req = " ".join(toks[1:]).strip()
            if not req:
                sink_print_compat("Usage: /reuse-skill <follow-up request>")
                return SessionLineResult()
            if not self.last_reuse_skill_id:
                sink_print_compat(
                    "/reuse-skill: no stored skill. Run /use-skills <request> first, "
                    "or use a normal line for trigger-based skills."
                )
                return SessionLineResult()
            sid2 = self.last_reuse_skill_id
            if sid2 not in self.skills_map:
                sink_print_compat(
                    f"/reuse-skill: stored skill {sid2!r} is not in the current skill set. "
                    "Run /use-skills again (check skills_dir / /save)."
                )
                self.last_reuse_skill_id = None
                return SessionLineResult()
            self._run_with_selected_skill(req, sid2, source="reuse", selection_rationale="Follow-up; model skill selector skipped; same id as last skill run.")
            return SessionLineResult()
        sink_print_compat(f"Unknown command {s.split()[0]!r}. Try /help.")
        return SessionLineResult()

    def _context_load_path(self, path: str) -> SessionLineResult:
        path = os.path.expanduser((path or "").strip())
        if not path:
            sink_print_compat("/context load FILE (alias: /load_context FILE)")
            return SessionLineResult()
        try:
            loaded = self._load_context_messages(path)
        except (OSError, ValueError, json.JSONDecodeError) as e:
            sink_print_compat(f"Context load error: {e}")
            return SessionLineResult()
        from agentlib import prompts

        self.messages[:] = prompts.normalize_transcript_messages(loaded)
        sink_print_compat(f"Loaded {len(self.messages)} message(s) from {path!r}.")
        return SessionLineResult()

    def _context_snapshot_save_path(self, path: str) -> SessionLineResult:
        """Write the current transcript once; does not enable per-turn auto-save."""
        path = os.path.expanduser((path or "").strip())
        if not path:
            sink_print_compat("/context save FILE (alias: /save_context FILE)")
            return SessionLineResult()
        try:
            self._save_context_bundle(path, self.messages, "", None, False)
        except OSError as e:
            sink_print_compat(f"Context save error: {e}")
            return SessionLineResult()
        sink_print_compat(f"Wrote context snapshot to {path!r}.")
        return SessionLineResult()

    def _context_start_log_path(self, path: str) -> SessionLineResult:
        """Write the current transcript and append to this file after each normal REPL turn."""
        path = os.path.expanduser((path or "").strip())
        if not path:
            sink_print_compat("/context start_log FILE")
            return SessionLineResult()
        try:
            self._save_context_bundle(path, self.messages, "", None, False)
        except OSError as e:
            sink_print_compat(f"Context start_log error: {e}")
            return SessionLineResult()
        self.session_save_path = path
        sink_print_compat(f"Wrote session to {path!r}; further turns auto-save there.")
        return SessionLineResult()

    def _cmd_load_context(self, s: str) -> SessionLineResult:
        rest = s.split(None, 1)
        if len(rest) < 2:
            sink_print_compat("/context load FILE (alias: /load_context FILE)")
            return SessionLineResult()
        path = rest[1].strip()
        if not path:
            sink_print_compat("/context load FILE (alias: /load_context FILE)")
            return SessionLineResult()
        return self._context_load_path(path)

    def _cmd_save_context(self, s: str) -> SessionLineResult:
        rest = s.split(None, 1)
        if len(rest) < 2:
            sink_print_compat("/save_context FILE  (one snapshot; use /context start_log for auto-save)")
            return SessionLineResult()
        path = rest[1].strip()
        if not path:
            sink_print_compat("/save_context FILE  (one snapshot; use /context start_log for auto-save)")
            return SessionLineResult()
        return self._context_snapshot_save_path(path)

