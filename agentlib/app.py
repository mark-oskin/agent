from __future__ import annotations

"""
Application composition root.

`agent.py` should be a tiny shim. This module owns process-global wiring:
- settings + prefs + CLI overrides
- tool registry (core + plugins)
- ConversationTurnDeps construction/caching
- session construction + REPL/one-shot execution
"""

import warnings

# Silence urllib3's LibreSSL startup warning on macOS system Python builds.
# This warning is noisy and not actionable for this project.
warnings.filterwarnings(
    "ignore",
    message=r"urllib3 v2 only supports OpenSSL 1\.1\.1\+.*LibreSSL.*",
    category=Warning,
    module=r"urllib3(\..*)?",
)

import atexit
import datetime
import json
import os
import sys
import threading
import weakref
from dataclasses import dataclass, field, replace
from typing import AbstractSet, Callable, Optional

import requests

from agentlib import AgentSettings, agent_json, prefs, prompts, routing, routing_followups
from agentlib.coercion import coerce_verbose_level, scalar_to_int, scalar_to_str
from agentlib.context.compaction import maybe_compact_context_window, summarize_conversation_for_context
from agentlib.debug_llm_log import set_debug_llm_log_path
from agentlib.context.io import load_context_messages, save_context_bundle
from agentlib.deliverables import (
    answer_missing_written_body,
    deliverable_first_answer_followup,
    deliverable_followup_block,
    deliverable_skip_mandatory_web,
    user_wants_written_deliverable,
)
from agentlib.llm import streaming, usage as llm_usage
from agentlib.llm.token_estimate import CharsPerTokenEstimator
from agentlib.llm.discovery import fetch_ollama_local_model_names as fetch_ollama_local_model_names_impl
from agentlib.llm.discovery import fetch_ollama_model_show, ollama_context_info_from_show
from agentlib.llm.calls import (
    call_hosted_agent_chat,
    call_hosted_chat_plain,
    call_llm_json_content as call_llm_json_content_impl,
    call_ollama_chat as call_ollama_chat_impl,
    call_ollama_plaintext as call_ollama_plaintext_impl,
)
from agentlib.llm.profile import (
    LlmProfile,
    default_primary_llm_profile,
    effective_ollama_model_from_profile,
)
from agentlib.llm.second_opinion import (
    second_opinion_result_user_message,
    second_opinion_reviewer_messages,
)
from agentlib.prefs import bootstrap as prefs_bootstrap
from agentlib.repl.io import repl_buffered_line_max_bytes
from agentlib.repl.loop import run_interactive_repl_loop
from agentlib.repl.while_cmd import call_while_condition_judge, parse_while_repl_tokens
from agentlib.runtime import ConversationTurnDeps, run_agent_conversation_turn
from agentlib.sink import sink_emit
from agentlib.skills.loader import load_skills as load_skills_impl
from agentlib.skills.planner import skill_plan_steps as skill_plan_steps_impl
from agentlib.skills.selection import match_skill_detail, ml_select_skill_id as ml_select_skill_id_impl
from agentlib.tools import builtins as tool_builtins
from agentlib.tools.progress import tool_progress_message_with_settings
from agentlib.tools import turn_support
from agentlib.tools.registry import ToolRegistry
from agentlib.tools.routing import preferred_web_search_tool
from agentlib.tools.websearch import search_backend_banner_line, search_web_effective_max_results

# MCP locks live at module level, not on AgentApp (tests deepcopy the app; locks cannot be copied).
# _MCP_LOCK serializes connect/swap/teardown; _MCP_TICKET_LOCK guards the resync ticket counter
# and is never held across a (slow) server handshake.
_MCP_LOCK = threading.RLock()
_MCP_TICKET_LOCK = threading.Lock()


def _enter_sandbox_if_wanted(argv: list, *, real_cli: bool, history_path: str = "") -> list:
    """Handle ``--sandbox`` / ``--no-sandbox`` / ``--sandbox-allow``; returns the other arguments.

    When the sandbox is wanted and this is the real command line, the program starts itself
    again inside it and this call does not return.
    """
    from agentlib import prefs as _prefs
    from agentlib import sandbox

    rest, choice, extra = sandbox.pop_flags(list(argv))
    setting_on, saved_extra = False, []
    try:
        group = (_prefs.load_agent_prefs() or {}).get("agent") or {}
        setting_on = bool(group.get("sandbox"))
        saved_extra = [str(p) for p in (group.get("sandbox_write_paths") or [])]
    except Exception:
        pass
    message = sandbox.enter_if_wanted(
        choice,
        setting_on=setting_on,
        program_argv=[sys.executable, *sys.argv],
        prefs_path=_prefs.agent_prefs_path(),
        extra=saved_extra + extra,
        history_path=history_path,
        may_exec=real_cli,
    )
    if message:
        print(message, file=sys.stderr)
    return rest


def _repl_prompt(session) -> str:
    """``> ``, or ``[host] > `` while the session's shell is on another computer."""
    try:
        host = session.shells.remote_host() if session._shells_in_use() else ""
    except Exception:
        host = ""
    return f"[{host}] > " if host else "> "


@dataclass
class AgentApp:
    settings: AgentSettings
    registry: ToolRegistry
    project_dir: str

    _cached_turn_deps: Optional[ConversationTurnDeps] = None
    _repl_readline_installed: bool = False
    _last_ollama_usage: Optional[dict] = None
    _chars_per_token_estimator: CharsPerTokenEstimator = field(default_factory=CharsPerTokenEstimator)
    _mcp_cluster: Optional[object] = field(default=None, repr=False)
    _mcp_resync_ticket: int = field(default=0, repr=False, init=False)
    # Fingerprint of the MCP prefs the live cluster was built from (None = never synced).
    _mcp_synced_key: Optional[str] = field(default=None, repr=False, init=False)
    _mcp_atexit_registered: bool = field(default=False, repr=False, init=False)
    # Host UI hook for "[mcp] …" status lines (see set_mcp_notifier); None = print to stderr.
    _mcp_notify: Optional[Callable[[str], None]] = field(default=None, repr=False, init=False)
    # weakref.ref to every AgentSession built by build_session (MCP tool reconciliation).
    _session_refs: list = field(default_factory=list, repr=False, init=False)

    # --- directories / defaults ---

    def default_skills_dir(self) -> str:
        return os.path.join(self.project_dir, "skills")

    def default_tools_dir(self) -> str:
        return os.path.join(self.project_dir, "tools")

    def resolved_skills_dir(self, prefs_obj: Optional[dict] = None) -> str:
        if prefs_obj and isinstance(prefs_obj, dict) and (prefs_obj.get("skills_dir") or "").strip():
            return os.path.abspath(os.path.expanduser(str(prefs_obj["skills_dir"]).strip()))
        p = self.settings.get_str(("agent", "skills_dir"), "")
        if p.strip():
            return os.path.abspath(os.path.expanduser(p.strip()))
        return self.default_skills_dir()

    def load_skills(self, prefs_obj: Optional[dict] = None) -> dict:
        """The shipped skills plus the user's own (``skills_dir``)."""
        return load_skills_impl(self.default_skills_dir(), self.resolved_skills_dir(prefs_obj))

    def skill_prompt(self, skills_map: dict, name: Optional[str]) -> Optional[str]:
        """Prompt text of the skill ``name``; ``None`` when there is no such skill."""
        rec = skills_map.get((name or "").strip()) if isinstance(skills_map, dict) else None
        text = (rec.get("prompt") or "").strip() if isinstance(rec, dict) else ""
        return text or None

    def resolved_tools_dir(self, prefs_obj: Optional[dict] = None) -> str:
        if prefs_obj and isinstance(prefs_obj, dict) and (prefs_obj.get("tools_dir") or "").strip():
            return os.path.abspath(os.path.expanduser(str(prefs_obj["tools_dir"]).strip()))
        p = self.settings.get_str(("agent", "tools_dir"), "")
        if p.strip():
            return os.path.abspath(os.path.expanduser(p.strip()))
        return self.default_tools_dir()

    # --- settings helpers ---

    def settings_get_str(self, path: tuple[str, str], default: str = "") -> str:
        return self.settings.get_str(path, default=default)

    def settings_get_bool(self, path: tuple[str, str], default: bool = False) -> bool:
        return self.settings.get_bool(path, default=default)

    def settings_get_int(self, path: tuple[str, str], default: int = 0) -> int:
        return self.settings.get_int(path, default=default)

    def agent_loop_budget(self) -> tuple[int, int, int, int]:
        """
        Per-turn agent loop limits from settings:
        (max_agent_steps, max_agent_steps_web, max_tool_calls_web, max_fetch_page_web).
        Each value is at least 1.
        """
        return (
            max(1, self.settings_get_int(("agent", "max_agent_steps"), 30)),
            max(1, self.settings_get_int(("agent", "max_agent_steps_web"), 15)),
            max(1, self.settings_get_int(("agent", "max_tool_calls_web"), 15)),
            max(1, self.settings_get_int(("agent", "max_fetch_page_web"), 15)),
        )

    def settings_set(self, path: tuple[str, str], value) -> None:
        self.settings.set(path, value)

    # --- LLM profile + request helpers ---

    def ollama_base_url(self) -> str:
        return self.settings_get_str(("ollama", "host"), "http://localhost:11434").rstrip("/")

    def ollama_model(self) -> str:
        return self.settings_get_str(("ollama", "model"), "qwen3.6:latest")

    # --- context window ---

    #: Window assumed (and requested) when the model's limit cannot be read.
    FALLBACK_CONTEXT_TOKENS = 8192

    def detect_ollama_model_context(self, model: str) -> tuple[int, int]:
        """``(model_max_context, modelfile_num_ctx)`` from Ollama ``/api/show``; 0 = unknown.

        Cached per host+model, including failures, so a turn never waits on it twice.
        """
        cache = self.__dict__.setdefault("_ollama_context_cache", {})
        key = (self.ollama_base_url(), (model or "").strip())
        if key not in cache:
            try:
                show = fetch_ollama_model_show(key[0], key[1], http_post=requests.post, timeout=5)
                cache[key] = ollama_context_info_from_show(show)
            except Exception:
                cache[key] = (0, 0)
        return cache[key]

    def context_window(self, profile=None, *, ollama_model: Optional[str] = None) -> tuple[int, Optional[int]]:
        """``(context_tokens, num_ctx_to_send)`` for a backend/model.

        ``context_tokens`` drives compaction and the tool-output budget. ``num_ctx_to_send`` is
        what local Ollama calls put in ``options.num_ctx`` so the real window matches it
        (None when the user or the Modelfile already fixes it, and for hosted backends).

        Order: ``agent.context_tokens``; hosted → ``agent.hosted_context_tokens``; then for
        Ollama: ``num_ctx`` in the profile's request options, ``agent.ollama_context_tokens``,
        the Modelfile's ``num_ctx``, and finally the model's own limit, whatever its size
        (memory use grows with the window; ``agent.ollama_context_tokens`` asks for less).
        """
        explicit = self.settings_get_int(("agent", "context_tokens"), 0)
        if profile is not None and getattr(profile, "backend", "") == "hosted":
            # What the user set, limited to what the server says the model has; else the
            # model's own size as the server reports it (omlx, vLLM, llama.cpp); else 131072.
            from agentlib.llm import openai_compat

            model = str(getattr(profile, "model", "") or "")
            model_max = openai_compat.model_context(
                str(getattr(profile, "base_url", "") or ""), str(getattr(profile, "api_key", "") or ""), model
            )
            if explicit > 0:
                return self._within_model_limit(explicit, model_max, model, "context_tokens"), None
            configured = self.settings_get_int(("agent", "hosted_context_tokens"), 0)
            if configured > 0:
                return self._within_model_limit(configured, model_max, model, "hosted_context_tokens"), None
            return (model_max or 131072), None
        ro = getattr(profile, "request_options", None) or {}
        try:
            ro_ctx = int(ro.get("num_ctx") or 0)
        except (TypeError, ValueError, AttributeError):
            ro_ctx = 0
        model = (ollama_model or "").strip() or effective_ollama_model_from_profile(profile, self.ollama_model())
        model_max, modelfile = self.detect_ollama_model_context(model)
        if ro_ctx > 0:
            return self._within_model_limit(ro_ctx, model_max, model, "options.num_ctx"), None
        if explicit > 0:
            n = self._within_model_limit(explicit, model_max, model, "context_tokens")
            return n, n
        configured = self.settings_get_int(("agent", "ollama_context_tokens"), 0)
        if configured > 0:
            n = self._within_model_limit(configured, model_max, model, "ollama_context_tokens")
            return n, n
        if modelfile > 0:
            return modelfile, None
        if model_max > 0:
            return model_max, model_max
        return self.FALLBACK_CONTEXT_TOKENS, self.FALLBACK_CONTEXT_TOKENS

    @staticmethod
    def _profile_in_use():
        """The model profile of the session running on this thread, if there is one. A tool
        is sized for the model that will read its result, which is that session's."""
        from agentlib.session_context import current_session

        return getattr(current_session(), "primary_profile", None)

    def tool_output_budget(self, profile=None) -> int:
        """Most characters of one tool result to give the model: about a quarter of its window."""
        tokens, _ = self.context_window(profile)
        cap = max(1000, self.settings_get_int(("ollama", "tool_output_max"), 100000))
        return max(2000, min(cap, int(tokens)))

    def repl_completion_ollama_models(self) -> tuple[str, ...]:
        """Local Ollama model tags probed once at startup for REPL tab completion."""
        cached = getattr(self, "_repl_ollama_models_cache", None)
        if cached is not None:
            return cached
        from agentlib.repl.ollama_models import probe_ollama_model_names

        names = probe_ollama_model_names(self.ollama_base_url(), http_get=requests.get)
        self._repl_ollama_models_cache = names
        return names

    def ollama_second_opinion_model(self) -> str:
        return self.settings_get_str(("ollama", "reviewer_model"), "llama3.2:latest").strip()

    def openai_api_key(self) -> str:
        return self.settings_get_str(("openai", "api_key"), "")

    def openai_base_url(self) -> str:
        return self.settings_get_str(("openai", "base_url"), "https://api.openai.com/v1").rstrip("/")

    def openai_cloud_model(self) -> str:
        return self.settings_get_str(
            ("openai", "cloud_model"),
            self.settings_get_str(("openai", "model"), "gpt-4o-mini"),
        ).strip()

    def ollama_request_think_value(self) -> object:
        """
        The Ollama request ``think`` value for the ``thinking`` setting:
        ``off`` -> False, ``low``/``medium``/``high`` -> that level, ``on`` -> True
        (gpt-oss models only take levels, so ``on`` means "medium" for them).
        """
        raw = self.settings.get(("agent", "thinking"))
        if isinstance(raw, bool):  # a hand-edited prefs file may hold true/false
            raw = "on" if raw else "off"
        mode = str(raw or "off").strip().lower()
        if mode in ("low", "medium", "high"):
            return mode
        if mode != "on":
            return False
        m = self.settings_get_str(("ollama", "model"), "")
        if m.strip().lower().startswith("gpt-oss:"):
            return "medium"
        return True

    def web_verification_enabled(self) -> bool:
        """``agent.web_verification``: router calls and must-verify-on-the-web answer gates."""
        return bool(self.settings_get_bool(("agent", "web_verification"), False))

    def ollama_tool_call_mode(self) -> str:
        from agentlib.llm.calls import DEFAULT_TOOL_CALL_MODE, normalize_tool_call_mode

        return normalize_tool_call_mode(
            self.settings_get_str(("agent", "tool_call_mode"), DEFAULT_TOOL_CALL_MODE)
        )

    def apply_cli_primary_model(self, name: str, profile: LlmProfile) -> LlmProfile:
        s = (name or "").strip()
        if not s:
            return profile
        if profile.backend == "hosted":
            return replace(profile, model=s)
        self.settings_set(("ollama", "model"), s)
        return profile

    # --- prefs ---

    def load_prefs(self) -> Optional[dict]:
        return prefs.load_agent_prefs()

    def apply_prefs(self, prefs_obj: Optional[dict]) -> None:
        if not isinstance(prefs_obj, dict):
            return
        unknown = prefs.apply_prefs_to_settings(self.settings, prefs_obj)
        warned = self.__dict__.setdefault("_warned_unknown_prefs", set())
        new = [name for name in unknown if name not in warned]
        if new:
            # Say so rather than drop them silently: a renamed setting would otherwise just
            # stop working with no sign of why.
            warned.update(new)
            sink_emit(
                {
                    "type": "warning",
                    "text": f"{prefs.agent_prefs_path()}: ignoring settings this version does not "
                    f"have: {', '.join(new)}. /show all lists the current names.",
                }
            )

    def session_defaults_from_prefs(self, prefs_obj: Optional[dict]) -> dict:
        return prefs_bootstrap.session_defaults_from_prefs(
            prefs_obj,
            migrate_prefs=lambda p: self.apply_prefs(p),
            settings=self.settings,
            core_tools=self.registry.core_tools,
            plugin_toolsets=self.registry.plugin_toolsets,
            normalize_tool_name=self.registry.normalize_tool_name,
            load_skills=self.load_skills,
            resolved_skills_dir=self.resolved_skills_dir,
            resolved_tools_dir=self.resolved_tools_dir,
            load_plugin_toolsets=lambda tools_dir=None: self.registry.load_plugin_toolsets(tools_dir),
            register_tool_aliases=self.registry.register_aliases,
        )

    # --- MCP lifecycle ---
    #
    # One shared ``McpCluster`` per app. Every (re)connect goes through ``_mcp_apply``:
    # build the new cluster first, swap it in, then close the old one, all under
    # ``_MCP_LOCK``. Entry points differ only in *when* they run it:
    #   ensure_mcp()           blocking, no-op when prefs match the live cluster (startup, new sessions)
    #   sync_mcp()             blocking, always reconnects
    #   schedule_mcp_resync()  background thread, always reconnects (REPL ``/mcp …``)

    def _mcp_config_key(self) -> str:
        """Fingerprint of the prefs that determine MCP connections."""
        enabled = bool(self.settings_get_bool(("agent", "mcp_enabled"), False))
        servers = self.settings.get(("agent", "mcp_servers")) if enabled else None
        return json.dumps([enabled, servers], sort_keys=True, default=str)

    def _mcp_next_ticket(self) -> int:
        with _MCP_TICKET_LOCK:
            self._mcp_resync_ticket += 1
            return self._mcp_resync_ticket

    def set_mcp_notifier(self, notify: Optional[Callable[[str], None]]) -> None:
        """Route ``[mcp] …`` status lines to ``notify(text)`` instead of stderr.

        Reconnects run on a background thread, so full-screen hosts (``agent_tui``) must
        install a notifier rather than let them print over the UI. ``notify`` may be called
        from any thread. Pass ``None`` to restore stderr.
        """
        self._mcp_notify = notify

    def _mcp_report(self, msg: str) -> None:
        text = f"[mcp] {msg}"
        notify = self._mcp_notify
        if notify is not None:
            try:
                notify(text)
                return
            except Exception:
                pass
        print(text, file=sys.stderr, flush=True)

    def _live_sessions(self) -> list:
        live = [(r, r()) for r in self._session_refs]
        self._session_refs = [r for r, sess in live if sess is not None]
        return [sess for _r, sess in live if sess is not None]

    def _mcp_reconcile_sessions(self, before: AbstractSet[str], after: AbstractSet[str]) -> None:
        """After a (re)connect, drop vanished ``mcp_*`` ids from every session and seed new ones."""
        removed = frozenset(before) - frozenset(after)
        added = frozenset(after) - frozenset(before)
        if not removed and not added:
            return
        for sess in self._live_sessions():
            try:
                sess.mcp_reconcile_tools(removed=removed, added=added)
            except Exception:
                pass

    def _mcp_apply(self, ticket: int, *, announce: bool = False) -> bool:
        """Connect per current prefs and swap the live cluster. Returns True when MCP is enabled.

        A newer ticket supersedes this one (rapid ``/mcp`` edits coalesce to the latest).
        """
        from agentlib.mcp.cluster import McpCluster
        from agentlib.tools import mcp_registry

        with _MCP_LOCK:
            if ticket != self._mcp_resync_ticket:
                return bool(self._mcp_cluster is not None)
            key = self._mcp_config_key()
            enabled = bool(self.settings_get_bool(("agent", "mcp_enabled"), False))
            cluster = None
            if enabled:
                try:
                    cluster = McpCluster.build_from_settings(self.settings)
                except Exception as e:
                    self._mcp_report(f"MCP sync failed: {type(e).__name__}: {e}")
                    return True
                if ticket != self._mcp_resync_ticket:
                    cluster.disconnect_all()
                    return True

            prev = self._mcp_cluster
            ids_before = mcp_registry.all_ids()
            self._mcp_cluster = cluster
            self._mcp_synced_key = key
            self._cached_turn_deps = None
            mcp_registry.install(cluster, prefs_enabled=enabled)
            self._mcp_reconcile_sessions(ids_before, mcp_registry.all_ids())
            if prev is not None:
                try:
                    prev.disconnect_all()
                except Exception:
                    pass
            if cluster is not None and not self._mcp_atexit_registered:
                # Stop stdio MCP subprocesses when the interpreter exits.
                atexit.register(self.shutdown_mcp)
                self._mcp_atexit_registered = True

            if cluster is None:
                if announce:
                    self._mcp_report("MCP disabled; server connections cleared.")
                return False
            for err in cluster.connect_errors:
                self._mcp_report(err)
            if announce:
                if cluster.connect_errors:
                    self._mcp_report("Background reconnect finished (some servers failed; try `/mcp status`).")
                else:
                    self._mcp_report(
                        f"Background reconnect complete. {len(mcp_registry.all_ids())} MCP tool(s) available."
                    )
            return True

    def ensure_mcp(self) -> bool:
        """Connect MCP servers if prefs changed since the last sync; otherwise do nothing.

        Safe to call for every new session (TUI lanes, ``/fork``): it never restarts
        servers that are already running with the current configuration. Waits for an
        in-flight background resync. Returns False when ``agent.mcp_enabled`` is false.
        """
        with _MCP_LOCK:
            if self._mcp_synced_key == self._mcp_config_key():
                return bool(self.settings_get_bool(("agent", "mcp_enabled"), False))
            return self._mcp_apply(self._mcp_next_ticket())

    def sync_mcp(self) -> bool:
        """Reconnect MCP servers from prefs now (blocking), even if nothing changed.

        Returns False when ``agent.mcp_enabled`` is false (no subprocesses started).
        """
        return self._mcp_apply(self._mcp_next_ticket())

    def schedule_mcp_resync(self) -> None:
        """Reconnect MCP servers on a background thread (REPL-friendly).

        Existing MCP tools stay available while a slow server handshakes; results are
        reported on stderr as ``[mcp] …`` lines.
        """
        ticket = self._mcp_next_ticket()
        threading.Thread(
            target=lambda: self._mcp_apply(ticket, announce=True), daemon=True, name="mcp-resync"
        ).start()

    def shutdown_mcp(self) -> None:
        """Close all MCP connections (stdio subprocesses included) and clear discovered tools."""
        from agentlib.tools import mcp_registry

        self._mcp_next_ticket()  # supersede any pending background resync
        with _MCP_LOCK:
            prev = self._mcp_cluster
            self._mcp_cluster = None
            self._mcp_synced_key = None
            self._cached_turn_deps = None
            if prev is not None:
                ids_before = mcp_registry.all_ids()
                mcp_registry.install(None, prefs_enabled=False)
                self._mcp_reconcile_sessions(ids_before, frozenset())
                try:
                    prev.disconnect_all()
                except Exception:
                    pass

    def call_mcp_tool(self, tool_id: str, params: dict) -> str:
        cluster = self._mcp_cluster
        if cluster is None:
            return "MCP error: not initialized (enable agent.mcp_enabled and configure agent.mcp_servers)."
        return cluster.invoke_composite(tool_id, params)

    # --- JSON parsing helpers for skills ---

    @staticmethod
    def parse_json_with_skill_id(raw: str) -> dict:
        o = agent_json.try_json_loads_object(raw)
        if isinstance(o, dict) and "skill_id" in o:
            return o
        for span in agent_json.iter_balanced_brace_objects(raw or ""):
            o2 = agent_json.try_json_loads_object(span)
            if isinstance(o2, dict) and "skill_id" in o2:
                return o2
        return {}

    @staticmethod
    def parse_workflow_plan_dict(raw: str) -> Optional[dict]:
        def is_plan(o) -> bool:
            if not isinstance(o, dict):
                return False
            st = o.get("steps")
            if not isinstance(st, list) or len(st) < 1:
                return False
            for item in st:
                if not isinstance(item, dict):
                    return False
                if not (item.get("title") or "").strip():
                    return False
            return True

        o = agent_json.try_json_loads_object(raw)
        if is_plan(o):
            return o
        for span in agent_json.iter_balanced_brace_objects(raw or ""):
            o2 = agent_json.try_json_loads_object(span)
            if is_plan(o2):
                return o2
        return None

    # --- progress ---

    def agent_progress_enabled(self) -> bool:
        if self.settings_get_bool(("agent", "quiet"), False):
            return False
        return self.settings_get_bool(("agent", "progress"), True)

    def agent_progress(self, msg: str) -> None:
        if not self.agent_progress_enabled() or not (msg or "").strip():
            return
        sink_emit({"type": "progress", "text": f"→ {msg.strip()}"})

    def _set_last_ollama_usage(self, usage: Optional[dict]) -> None:
        self._last_ollama_usage = usage

    def _within_model_limit(self, asked: int, model_max: int, model: str, setting: str) -> int:
        """``asked`` tokens, or the model's own limit when it has less.

        A window larger than the model has does nothing useful: Ollama gives the model's limit
        anyway, and an agent that believes otherwise summarises too late and gets cut-off replies.
        """
        if model_max <= 0 or asked <= model_max:
            return asked
        warned = self.__dict__.setdefault("_context_clamp_warned", set())
        if (model, setting, asked) not in warned:
            warned.add((model, setting, asked))
            sink_emit(
                {
                    "type": "warning",
                    "text": f"{setting} is {asked}, but {model} has a context window of {model_max}; "
                    f"using {model_max}. (/reset {setting} uses each model's own size.)",
                }
            )
        return model_max

    def _note_conversation_usage(self, usage: Optional[dict], profile) -> None:
        """Usage of a conversation request (not a summary or routing call): also remembered on
        the session it belongs to, as how full its context window is."""
        self._last_ollama_usage = usage
        if not isinstance(usage, dict) or not isinstance(usage.get("prompt_eval_count"), int):
            return
        from agentlib.session_context import current_session

        sess = current_session()
        if sess is None:
            return
        try:
            sess._context_usage_note = {
                "used": int(usage["prompt_eval_count"]) + int(usage.get("eval_count") or 0),
                "window": int(self.context_window(profile)[0]),
                "messages": None,  # set when the line ends (AgentSession.execute_line)
            }
        except Exception:
            pass

    def context_window_if_known(self, profile=None) -> Optional[int]:
        """The context window when it can be told without asking Ollama (safe on a UI thread)."""
        hosted = profile is not None and getattr(profile, "backend", "") == "hosted"
        if hosted:
            from agentlib.llm import openai_compat

            if not openai_compat.context_is_cached(str(getattr(profile, "base_url", "") or "")):
                for n in (
                    self.settings_get_int(("agent", "context_tokens"), 0),
                    self.settings_get_int(("agent", "hosted_context_tokens"), 0),
                ):
                    if n > 0:
                        return n
                return None
        if not hosted:
            model = effective_ollama_model_from_profile(profile, self.ollama_model())
            key = (self.ollama_base_url(), (model or "").strip())
            if key not in self.__dict__.get("_ollama_context_cache", {}):
                # The model's limit is not known yet: a size the user set is the best answer.
                ro = getattr(profile, "request_options", None) or {}
                for n in (
                    ro.get("num_ctx"),
                    self.settings_get_int(("agent", "context_tokens"), 0),
                    self.settings_get_int(("agent", "ollama_context_tokens"), 0),
                ):
                    try:
                        if int(n or 0) > 0:
                            return int(n)
                    except (TypeError, ValueError):
                        pass
                return None
        return int(self.context_window(profile)[0])

    # --- LLM calls (overridable in tests by monkeypatching these methods) ---

    def _stream_user_visible_enabled(self) -> bool:
        return bool(self.settings_get_bool(("agent", "streaming"), True))

    def merge_stream_message_chunks(self, lines_iter, *, stream_chunks: bool = False):
        return streaming.merge_stream_message_chunks(
            lines_iter,
            stream_chunks=stream_chunks,
            stream_user_visible=self._stream_user_visible_enabled() and not stream_chunks,
            show_thinking_enabled=lambda: bool(
                self.settings_get_bool(("agent", "show_thinking"), True)
            ),
            ollama_usage_from_chat_response_fn=streaming.ollama_usage_from_chat_response,
            chars_per_token_estimator=self._chars_per_token_estimator,
        )

    def merge_hosted_stream_chunks(self, sse_iter, *, stream_chunks: bool = False):
        return streaming.merge_hosted_stream_chunks(
            sse_iter,
            stream_chunks=stream_chunks,
            stream_user_visible=self._stream_user_visible_enabled() and not stream_chunks,
            show_thinking_enabled=lambda: bool(
                self.settings_get_bool(("agent", "show_thinking"), True)
            ),
            chars_per_token_estimator=self._chars_per_token_estimator,
        )

    def call_ollama_chat(
        self,
        messages: list,
        primary_profile=None,
        enabled_tools=None,
        *,
        verbose: int = 0,
        for_agent_turn: bool = True,
        include_second_opinion: bool = False,
    ) -> str:
        prof = primary_profile or default_primary_llm_profile()
        om = effective_ollama_model_from_profile(prof, self.ollama_model())
        return call_ollama_chat_impl(
            messages,
            primary_profile=prof,
            enabled_tools=enabled_tools,
            verbose=verbose,
            ollama_base_url=self.ollama_base_url(),
            ollama_model=om,
            ollama_think_value=self.ollama_request_think_value(),
            ollama_debug=bool(self.settings_get_bool(("ollama", "debug"), False)),
            merge_stream_message_chunks=self.merge_stream_message_chunks,
            ollama_usage_from_chat_response=streaming.ollama_usage_from_chat_response,
            message_to_agent_json_text=lambda msg, enabled_tools=None: agent_json.message_to_agent_json_text(
                msg, enabled_tools, self.agent_json_deps()
            ),
            verbose_emit_final_agent_readable=lambda _txt: None,
            format_ollama_usage_line=llm_usage.format_ollama_usage_line,
            set_last_ollama_usage=lambda usage, _p=prof: self._note_conversation_usage(usage, _p),
            call_hosted_agent_chat_impl=call_hosted_agent_chat,
            merge_hosted_stream_chunks=self.merge_hosted_stream_chunks,
            ollama_tool_call_mode=self.ollama_tool_call_mode(),
            for_agent_turn=for_agent_turn,
            include_second_opinion=include_second_opinion,
            num_ctx=self.context_window(prof)[1],
            hosted_api=self.settings_get_str(("agent", "hosted_api"), "chat"),
            return_reasoning=self.settings_get_bool(("agent", "return_reasoning"), True),
        )

    def call_ollama_plaintext(self, messages: list, model: str) -> str:
        return call_ollama_plaintext_impl(
            base_url=self.ollama_base_url(),
            messages=messages,
            model=model,
            think_value=self.ollama_request_think_value(),
            merge_stream_message_chunks=self.merge_stream_message_chunks,
            num_ctx=self.context_window(None, ollama_model=model)[1],
        )

    def call_hosted_chat_plain(self, messages: list, profile: LlmProfile) -> str:
        return call_hosted_chat_plain(
            messages,
            base_url=profile.base_url,
            model=profile.model,
            api_key=profile.api_key,
        )

    def call_openai_chat_plain(self, messages: list) -> str:
        prof = LlmProfile(
            backend="hosted",
            base_url=self.openai_base_url(),
            model=self.openai_cloud_model(),
            api_key=self.openai_api_key(),
        )
        return self.call_hosted_chat_plain(messages, prof)

    def call_llm_json_content(self, messages: list, primary_profile=None, *, verbose: int = 0) -> str:
        prof = primary_profile or default_primary_llm_profile()
        return call_llm_json_content_impl(
            messages,
            primary_profile=prof,
            verbose=verbose,
            ollama_base_url=self.ollama_base_url(),
            ollama_model=self.ollama_model(),
            merge_stream_message_chunks=self.merge_stream_message_chunks,
            ollama_usage_from_chat_response=streaming.ollama_usage_from_chat_response,
            set_last_ollama_usage=self._set_last_ollama_usage,
            num_ctx=self.context_window(prof, ollama_model=self.ollama_model())[1],
        )

    # --- tool/router helpers (overridable in tests) ---

    def route_requires_websearch(
        self,
        user_query: str,
        today_str: str,
        primary_profile,
        enabled_tools: Optional[AbstractSet[str]],
        transcript_messages: Optional[list],
    ) -> Optional[str]:
        return routing.route_requires_websearch(
            user_query,
            today_str,
            primary_profile,
            enabled_tools,
            transcript_messages,
            coerce_enabled_tools=self.registry.coerce_enabled_tools,
            call_ollama_chat=lambda msgs, prof, tools: self.call_ollama_chat(
                msgs, prof, tools, verbose=0, for_agent_turn=False
            ),
            parse_agent_json=lambda txt: agent_json.parse_agent_json(txt, self.agent_json_deps()),
            scalar_to_str=scalar_to_str,
            router_transcript_max_messages=self.settings_get_int(("agent", "router_transcript_max_messages"), 80),
        )

    def route_requires_websearch_after_answer(
        self,
        user_query: str,
        today_str: str,
        proposed_answer: str,
        primary_profile,
        enabled_tools: Optional[AbstractSet[str]],
        transcript_messages: Optional[list],
    ) -> Optional[str]:
        return routing.route_requires_websearch_after_answer(
            user_query,
            today_str,
            proposed_answer,
            primary_profile,
            enabled_tools,
            transcript_messages,
            coerce_enabled_tools=self.registry.coerce_enabled_tools,
            call_ollama_chat=lambda msgs, prof, tools: self.call_ollama_chat(
                msgs, prof, tools, verbose=0, for_agent_turn=False
            ),
            parse_agent_json=lambda txt: agent_json.parse_agent_json(txt, self.agent_json_deps()),
            scalar_to_str=scalar_to_str,
            router_transcript_max_messages=self.settings_get_int(("agent", "router_transcript_max_messages"), 80),
        )

    # --- agent_json deps ---

    def agent_json_deps(self) -> agent_json.AgentJsonDeps:
        return agent_json.AgentJsonDeps(
            all_known_tools=self.registry.all_known_tools,
            coerce_enabled_tools=self.registry.coerce_enabled_tools,
            merge_tool_param_aliases=turn_support.merge_tool_param_aliases,
        )

    # --- skill wrappers ---

    def print_skill_usage_verbose(
        self,
        verbose: int,
        *,
        source: str,
        skill_id: Optional[str],
        base_tools: AbstractSet[str],
        effective_tools: AbstractSet[str],
        detail: Optional[str] = None,
    ) -> None:
        if verbose < 1:
            return
        sk = skill_id if skill_id else "(none)"
        et = sorted(effective_tools)
        bt = sorted(base_tools)
        if set(bt) != set(et):
            sink_emit({"type": "output", "text": f"[*] [skills:{source}] id={sk!r} tools={et} (narrowed from session {bt})"})
        else:
            sink_emit({"type": "output", "text": f"[*] [skills:{source}] id={sk!r} tools={et}"})
        if detail:
            sink_emit({"type": "output", "text": f"[*] [skills:{source}] {detail}"})

    def effective_enabled_tools_for_skill(
        self, base_enabled: AbstractSet[str], skills_map: dict, skill_id: Optional[str]
    ) -> AbstractSet[str]:
        if not skill_id or not isinstance(skills_map, dict):
            return base_enabled
        rec = skills_map.get(skill_id)
        if not isinstance(rec, dict):
            return base_enabled
        raw = rec.get("tools")
        if not isinstance(raw, list) or not raw:
            return base_enabled
        wanted = {
            str(t).strip()
            for t in raw
            if isinstance(t, str) and t.strip() in self.registry.all_known_tools()
        }
        if not wanted:
            return base_enabled
        narrowed = wanted & set(base_enabled)
        return frozenset(narrowed) if narrowed else base_enabled

    def ml_select_skill_id(self, user_request: str, skills_map: dict, *, primary_profile, verbose: int):
        return ml_select_skill_id_impl(
            user_request,
            skills_map,
            primary_profile=primary_profile,
            verbose=verbose,
            call_llm_json_content=lambda msgs, prof, verbose=0: self.call_llm_json_content(
                msgs, prof, verbose=verbose
            ),
            agent_progress=self.agent_progress,
            try_json_loads_object=agent_json.try_json_loads_object,
            parse_json_with_skill_id=self.parse_json_with_skill_id,
        )

    def skill_plan_steps(
        self,
        *,
        user_request: str,
        today_str: str,
        skill_id: str,
        skills_map: dict,
        primary_profile,
        verbose: int,
        enabled_tools: Optional[AbstractSet[str]] = None,
        _enabled_tools: Optional[AbstractSet[str]] = None,
        system_prompt_override: Optional[str] = None,
        _system_prompt_override: Optional[str] = None,
    ):
        et = enabled_tools if enabled_tools is not None else _enabled_tools
        spo = system_prompt_override if system_prompt_override is not None else _system_prompt_override
        return skill_plan_steps_impl(
            user_request=user_request,
            today_str=today_str,
            skill_id=skill_id,
            skills_map=skills_map,
            primary_profile=primary_profile,
            enabled_tools=et if et is not None else frozenset(),
            verbose=verbose,
            system_prompt_override=spo,
            agent_progress=self.agent_progress,
            call_llm_json_content=lambda msgs, prof, verbose=0: self.call_llm_json_content(
                msgs, prof, verbose=verbose
            ),
            try_json_loads_object=agent_json.try_json_loads_object,
            parse_workflow_plan_dict=self.parse_workflow_plan_dict,
            scalar_to_int=scalar_to_int,
            scalar_to_str=scalar_to_str,
        )

    # --- ConversationTurnDeps ---

    def conversation_turn_deps(
        self,
        *,
        agent_progress: Optional[Callable[[str], None]] = None,
    ) -> ConversationTurnDeps:
        if agent_progress is None and self._cached_turn_deps is not None:
            return self._cached_turn_deps
        from agentlib.tools import browser_config

        browser_config.set_provider(
            lambda: {
                "engine": self.settings.get_str(("agent", "browser_engine"), "chromium"),
                "headless": self.settings.get_bool(("agent", "browser_headless"), True),
                "executable": self.settings.get_str(("agent", "browser_executable"), ""),
                "profile_dir": self.settings.get_str(("agent", "browser_profile_dir"), ""),
            }
        )

        def _maybe_compact(
            messages: list,
            *,
            user_query: str,
            primary_profile,
            verbose: int,
            overhead_tokens: int = 0,
            force: bool = False,
        ) -> list:
            context_cfg = {
                "enabled": self.settings_get_bool(("agent", "context_manager"), True),
                # The window the model really has (or agent.context_tokens when set).
                "tokens": self.context_window(primary_profile)[0],
                "trigger_frac": self.settings.get_float(("agent", "context_trigger"), 0.75),
                "target_frac": self.settings.get_float(("agent", "context_target"), 0.55),
                "keep_tail_messages": self.settings_get_int(("agent", "context_keep_tail"), 12),
            }
            return maybe_compact_context_window(
                messages,
                user_query=user_query,
                primary_profile=primary_profile,
                verbose=verbose,
                context_cfg=context_cfg,
                settings_get_bool=self.settings_get_bool,
                settings_get_int=self.settings_get_int,
                call_hosted_chat_plain=self.call_hosted_chat_plain,
                call_ollama_plaintext=lambda msgs, model: self.call_ollama_plaintext(msgs, model),
                ollama_model=self.ollama_model(),
                chars_per_token_estimator=self._chars_per_token_estimator,
                overhead_tokens=overhead_tokens,
                force=force,
            )

        deps = ConversationTurnDeps(
            coerce_enabled_tools=self.registry.coerce_enabled_tools,
            maybe_compact_context_window=_maybe_compact,
            call_ollama_chat=lambda msgs, prof, tools, verbose=0, **kwargs: self.call_ollama_chat(
                msgs, prof, tools, verbose=verbose, **kwargs
            ),
            parse_agent_json=lambda t: agent_json.parse_agent_json(t, self.agent_json_deps()),
            deliverable_followup_block=lambda p, native=False: deliverable_followup_block(
                p, scalar_to_str, native=native
            ),
            answer_missing_written_body=answer_missing_written_body,
            scalar_to_str=lambda x, default="": scalar_to_str(x, default),
            hosted_review_ready=lambda cloud, reviewer: self.hosted_review_ready(cloud, reviewer),
            second_opinion_reviewer_messages=second_opinion_reviewer_messages,
            second_opinion_result_user_message=second_opinion_result_user_message,
            call_ollama_plaintext=lambda msgs, model: self.call_ollama_plaintext(msgs, model),
            call_hosted_chat_plain=self.call_hosted_chat_plain,
            call_openai_chat_plain=self.call_openai_chat_plain,
            ollama_second_opinion_model=self.ollama_second_opinion_model,
            route_requires_websearch_after_answer=(
                lambda uq, today, ans, prof, tools, transcript_messages=None, **_kw: self.route_requires_websearch_after_answer(
                    uq, today, ans, prof, tools, transcript_messages
                )
            ),
            deliverable_skip_mandatory_web=deliverable_skip_mandatory_web,
            deliverable_first_answer_followup=deliverable_first_answer_followup,
            is_self_capability_question=routing_followups.is_self_capability_question,
            self_capability_followup=routing_followups.self_capability_followup,
            tool_need_review_followup=routing_followups.tool_need_review_followup,
            extract_json_object_from_text=lambda t: agent_json.extract_json_object_from_text(
                t, self.agent_json_deps()
            ),
            all_known_tools=self.registry.all_known_tools,
            merge_tool_param_aliases=turn_support.merge_tool_param_aliases,
            ensure_tool_defaults=turn_support.ensure_tool_defaults,
            tool_params_fingerprint=lambda tool, params: turn_support.tool_params_fingerprint(
                tool,
                params,
                search_web_effective_max_results=lambda p: search_web_effective_max_results(
                    p, settings=self.settings
                ),
            ),
            search_backend_banner_line=lambda: search_backend_banner_line(self.settings),
            search_web=lambda query, params=None: tool_builtins.search_web(
                query, params=params, settings=self.settings
            ),
            # Web results are sized to the model's context (a little under the per-result cap,
            # so the tool's own "page cut" note survives instead of a blunt truncation).
            search_web_fetch_top=lambda query, params=None: tool_builtins.search_web_fetch_top(
                query,
                params=params,
                settings=self.settings,
                max_chars=int(self.tool_output_budget(self._profile_in_use()) * 0.9),
            ),
            fetch_page=lambda p: tool_builtins.fetch_page(
                p, settings=self.settings, max_chars=int(self.tool_output_budget(self._profile_in_use()) * 0.9)
            ),
            run_command=tool_builtins.run_command,
            use_git=tool_builtins.use_git,
            write_file=tool_builtins.write_file,
            list_directory=tool_builtins.list_directory,
            read_file=tool_builtins.read_file,
            grep=tool_builtins.grep,
            download_file=tool_builtins.download_file,
            edit_file=tool_builtins.edit_file,
            replace_text=tool_builtins.replace_text,
            call_python=tool_builtins.call_python,
            plugin_tool_handlers=self.registry.plugin_tool_handlers,
            tool_fault_result=lambda tool, exc: f"Tool fault: {tool} raised {type(exc).__name__}: {exc}",
            tool_recovery_may_run=lambda interactive: (bool(interactive) and sys.stdin.isatty())
            or bool(self.settings_get_bool(("agent", "auto_confirm_tool_retry"), False)),
            tool_recovery_tools=turn_support.TOOL_RECOVERY_TOOLS,
            tool_result_indicates_retryable_failure=turn_support.tool_result_indicates_retryable_failure,
            suggest_tool_recovery_params=lambda tool, params, result, user_query, primary_profile, et, verbose: turn_support.suggest_tool_recovery_params(
                tool,
                params,
                result,
                user_query,
                primary_profile,
                et,
                verbose,
                call_ollama_chat=lambda msgs, prof, tools, verbose=0: self.call_ollama_chat(
                    msgs, prof, tools, verbose=verbose, for_agent_turn=False
                ),
                merge_aliases=turn_support.merge_tool_param_aliases,
                ensure_defaults=turn_support.ensure_tool_defaults,
            ),
            confirm_tool_recovery_retry=lambda tool, old_params, new_params, rationale, interactive_tool_recovery=False, **_kw: turn_support.confirm_tool_recovery_retry(
                tool,
                old_params,
                new_params,
                rationale,
                interactive_tool_recovery=bool(interactive_tool_recovery),
                stdin_isatty=sys.stdin.isatty(),
            ),
            agent_progress=(agent_progress or self.agent_progress),
            tool_progress_message=lambda tool, params: tool_progress_message_with_settings(
                tool, params, settings=self.settings
            ),
            is_tool_result_weak_for_dedup=turn_support.is_tool_result_weak_for_dedup,
            tool_result_user_message=lambda tool, params, result, deliverable_reminder="", tool_output_max=None, **kwargs: turn_support.tool_result_user_message(
                tool,
                params,
                result,
                deliverable_reminder=deliverable_reminder,
                tool_output_max=tool_output_max or self.tool_output_budget(self._profile_in_use()),
                **kwargs,
            ),
            tool_output_budget=self.tool_output_budget,
            max_ask_user=lambda: max(0, self.settings_get_int(("agent", "max_ask_user"), 0)),
            call_mcp_tool=lambda tid, p: self.call_mcp_tool(tid, p),
            ollama_tool_call_mode=self.ollama_tool_call_mode,
            web_verification_enabled=self.web_verification_enabled,
        )
        if agent_progress is None:
            self._cached_turn_deps = deps
        return deps

    # --- CLI helpers ---

    @staticmethod
    def strip_leading_dashes_flag(a: str) -> str:
        x = (a or "").lower().replace("_", "-")
        while x.startswith("-"):
            x = x[1:]
        return x

    @staticmethod
    def print_cli_help() -> None:
        print(
            "Usage:\n"
            "  agent [options] [question...]\n"
            "\n"
            "Modes:\n"
            "  - No question: start the interactive REPL.\n"
            "  - With a question: run a single non-interactive turn.\n"
            "\n"
            "Common options:\n"
            "  -h, --help, -?           Show this help.\n"
            "  --config PATH            Use PATH as the prefs JSON file (instead of ~/.agent.json).\n"
            "  --sandbox                macOS: files can be changed only in this directory and in temporary\n"
            "                           directories; the network stays open. --no-sandbox overrides the setting.\n"
            "  --sandbox-allow DIR      With the sandbox: one more directory that may be changed (repeatable).\n"
            "  --model NAME             Override the primary model (Ollama model tag or hosted model name).\n"
            "  --skill NAME             Start with this skill in use (default: the skill setting; off for none).\n"
            "  --verbose [0|1|2|3]      Verbosity (default comes from prefs). With no value sets 2.\n"
            "  --debug_log FILE         Append full LLM request payloads (same as verbose 3) to FILE only;\n"
            "                           does not add that dump to normal console/TUI output.\n"
            "  --second-opinion         Enable second opinion reviewer for this run.\n"
            "  --cloud-ai               Enable hosted/cloud AI usage for this run.\n"
            "  --load-context PATH      Load a context bundle before asking your question (one-shot only).\n"
            "  --save-context PATH      Save the transcript to PATH once when the run finishes.\n"
            "                            (In REPL, use /context save for a snapshot or /context start_log for auto-save.)\n"
            "\n"
            "Tool policy (advanced):\n"
            "  --list-tools             Print enabled tools and exit.\n"
            "  --enable-tool NAME       Enable a tool by name/alias (e.g. 'web search', 'shell').\n"
            "  --disable-tool NAME      Disable a tool by name/alias.\n"
            "\n"
            "Examples:\n"
            "  agent \"2+2\"\n"
            "  agent --verbose 2 \"who is the president of France\"\n"
            "  agent --model llama3.2:latest \"write a short bash script\"\n"
            "  agent --config ./prefs.json \"use my local settings\"\n"
            "  agent --load-context ./ctx.json \"continue from this context\"\n"
            "\n"
            "Interactive REPL tips:\n"
            "  - Type /help for commands.\n"
            "  - /show lists settings, /set NAME VALUE changes one, /save keeps the changes.\n"
            "\n"
            "Web verification (prefs group agent):\n"
            "  web_verification (false)       Ask a router model call whether each request needs the web and\n"
            "                                 hold answers until a page is fetched. 2-3 extra model calls per turn.\n"
            "\n"
            "Questions to you (prefs group agent):\n"
            "  max_ask_user (0)               Most questions the model may ask you per request in the REPL/TUI\n"
            "                                 (ask_user tool). 0 = no limit. One-shot runs never ask.\n"
            "\n"
            "Agent loop budgets (prefs group agent; defaults in parentheses):\n"
            "  max_agent_steps (30)           Max model iterations when web verification is off.\n"
            "  max_agent_steps_web (15)       Max model iterations when web verification is required.\n"
            "  max_tool_calls_web (15)        Max tool executions under web verification.\n"
            "  max_fetch_page_web (15)        Max fetch_page URL fetches under web verification.\n"
            "  fetch_page_pdf_to_text (true)  Extract text from PDF responses in fetch_page (default on).\n"
        )

    @staticmethod
    def verbose_ack_message(level: int) -> str:
        labels = (
            "off",
            "tool invocations",
            "tool invocations and streamed model JSON",
            "tool invocations, streamed model JSON, and full prompts",
        )
        return f"verbose level {level} ({labels[level]}) for this session."

    # --- REPL I/O ---

    def repl_history_path(self) -> str:
        override = self.settings_get_str(("agent", "repl_history"), "")
        if override:
            return os.path.expanduser(override)
        return os.path.join(os.path.expanduser("~"), ".agent_repl_history")

    def repl_input_max_bytes(self) -> int:
        return repl_buffered_line_max_bytes(settings_get_int=self.settings_get_int)

    def flush_repl_readline_history(self) -> None:
        if not self._repl_readline_installed:
            return
        path = self.repl_history_path()
        try:
            import readline  # type: ignore[import-not-found]

            readline.write_history_file(path)
        except Exception:
            pass

    def interactive_repl_install_readline(self, session=None) -> None:
        if self._repl_readline_installed:
            if session is not None:
                from agentlib.repl.complete import install_readline_completer

                install_readline_completer(lambda: session)
            return
        path = self.repl_history_path()
        try:
            import readline  # type: ignore[import-not-found]

            try:
                readline.read_history_file(path)
            except FileNotFoundError:
                pass
            self._repl_readline_installed = True
            if session is not None:
                from agentlib.repl.complete import install_readline_completer

                install_readline_completer(lambda: session)
        except Exception:
            self._repl_readline_installed = False

    def _repl_read_stdin_line_raw(self, prompt: str) -> str:
        """Read one physical line from stdin (no ``input()`` / per-line readline history)."""
        maxb = self.repl_input_max_bytes()
        print(prompt, end="", flush=True)
        try:
            raw = sys.stdin.buffer.readline(maxb + 1)
        except (OSError, ValueError):
            return ""
        if not raw:
            raise EOFError
        if len(raw) > maxb:
            print(f"\n[Input truncated to {maxb} bytes]", file=sys.stderr)
            raw = raw[:maxb]
        return raw.decode("utf-8", errors="replace").rstrip("\r\n")

    def repl_commit_readline_history(self, line: str) -> None:
        """Append one logical line to GNU readline history (used after multi-line ``\"\"\"`` blocks)."""
        if not self._repl_readline_installed:
            return
        if not (line or "").strip():
            return
        try:
            import readline  # type: ignore[import-not-found]

            readline.add_history(line)
        except Exception:
            pass

    def repl_read_line(self, prompt: str, *, record_history: bool = True) -> str:
        tty = sys.stdin.isatty()
        buffered = self.settings_get_bool(("agent", "repl_buffered_line"), False)
        # Buffered TTY, or any path that must not auto-record each physical line (multi-line blocks).
        if not record_history or (tty and buffered):
            text = self._repl_read_stdin_line_raw(prompt)
            if record_history and tty and buffered and text.strip():
                self.repl_commit_readline_history(text)
            return text
        return input(prompt)

    def repl_ask_user(self, question: str) -> str:
        """Stdin REPL implementation of the ``ask_user`` tool: print the question, read one line."""
        sys.stdout.write(f"\n[?] {question.strip()}\n")
        sys.stdout.flush()
        try:
            return input("your answer> ")
        except EOFError:
            return ""

    def repl_read_line_in_block(self, prompt: str, physical_line_index: int) -> str:
        """Stdin REPL multiline reader: first physical line uses ``input()`` so readline (↑/↓) works; later lines raw."""
        tty = sys.stdin.isatty()
        buffered = self.settings_get_bool(("agent", "repl_buffered_line"), False)
        if tty and not buffered and physical_line_index == 0:
            return self.repl_read_line(prompt, record_history=True)
        return self.repl_read_line(prompt, record_history=False)

    def repl_commit_block_readline_history(self, out: str) -> None:
        """Append one logical block to readline history without duplicating single-line ``input()`` entries."""
        if not (out or "").strip():
            return
        tty = sys.stdin.isatty()
        buffered = self.settings_get_bool(("agent", "repl_buffered_line"), False)
        if tty and not buffered:
            if "\n" not in out:
                return
            try:
                import readline  # type: ignore[import-not-found]

                n = readline.get_current_history_length()
                if n > 0:
                    readline.remove_history_item(n - 1)
            except Exception:
                pass
        self.repl_commit_readline_history(out)

    # --- session wiring (shared by the CLI REPL, embedding/TUI lanes, and tests) ---

    def hosted_review_ready(self, cloud: bool, reviewer) -> bool:
        """True when a hosted second-opinion reviewer can be called (cloud key or reviewer profile key)."""
        if cloud and self.openai_api_key().strip():
            return True
        return bool(
            reviewer is not None
            and getattr(reviewer, "backend", "") == "hosted"
            and (getattr(reviewer, "api_key", "") or "").strip()
        )

    @staticmethod
    def describe_llm_profile_short(p: LlmProfile) -> str:
        if p.backend != "hosted":
            return "ollama"
        from agentlib.llm import openai_compat

        if openai_compat.is_local_omlx(p.base_url):
            return f"omlx ({p.model!r})"
        key = "set" if openai_compat.api_key_for(p.base_url, p.api_key) else "none"
        return f"hosted {p.model!r} @ {p.base_url!r} (api_key: {key})"

    def format_session_primary_llm_line(self, p: LlmProfile) -> str:
        if p.backend == "hosted":
            return self.describe_llm_profile_short(p)
        om = effective_ollama_model_from_profile(p, self.ollama_model())
        return f"ollama ({om!r})"

    def format_session_reviewer_line(self, hosted: Optional[LlmProfile], ollama_model: Optional[str]) -> str:
        if hosted is not None and hosted.backend == "hosted":
            return self.describe_llm_profile_short(hosted)
        return f"ollama ({(ollama_model or self.ollama_second_opinion_model())!r})"

    def build_agent_system_message(
        self,
        *,
        today_str: str,
        second_opinion: bool,
        cloud: bool,
        primary_profile=None,
        reviewer_ollama_model: Optional[str] = None,
        reviewer_hosted_profile: Optional[LlmProfile] = None,
        enabled_tools: Optional[AbstractSet[str]] = None,
        system_instruction_override: Optional[str] = None,
        skill_suffix: Optional[str] = None,
        cwd: Optional[str] = None,
    ) -> str:
        """System message for one agent turn (one-shot CLI and sessions use the same builder)."""
        prof = primary_profile or default_primary_llm_profile()
        return prompts.build_agent_system_message(
            today_str=today_str,
            second_opinion=second_opinion,
            cloud=cloud,
            primary_profile=prof,
            reviewer_ollama_model=reviewer_ollama_model,
            reviewer_hosted_profile=reviewer_hosted_profile,
            enabled_tools=enabled_tools,
            system_instruction_override=system_instruction_override,
            skill_suffix=skill_suffix,
            ollama_model=effective_ollama_model_from_profile(prof, self.ollama_model()),
            hosted_review_ready=self.hosted_review_ready,
            tool_call_mode=self.ollama_tool_call_mode(),
            cwd=cwd,
        )

    def prepare_agent_turn_messages(
        self,
        user_query: str,
        today_str: str,
        second_opinion: bool,
        cloud: bool,
        *,
        primary_profile=None,
        reviewer_ollama_model=None,
        reviewer_hosted_profile=None,
        enabled_tools=None,
        system_instruction_override: Optional[str] = None,
        skill_suffix: Optional[str] = None,
        continuation: bool = False,
        cwd: Optional[str] = None,
    ) -> tuple:
        """Return ``(system_message, user_content)`` for one session turn."""
        system = self.build_agent_system_message(
            today_str=today_str,
            second_opinion=second_opinion,
            cloud=cloud,
            primary_profile=primary_profile,
            reviewer_ollama_model=reviewer_ollama_model,
            reviewer_hosted_profile=reviewer_hosted_profile,
            enabled_tools=enabled_tools,
            system_instruction_override=system_instruction_override,
            skill_suffix=skill_suffix,
            cwd=cwd,
        )
        user = prompts.interactive_turn_user_content(user_query, continuation=continuation)
        return system, user

    def while_condition_judge(self, condition: str, messages: list, *, primary_profile, verbose: int) -> int:
        return call_while_condition_judge(
            condition,
            messages,
            primary_profile=primary_profile,
            verbose=verbose,
            default_primary_llm_profile=default_primary_llm_profile,
            call_hosted_chat_plain=self.call_hosted_chat_plain,
            call_ollama_plaintext=self.call_ollama_plaintext,
            ollama_model=effective_ollama_model_from_profile(primary_profile, self.ollama_model()),
            scalar_to_str_fn=scalar_to_str,
        )

    def load_session_defaults(
        self, *, reload_plugins: bool = True, connect_mcp: bool = True
    ) -> tuple[Optional[dict], dict]:
        """Load prefs, apply them, (re)load plugin toolsets; return ``(raw_prefs, defaults)``.

        Plugin toolsets are reloaded after prefs are applied so a ``tools_dir`` override works.
        With ``connect_mcp``, MCP servers are connected if they are not already running with
        the current prefs (:meth:`ensure_mcp`; never restarts healthy connections).
        """
        raw_prefs = self.load_prefs()
        st = self.session_defaults_from_prefs(raw_prefs)
        if reload_plugins:
            try:
                self.registry.load_plugin_toolsets(self.resolved_tools_dir(raw_prefs))
                self.registry.register_aliases()
            except Exception:
                pass
        if connect_mcp:
            self.ensure_mcp()
        return raw_prefs, st

    def resolve_session_skill(self, st: dict, selected: Optional[str] = None) -> Optional[str]:
        """The skill a new session starts with: ``None`` follows the ``skill`` setting.

        ``selected`` is the ``--skill`` flag: a skill name, or ``off`` (returned as ``""``).
        """
        name = (selected or "").strip()
        if not name:
            return None
        if name.lower() == "off":
            return ""
        return name if name in (st.get("skills") or {}) else None

    def build_session(
        self,
        *,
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
        skills_dir: str,
        tools_dir: str,
        system_prompt_override: Optional[str],
        system_prompt_path: Optional[str],
        session_skill: Optional[str] = None,
        **wiring_overrides,
    ):
        """
        Construct an ``AgentSession`` wired to this app.

        This is the single place that knows which app helpers a session needs. Callers pass
        session *state*; ``wiring_overrides`` replaces individual ``AgentSession`` keyword
        arguments (host hooks such as ``python_fork_agent``, or stubs in tests).
        """
        from agentlib.session import AgentSession

        kw = dict(
            settings=self.settings,
            verbose=int(verbose),
            second_opinion_enabled=bool(second_opinion_enabled),
            cloud_ai_enabled=bool(cloud_ai_enabled),
            save_context_path=save_context_path,
            enabled_tools=frozenset(enabled_tools),
            enabled_toolsets=frozenset(enabled_toolsets),
            primary_profile=primary_profile,
            reviewer_hosted_profile=reviewer_hosted_profile,
            reviewer_ollama_model=reviewer_ollama_model,
            skills_map=skills_map,
            skills_dir=skills_dir,
            load_skills=self.load_skills,
            tools_dir=tools_dir,
            system_prompt_override=system_prompt_override,
            system_prompt_path=system_prompt_path,
            session_skill=session_skill,
            agent_progress=self.agent_progress,
            fetch_ollama_local_model_names=lambda: fetch_ollama_local_model_names_impl(
                self.ollama_base_url(), http_get=requests.get, timeout=60
            ),
            format_last_ollama_usage_for_repl=lambda: llm_usage.format_last_ollama_usage_for_repl(
                self._last_ollama_usage,
                self._chars_per_token_estimator,
            ),
            format_session_primary_llm_line=self.format_session_primary_llm_line,
            format_session_reviewer_line=self.format_session_reviewer_line,
            print_skill_usage_verbose=self.print_skill_usage_verbose,
            match_skill_detail=lambda u, sm: match_skill_detail(u, sm),
            ml_select_skill_id=lambda user_request, sm, **kw: self.ml_select_skill_id(
                user_request, sm, **kw
            ),
            skill_plan_steps=lambda **kw: self.skill_plan_steps(**kw),
            effective_enabled_tools_for_skill=self.effective_enabled_tools_for_skill,
            effective_enabled_tools_for_turn=self.registry.effective_enabled_tools_for_turn,
            route_requires_websearch=self.route_requires_websearch,
            deliverable_skip_mandatory_web=deliverable_skip_mandatory_web,
            user_wants_written_deliverable=user_wants_written_deliverable,
            prepare_agent_turn_messages=self.prepare_agent_turn_messages,
            conversation_turn_deps=self.conversation_turn_deps(),
            save_context_bundle=save_context_bundle,
            load_context_messages=load_context_messages,
            registry=self.registry,
            build_agent_prefs_payload=lambda **kwargs: prefs_bootstrap.build_agent_prefs_payload(
                settings=self.settings,
                plugin_toolsets=self.registry.plugin_toolsets,
                core_tools=self.registry.core_tools,
                **kwargs,
            ),
            write_agent_prefs_file=prefs.write_agent_prefs_file,
            agent_prefs_path=prefs.agent_prefs_path,
            settings_get=self.settings.get,
            settings_set=self.settings.set,
            LlmProfile_cls=LlmProfile,
            default_primary_llm_profile=default_primary_llm_profile,
            describe_llm_profile_short=self.describe_llm_profile_short,
            ollama_second_opinion_model=self.ollama_second_opinion_model,
            ollama_request_think_value=self.ollama_request_think_value,
            show_thinking_enabled=lambda: self.settings_get_bool(("agent", "show_thinking"), True),
            verbose_ack_message=self.verbose_ack_message,
            parse_while_repl_tokens=parse_while_repl_tokens,
            call_while_condition_judge=self.while_condition_judge,
            host_app=self,
        )
        kw.update(wiring_overrides)
        if "repl_completion_ollama_models" not in kw:
            kw["repl_completion_ollama_models"] = self.repl_completion_ollama_models()
        session = AgentSession(**kw)
        self._session_refs.append(weakref.ref(session))
        return session

    # --- run modes ---

    def run_interactive(
        self,
        *,
        st: dict,
        verbose: int,
        second_opinion: bool,
        cloud_ai: bool,
        save_context_path: Optional[str],
        enabled_tools: AbstractSet[str],
        skill_selected: Optional[str] = None,
    ) -> None:
        """
        Multi-turn stdin loop when no query is given on the command line.
        """
        session = self.build_session(
            verbose=verbose,
            second_opinion_enabled=second_opinion,
            cloud_ai_enabled=cloud_ai,
            save_context_path=save_context_path,
            enabled_tools=enabled_tools,
            enabled_toolsets=st.get("enabled_toolsets") or set(),
            primary_profile=st.get("primary_profile") or default_primary_llm_profile(),
            reviewer_hosted_profile=st.get("reviewer_hosted_profile"),
            reviewer_ollama_model=st.get("reviewer_ollama_model"),
            skills_map=st.get("skills") if isinstance(st.get("skills"), dict) else {},
            skills_dir=st.get("skills_dir") or self.resolved_skills_dir(),
            tools_dir=st.get("tools_dir") or self.resolved_tools_dir(),
            system_prompt_override=st.get("system_prompt"),
            system_prompt_path=st.get("system_prompt_path"),
            session_skill=self.resolve_session_skill(st, skill_selected),
        )
        session.seed_mcp_tools_if_connected()
        if sys.stdin.isatty():
            # A person is at the keyboard: let the model ask them questions mid-turn.
            session.set_ask_user(self.repl_ask_user)

        run_interactive_repl_loop(
            session,
            install_readline=lambda: self.interactive_repl_install_readline(session),
            repl_read_line=lambda p, i: self.repl_read_line_in_block(p, i),
            flush_repl_history=self.flush_repl_readline_history,
            agent_progress=self.agent_progress,
            prompt=lambda: _repl_prompt(session),
            max_input_bytes=self.repl_input_max_bytes(),
            repl_commit_input_history=self.repl_commit_block_readline_history,
        )

    def run(self, argv: Optional[list[str]] = None) -> None:
        """Run the CLI against this app (same code path as :func:`main`)."""
        main(argv, app=self)


def default_app() -> AgentApp:
    project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    settings = AgentSettings.defaults()
    registry = ToolRegistry(default_tools_dir=os.path.join(project_dir, "tools"))
    registry.load_plugin_toolsets(registry.default_tools_dir)
    registry.register_aliases()
    return AgentApp(settings=settings, registry=registry, project_dir=project_dir)


def main(argv: Optional[list[str]] = None, *, app: Optional["AgentApp"] = None) -> None:
    """
    Stable CLI entrypoint used by `agent.py` and tests.

    The goal is that callers/tests never need `agent.py` internals.
    """
    from agentlib.cli import parse_and_apply_cli_config_flag, parse_main_argv

    app0 = app or get_default_app()
    argv0 = list(sys.argv[1:] if argv is None else argv)
    argv1 = parse_and_apply_cli_config_flag(argv0)
    argv1 = _enter_sandbox_if_wanted(argv1, real_cli=argv is None and app is None, history_path=app0.repl_history_path())
    _raw_prefs, st = app0.load_session_defaults(connect_mcp=False)
    # MCP tool ids take part in --enable-tool / --list-tools, so connect before parsing —
    # but do not spawn MCP servers just to print --help.
    if not any(
        (a or "").startswith("-") and app0.strip_leading_dashes_flag(a) in ("help", "h", "?")
        for a in argv1
    ):
        app0.ensure_mcp()

    verbose0 = coerce_verbose_level(st.get("verbose", 0))
    second_opinion0 = bool(st["second_opinion_enabled"])
    cloud0 = bool(st["cloud_ai_enabled"])
    enabled_tools0 = set(st["enabled_tools"])
    save_context_path0: Optional[str] = st["save_context_path"]
    primary_profile0 = st["primary_profile"]
    reviewer_hosted_profile: Optional[LlmProfile] = st["reviewer_hosted_profile"]
    reviewer_ollama_model: Optional[str] = st["reviewer_ollama_model"]

    parsed = parse_main_argv(
        argv1,
        verbose=verbose0,
        second_opinion_enabled=second_opinion0,
        cloud_ai_enabled=cloud0,
        save_context_path=save_context_path0,
        enabled_tools=enabled_tools0,
        primary_profile=primary_profile0,
        reviewer_hosted_profile=reviewer_hosted_profile,
        reviewer_ollama_model=reviewer_ollama_model,
        strip_leading_dashes_flag=app0.strip_leading_dashes_flag,
        print_cli_help=app0.print_cli_help,
        apply_cli_primary_model=app0.apply_cli_primary_model,
        normalize_tool_name=app0.registry.normalize_tool_name,
        format_unknown_tool_hint=app0.registry.format_unknown_tool_hint,
        format_settings_tools_list=app0.registry.format_settings_tools_list,
    )
    if parsed.help_requested:
        return

    set_debug_llm_log_path(parsed.debug_llm_log_path)

    verbose = parsed.verbose
    verbose_flag_set = parsed.verbose_flag_set
    second_opinion_enabled = parsed.second_opinion_enabled
    second_opinion_flag_set = parsed.second_opinion_flag_set
    cloud_ai_enabled = parsed.cloud_ai_enabled
    cloud_ai_flag_set = parsed.cloud_ai_flag_set
    load_context_path = parsed.load_context_path
    save_context_path = parsed.save_context_path
    enabled_tools = set(parsed.enabled_tools)
    primary_profile = parsed.primary_profile
    skill_selected = parsed.skill_selected
    query_parts = list(parsed.query_parts)

    # One-shot scripting mode: when stdout is redirected, default to quiet unless explicitly overridden.
    if not sys.stdout.isatty() and not verbose_flag_set:
        verbose = 0
    if not sys.stdout.isatty() and not second_opinion_flag_set:
        second_opinion_enabled = False
    if not sys.stdout.isatty() and not cloud_ai_flag_set:
        cloud_ai_enabled = False

    if not query_parts:
        if load_context_path:
            print("Error: --load_context requires a follow-up question on the command line.")
            return
        app0.run_interactive(
            st=st,
            verbose=verbose,
            second_opinion=second_opinion_enabled,
            cloud_ai=cloud_ai_enabled,
            save_context_path=save_context_path,
            enabled_tools=frozenset(enabled_tools),
            skill_selected=skill_selected,
        )
        return

    # One-shot turn
    user_query = " ".join(query_parts)
    today_str = datetime.date.today().strftime("%Y-%m-%d (%A)")
    deliverable_wanted = user_wants_written_deliverable(user_query)
    sys_prompt_override = st.get("system_prompt")

    skills_map = st.get("skills") if isinstance(st.get("skills"), dict) else {}
    chosen = (skill_selected or app0.settings.get_str(("agent", "skill"), "")).strip()
    if chosen and chosen.lower() != "off":
        skill_text = app0.skill_prompt(skills_map, chosen)
        if skill_text is None and skill_selected:
            print(f"Error: no skill named {chosen!r}.", file=sys.stderr)
            return
        sys_prompt_override = prompts.system_prompt_with_skill(sys_prompt_override, skill_text)

    agent_system = app0.build_agent_system_message(
        today_str=today_str,
        second_opinion=second_opinion_enabled,
        cloud=cloud_ai_enabled,
        primary_profile=primary_profile,
        reviewer_ollama_model=reviewer_ollama_model,
        reviewer_hosted_profile=reviewer_hosted_profile,
        enabled_tools=frozenset(enabled_tools),
        system_instruction_override=sys_prompt_override,
        cwd=os.getcwd(),
    )

    if load_context_path:
        try:
            messages = prompts.normalize_transcript_messages(load_context_messages(load_context_path))
        except Exception as e:
            print(f"Error loading context: {e}")
            return
        messages.append(
            {
                "role": "user",
                "content": prompts.interactive_turn_user_content(user_query, continuation=True),
            }
        )
    else:
        messages = [
            {
                "role": "user",
                "content": prompts.interactive_turn_user_content(user_query),
            }
        ]

    router_query = None
    if app0.web_verification_enabled() and not deliverable_skip_mandatory_web(user_query):
        router_query = app0.route_requires_websearch(
            user_query, today_str, primary_profile, frozenset(enabled_tools), transcript_messages=messages
        )
    web_required = bool(router_query)
    _mw_run = preferred_web_search_tool(frozenset(enabled_tools))
    if router_query and _mw_run:
        from agentlib.llm.tool_schemas import web_search_required_user_content

        messages.append(
            {
                "role": "user",
                "content": web_search_required_user_content(
                    _mw_run,
                    router_query,
                    tool_call_mode=app0.ollama_tool_call_mode(),
                    primary_profile=primary_profile,
                ),
            }
        )

    lb_ms, lb_msw, lb_mtcw, lb_mfpw = app0.agent_loop_budget()
    answered, final_answer = run_agent_conversation_turn(
        messages,
        user_query,
        today_str,
        app0.conversation_turn_deps(),
        web_required=web_required,
        deliverable_wanted=deliverable_wanted,
        verbose=verbose,
        second_opinion_enabled=second_opinion_enabled,
        cloud_ai_enabled=cloud_ai_enabled,
        primary_profile=primary_profile,
        reviewer_hosted_profile=reviewer_hosted_profile,
        reviewer_ollama_model=reviewer_ollama_model,
        enabled_tools=frozenset(enabled_tools),
        interactive_tool_recovery=bool(sys.stdin.isatty() and sys.stdout.isatty()),
        print_answer=False,
        max_agent_steps=lb_ms,
        max_agent_steps_web=lb_msw,
        max_tool_calls_web=lb_mtcw,
        max_fetch_page_web=lb_mfpw,
        agent_system_message=agent_system,
    )
    if final_answer:
        from agentlib.sink import print_turn_final_answer

        print_turn_final_answer(final_answer)

    if save_context_path:
        try:
            save_context_bundle(save_context_path, messages, user_query, final_answer, answered)
        except OSError as e:
            print(f"Warning: could not save context: {e}", file=sys.stderr)


_DEFAULT_APP: Optional[AgentApp] = None


def get_default_app() -> AgentApp:
    global _DEFAULT_APP
    if _DEFAULT_APP is None:
        _DEFAULT_APP = default_app()
    return _DEFAULT_APP


__all__ = ["AgentApp", "default_app", "get_default_app", "main"]

