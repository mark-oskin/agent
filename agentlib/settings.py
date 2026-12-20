import json
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple


DEFAULT_SETTINGS: dict = {
    "ollama": {
        "host": "http://localhost:11434",
        "model": "qwen3.6:latest",
        "reviewer_model": "llama3.2:latest",
        "debug": False,
        "tool_output_max": 100000,
    },
    "openai": {
        "api_key": "",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "cloud_model": "gpt-4o-mini",
    },
    "agent": {
        "quiet": False,
        "progress": True,
        "skills_dir": "",
        "skill": "coding",
        "tools_dir": "",
        "repl_history": "",
        "repl_input_max_bytes": 0,
        "repl_buffered_line": False,
        "thinking": "off",
        "streaming": True,
        "show_thinking": True,
        "thinking_panel": "auto",
        "tool_call_mode": "native",
        "hosted_api": "chat",
        "return_reasoning": True,
        "search_web_max_results": 5,
        "search_web_backend": "ddg",
        "search_enrich": True,
        "brave_search_api_key": "",
        "browser_engine": "chromium",
        "browser_headless": True,
        "browser_executable": "",
        "browser_profile_dir": "",
        "shell_persistent": True,
        "debug_search_web": False,
        "searxng_url": "https://searx.party",
        "auto_confirm_tool_retry": False,
        "auto_save": False,
        "sandbox": False,
        "sandbox_write_paths": [],
        "context_manager": True,
        "context_tokens": 0,
        "hosted_context_tokens": 0,
        "ollama_context_tokens": 0,
        "context_trigger": 0.75,
        "context_target": 0.55,
        "context_keep_tail": 12,
        "router_transcript_max_messages": 80,
        "web_verification": False,
        "max_ask_user": 0,
        "max_agent_steps": 60,
        "max_agent_steps_web": 15,
        "max_tool_calls_web": 15,
        "max_fetch_page_web": 15,
        "fetch_page_pdf_to_text": True,
        "skill_auto_match_triggers": False,
        "mcp_enabled": False,
        "mcp_servers": [],
    },
    # Settings of REPL extensions, one object per extension id. An extension's defaults belong
    # in its own module, not here.
    "extensions": {},
}

SETTING_GROUPS = ("ollama", "openai", "agent")
# Names before the dot in ``/set PREFIX.KEY`` that an extension may not use as its id.
RESERVED_SETTING_PREFIXES = ("options", "extensions", "model", "reviewer", "verbose")

# One line per setting, shown by ``/show all``. Every key in DEFAULT_SETTINGS has an entry
# (a test checks this), so a new setting cannot ship undocumented.
SETTING_HELP: dict = {
    "ollama.host": "Address of the Ollama server.",
    "ollama.model": "Local Ollama model (change it with /set model).",
    "ollama.reviewer_model": "Local Ollama model for second opinions (change it with /set reviewer).",
    "ollama.debug": "Log raw Ollama requests and responses.",
    "ollama.tool_output_max": "Most characters of one tool result given to the model.",
    "openai.api_key": "API key for the OpenAI-compatible cloud reviewer.",
    "openai.base_url": "Base URL for the OpenAI-compatible cloud reviewer.",
    "openai.model": "Model for the cloud reviewer.",
    "openai.cloud_model": "Model for cloud second opinions (falls back to openai.model).",
    "quiet": "Hide progress lines even when progress is on.",
    "progress": "Show a progress line for each tool call.",
    "skills_dir": "Directory of your own skills, added to the built-in ones.",
    "skill": "Skill in use when a session starts (a name from /skill list, or off).",
    "tools_dir": "Directory of plugin toolsets (empty: the built-in one).",
    "repl_history": "File for REPL input history (empty: ~/.agent_repl_history).",
    "repl_input_max_bytes": "Largest input line accepted, in bytes (0: built-in default).",
    "repl_buffered_line": "Read input lines without readline editing.",
    "thinking": "Ask the model to reason before answering: off, on, low, medium or high.",
    "streaming": "Show reply text while the model writes it.",
    "show_thinking": "Show the model's reasoning when it sends any.",
    "thinking_panel": "agent_tui's reasoning panel: auto (open only while the model reasons) or always (stays open and keeps the last reasoning).",
    "tool_call_mode": "How tools are called: native (Ollama tools API) or json (JSON in the reply).",
    "hosted_api": "How an OpenAI-compatible server is called: chat (the whole conversation is sent on every model call) or responses (the server keeps the conversation and only what is new is sent).",
    "return_reasoning": "Send the model its own reasoning from the earlier steps of the request it is working on. Reasoning from before your last message is never sent.",
    "search_web_max_results": "Results returned by one web search.",
    "search_web_backend": "Search engine: ddg, searxng or brave.",
    "search_enrich": "Add today's date to searches about current events.",
    "brave_search_api_key": "API key for the brave search backend.",
    "browser_engine": "Engine for the browser tools: chromium, or webkit (the engine Safari uses).",
    "browser_headless": "Run the browser without a window; off shows the window.",
    "browser_executable": "Path to a Chromium-family browser to drive, such as Brave (empty: Playwright's own).",
    "browser_profile_dir": "Directory that keeps the browser's cookies and logins between runs (empty: start clean).",
    "shell_persistent": "Keep one shell open for commands, so cd and variables last between them; off runs each command on its own.",
    "debug_search_web": "Log what the web search backend returned.",
    "searxng_url": "Address of the SearXNG server for the searxng backend.",
    "auto_confirm_tool_retry": "Retry a failed tool call with corrected arguments without asking.",
    "sandbox": "Start inside a macOS sandbox: files can be changed only in the project directory (takes effect at the next start).",
    "sandbox_write_paths": "Extra directories the sandbox lets the agent change (a JSON list).",
    "auto_save": "Save the whole session after every turn and on quit (/session load autosave, or --resume).",
    "context_manager": "Summarise older messages when the conversation nears the context window.",
    "context_tokens": "Context window size in tokens (0: detect it from the model).",
    "hosted_context_tokens": "Context window for a model on an OpenAI-compatible server such as omlx (0: what the server reports for the model, else 131072).",
    "ollama_context_tokens": "Context window requested from Ollama (0: all the model has).",
    "context_trigger": "Fraction of the context window at which older messages are summarised.",
    "context_target": "Fraction of the context window to shrink to when summarising.",
    "context_keep_tail": "Recent messages never summarised.",
    "router_transcript_max_messages": "Messages the web-verification router reads.",
    "web_verification": "Check before each answer whether it needs the web, and hold it until a page is read.",
    "max_ask_user": "Most questions the model may ask per request (0: no limit).",
    "max_agent_steps": "Most model calls in one request.",
    "max_agent_steps_web": "Most model calls in one request under web verification.",
    "max_tool_calls_web": "Most web tool calls in one request under web verification.",
    "max_fetch_page_web": "Most pages fetched in one request under web verification.",
    "fetch_page_pdf_to_text": "Convert fetched PDF files to text.",
    "skill_auto_match_triggers": "Apply a skill automatically when its trigger text appears in a request.",
    "mcp_enabled": "Connect to the configured MCP servers.",
    "mcp_servers": "MCP server list as JSON (manage it with /mcp).",
}

# Settings that only accept one of a fixed set of values.
SETTING_CHOICES: dict = {
    "thinking": ("off", "on", "low", "medium", "high"),
    "thinking_panel": ("auto", "always"),
    "tool_call_mode": ("native", "json"),
    "hosted_api": ("chat", "responses"),
    "search_web_backend": ("ddg", "searxng", "brave"),
    "browser_engine": ("chromium", "webkit"),
}


def setting_name(group: str, key: str) -> str:
    """The name a setting has in ``/set``: ``key`` for the agent group, else ``group.key``."""
    return key if group == "agent" else f"{group}.{key}"


def all_setting_names() -> list:
    return [setting_name(g, k) for g in SETTING_GROUPS for k in DEFAULT_SETTINGS[g]]


def resolve_setting_name(name: str) -> Optional[Tuple[str, str]]:
    """``(group, key)`` for a ``/set`` name, or None when there is no such setting."""
    n = (name or "").strip().lower().replace("-", "_")
    group, key = n.split(".", 1) if "." in n else ("agent", n)
    if group in SETTING_GROUPS and key in DEFAULT_SETTINGS[group]:
        return group, key
    return None


def format_setting_value(value: Any) -> str:
    """A setting value the way ``/set`` accepts it back."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _parse_as_type_of(default: Any, text: str, canonical: str) -> Any:
    """``text`` as a value of the same type as ``default``. Raises ValueError."""
    t = (text or "").strip()
    if isinstance(default, bool):
        if t.lower() not in ("on", "off"):
            raise ValueError(f"{canonical} is on or off")
        return t.lower() == "on"
    if isinstance(default, int):
        try:
            return int(t, 10)
        except ValueError:
            raise ValueError(f"{canonical} needs a whole number") from None
    if isinstance(default, float):
        try:
            return float(t)
        except ValueError:
            raise ValueError(f"{canonical} needs a number") from None
    if isinstance(default, list):
        try:
            parsed = json.loads(t or "[]")
        except json.JSONDecodeError as e:
            raise ValueError(f"{canonical} needs a JSON array ({e})") from None
        if not isinstance(parsed, list):
            raise ValueError(f"{canonical} needs a JSON array")
        return parsed
    choices = SETTING_CHOICES.get(canonical)
    if choices:
        if t.lower() not in choices:
            raise ValueError(f"{canonical} is one of: {', '.join(choices)}")
        return t.lower()
    return t


def parse_setting_value(name: str, text: str) -> Any:
    """Turn the text after ``/set NAME`` into a value of the setting's type. Raises ValueError."""
    path = resolve_setting_name(name)
    if path is None:
        raise ValueError(f"unknown setting {name!r}")
    return _parse_as_type_of(DEFAULT_SETTINGS[path[0]][path[1]], text, setting_name(*path))


def _deepcopy_jsonable(obj: Any) -> Any:
    # Safe, small, dependency-free deep copy for JSON-like shapes.
    return json.loads(json.dumps(obj))


@dataclass
class AgentSettings:
    """
    Process-local settings (defaults -> prefs json -> CLI overrides).

    Stored as the groups of ~/.agent.json: ``ollama``, ``openai``, ``agent`` and ``extensions``.
    In ``/set``, an agent setting goes by its bare key and the others by ``group.key``.
    """

    _data: Dict[str, Dict[str, Any]] = field(default_factory=lambda: _deepcopy_jsonable(DEFAULT_SETTINGS))
    # Settings declared by loaded extensions: id -> {key: default} and id -> {key: one-line help}.
    _extension_defaults: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    _extension_help: Dict[str, Dict[str, str]] = field(default_factory=dict)

    @classmethod
    def defaults(cls) -> "AgentSettings":
        return cls(_data=_deepcopy_jsonable(DEFAULT_SETTINGS))

    def as_groups_dict(self) -> dict:
        """Return a JSON-serializable dict containing only settings groups."""
        out: dict = {}
        for grp in SETTING_GROUPS + ("extensions",):
            cur = self._data.get(grp)
            out[grp] = dict(cur) if isinstance(cur, dict) else {}
        return out

    def as_groups_delta_dict(self) -> dict:
        """
        Return only settings that differ from built-in defaults.

        This is used for minimal prefs persistence so new defaults can ship without
        being frozen into ~/.agent.json.
        """
        out: dict = {}
        for grp in SETTING_GROUPS:
            cur = self._data.get(grp) if isinstance(self._data, dict) else None
            cur = cur if isinstance(cur, dict) else {}
            defs = DEFAULT_SETTINGS.get(grp) if isinstance(DEFAULT_SETTINGS.get(grp), dict) else {}
            delta: dict = {}
            for k, v in cur.items():
                if k in defs and defs.get(k) == v:
                    continue
                delta[k] = v
            if delta:
                out[grp] = delta
        ext_out = self._extensions_delta_vs_defaults()
        if ext_out:
            out["extensions"] = ext_out
        return out

    def register_extension_settings(
        self, ext_id: str, defaults: Dict[str, Any], help: Optional[Dict[str, str]] = None
    ) -> None:
        """Declare an extension's settings, so ``/set ID.KEY`` checks names and types and
        ``/show`` lists them. Values already loaded from the prefs file are kept."""
        eid = str(ext_id or "").strip()
        if not eid or eid in SETTING_GROUPS or eid in RESERVED_SETTING_PREFIXES:
            raise ValueError(f"extension settings id {ext_id!r} is empty or reserved")
        self._extension_defaults[eid] = _deepcopy_jsonable(dict(defaults))
        self._extension_help[eid] = dict(help or {})
        root = self._data.setdefault("extensions", {})
        merged = _deepcopy_jsonable(dict(defaults))
        if isinstance(root.get(eid), dict):
            merged.update(root[eid])
        root[eid] = merged

    def extension_ids(self) -> list:
        """Extension ids that have settings: declared by a loaded extension or present in prefs."""
        root = self._data.get("extensions")
        stored = list(root) if isinstance(root, dict) else []
        return sorted(set(self._extension_defaults) | set(stored))

    def extension_values(self, ext_id: str) -> Dict[str, Any]:
        root = self._data.get("extensions")
        sub = root.get(ext_id) if isinstance(root, dict) else None
        out = _deepcopy_jsonable(self._extension_defaults.get(ext_id, {}))
        if isinstance(sub, dict):
            out.update(sub)
        return out

    def extension_help(self, ext_id: str, key: str) -> str:
        return str(self._extension_help.get(ext_id, {}).get(key, ""))

    def _extensions_defaults_root(self) -> dict:
        return self._extension_defaults

    def _extensions_delta_vs_defaults(self) -> dict:
        root_defs = self._extensions_defaults_root()
        cur_root = self._data.get("extensions")
        if not isinstance(cur_root, dict):
            return {}
        ext_out: dict = {}
        for ext_id, cur_sub in cur_root.items():
            if not isinstance(cur_sub, dict):
                continue
            def_sub = root_defs.get(ext_id)
            if not isinstance(def_sub, dict):
                def_sub = {}
            sub_delta: dict = {}
            for k, v in cur_sub.items():
                if def_sub.get(k) != v:
                    sub_delta[k] = v
            if sub_delta:
                ext_out[str(ext_id)] = sub_delta
        return ext_out

    def extensions_merge_from_prefs(self, blob: dict) -> None:
        """Merge prefs ``extensions`` into ``_data`` (shallow per extension id)."""
        if not isinstance(blob, dict):
            return
        root = self._data.get("extensions")
        if not isinstance(root, dict):
            root = {}
        else:
            root = json.loads(json.dumps(root))
        defs_root = self._extensions_defaults_root()
        for eid, def_sub in defs_root.items():
            if eid not in root and isinstance(def_sub, dict):
                root[eid] = dict(def_sub)
        for eid, sub in blob.items():
            if not isinstance(sub, dict):
                continue
            eid_s = str(eid).strip()
            if not eid_s:
                continue
            base = root.get(eid_s)
            if not isinstance(base, dict):
                d0 = defs_root.get(eid_s)
                base = dict(d0) if isinstance(d0, dict) else {}
            else:
                base = dict(base)
            base.update(sub)
            root[eid_s] = base
        self._data["extensions"] = root

    def extension_set_from_text(self, ext_id: str, raw_key: str, text: str) -> Any:
        """Set ``ID.KEY`` from ``/set`` text; returns the stored value. Raises ValueError.

        For an extension that declared its settings the key must exist and the value must fit
        the default's type. Otherwise (the extension is not loaded) the type is guessed.
        """
        key = (raw_key or "").strip().lower().replace("-", "_")
        if not key:
            raise ValueError("empty setting name")
        t = (text or "").strip()
        declared = self._extension_defaults.get(ext_id)
        if declared is not None:
            if key not in declared:
                raise ValueError(
                    f"unknown setting {ext_id}.{key} (it has: {', '.join(sorted(declared))})"
                )
            value = _parse_as_type_of(declared[key], t, f"{ext_id}.{key}")
        elif t.lower() in ("on", "off"):
            value = t.lower() == "on"
        else:
            try:
                value = int(t, 10)
            except ValueError:
                try:
                    value = float(t)
                except ValueError:
                    value = t
        root = self._data.setdefault("extensions", {})
        sub = dict(root.get(ext_id)) if isinstance(root.get(ext_id), dict) else {}
        sub[key] = value
        root[ext_id] = sub
        return value

    def extension_reset(self, ext_id: str, raw_key: str) -> Any:
        """Put ``ID.KEY`` back to the extension's default (or remove it). Returns the new value."""
        key = (raw_key or "").strip().lower().replace("-", "_")
        root = self._data.setdefault("extensions", {})
        sub = dict(root.get(ext_id)) if isinstance(root.get(ext_id), dict) else {}
        declared = self._extension_defaults.get(ext_id, {})
        if key not in sub and key not in declared:
            raise ValueError(f"unknown setting {ext_id}.{key}")
        if key in declared:
            sub[key] = _deepcopy_jsonable(declared[key])
        else:
            sub.pop(key, None)
        root[ext_id] = sub
        return sub.get(key)

    def get(self, path: Tuple[str, str]) -> Any:
        grp, key = path
        g = self._data.get(grp) if isinstance(self._data, dict) else None
        if not isinstance(g, dict):
            return None
        return g.get(key)

    def get_str(self, path: Tuple[str, str], default: str = "") -> str:
        v = self.get(path)
        s = str(v) if v is not None else ""
        s = s.strip()
        return s if s else default

    def get_bool(self, path: Tuple[str, str], default: bool = False) -> bool:
        v = self.get(path)
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return bool(v)
        if isinstance(v, str):
            return v.strip().lower() in ("1", "true", "yes", "y", "on")
        return default

    def get_int(self, path: Tuple[str, str], default: int = 0) -> int:
        v = self.get(path)
        try:
            if v is None:
                return int(default)
            return int(str(v).strip(), 10)
        except Exception:
            return int(default)

    def get_float(self, path: Tuple[str, str], default: float = 0.0) -> float:
        v = self.get(path)
        try:
            if v is None:
                return float(default)
            return float(str(v).strip())
        except Exception:
            return float(default)

    def set(self, path: Tuple[str, str], value: Any) -> None:
        grp, key = path
        if grp not in self._data or not isinstance(self._data.get(grp), dict):
            self._data[grp] = {}
        self._data[grp][key] = value

    def set_from_text(self, name: str, text: str) -> Any:
        """Set a setting from ``/set NAME VALUE`` text; returns the stored value. Raises ValueError."""
        value = parse_setting_value(name, text)
        self.set(resolve_setting_name(name), value)
        return value

    def reset(self, name: str) -> Any:
        """Put a setting back to its default; returns the default. Raises ValueError."""
        path = resolve_setting_name(name)
        if path is None:
            raise ValueError(f"unknown setting {name!r}")
        value = _deepcopy_jsonable(DEFAULT_SETTINGS[path[0]][path[1]])
        self.set(path, value)
        return value

    def changed_names(self) -> list:
        """Names of the settings whose value differs from the default."""
        return [
            setting_name(g, k)
            for g in SETTING_GROUPS
            for k, default in DEFAULT_SETTINGS[g].items()
            if self.get((g, k)) != default
        ]

    def apply_prefs(self, prefs: dict) -> list:
        """Load the settings groups of a prefs file. Returns the names it did not recognise."""
        unknown: list = []
        if not isinstance(prefs, dict):
            return unknown
        for group in SETTING_GROUPS:
            mapping = prefs.get(group)
            if not isinstance(mapping, dict):
                continue
            for key, value in mapping.items():
                if key not in DEFAULT_SETTINGS[group]:
                    unknown.append(f"{group}.{key}")
                elif value is not None:
                    self.set((group, key), value)
        ext_prefs = prefs.get("extensions")
        if isinstance(ext_prefs, dict):
            self.extensions_merge_from_prefs(ext_prefs)
        return unknown
