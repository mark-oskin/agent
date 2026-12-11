from __future__ import annotations

import difflib
import re
from typing import AbstractSet, Optional

from . import mcp_registry
from .plugins import (
    PLUGIN_TOOL_HANDLERS,
    PLUGIN_TOOLSETS,
    PLUGIN_TOOLSET_TRIGGERS,
    PLUGIN_TOOL_TO_TOOLSET,
    plugin_tool_entries,
    plugin_tools_for_toolset,
)


_WEB_SEARCH_TOOLS_PRIORITY: tuple[str, ...] = ("search_web",)


def preferred_web_search_tool(enabled_tools: Optional[AbstractSet[str]]) -> Optional[str]:
    """The web search tool to suggest, when one is enabled."""
    et = set(enabled_tools or ())
    for name in _WEB_SEARCH_TOOLS_PRIORITY:
        if name in et:
            return name
    return None


CORE_TOOL_ENTRIES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "search_web",
        "Web search (optionally fetching the top result pages)",
        ("web", "search", "web search", "internet search", "search+fetch"),
    ),
    ("fetch_page", "Fetch a web page", ("fetch", "download page", "get url")),
    ("run_command", "Run a shell command", ("shell", "bash", "run", "exec")),
    ("use_git", "Run a git operation", ("git", "git status", "git diff")),
    (
        "write_file",
        "Write or overwrite a file",
        ("write", "save file", "create file", "file write"),
    ),
    ("read_file", "Read a file", ("read", "cat", "open file", "slurp", "tail", "log tail")),
    ("edit_file", "Replace exact text in a file", ("edit", "str replace", "patch file")),
    (
        "grep",
        "Search files with a regex (ripgrep-like, Python re)",
        ("rg", "ripgrep", "code search", "search in repo", "find in files"),
    ),
    ("find_files", "Find files by name", ("find", "glob", "locate file", "find file")),
    (
        "list_directory",
        "List directory contents",
        ("ls", "dir", "list dir", "folder", "directory"),
    ),
    ("download_file", "Download a file from URL", ("download", "wget", "curl download")),
    (
        "replace_text",
        "Regex search-and-replace in a file",
        ("replace", "search replace", "sed"),
    ),
    ("call_python", "Run Python code in-process", ("python", "py", "eval", "code eval")),
    ("task_list", "Keep a checklist for multi-step work", ("tasks", "todo", "todo list", "checklist", "plan")),
    ("ask_user", "Ask the user a question mid-task", ("ask", "ask user", "question", "clarify")),
    (
        "session_command",
        "Run one of this agent's slash commands",
        ("session set", "set thinking", "configure session", "settings"),
    ),
)


# What each core tool does and when to use it. This is the single description of a core tool:
# it is sent as the native function ``description`` and, together with the parameter schema in
# ``agentlib/llm/tool_schemas.py``, rendered into the JSON-mode tool list and ``/tools describe``.
# Keep these short and free of parameter syntax (the schema carries parameters).
CORE_TOOL_DESCRIPTIONS: dict[str, str] = {
    "search_web": (
        "Search the web. Returns result titles, URLs and snippets. "
        "Use it for current or changing facts. "
        "Set fetch_top_n to also get the text of the top result pages."
    ),
    "fetch_page": "Fetch one or more web pages by URL and return their text.",
    "run_command": (
        "Run a shell command on the user's computer. "
        "Returns its output and exit code (0 means success). "
        "The shell stays open: cd and environment variables last for the next command. "
        "To work on another computer, run ssh HOST by itself; the commands after it then run "
        "on that computer, in a shell that stays open there, until you run exit. If the user gave "
        "a password for that login, pass it in password; do not use sshpass or expect."
    ),
    "use_git": "Run a git operation (status, log, diff, add, commit, push, pull or branch) in a repository.",
    "write_file": (
        "Create a file, or overwrite it, with the given content. Missing folders are created. "
        "To change part of an existing file, use edit_file instead."
    ),
    "read_file": (
        "Read a text file. A long file is returned in parts: the result says which lines were "
        "shown and which offset to use for the next part."
    ),
    "edit_file": (
        "Change part of a file by replacing an exact piece of text with new text. "
        "Copy old_text exactly from the file, including spaces and indentation. "
        "This is the normal way to edit code."
    ),
    "grep": (
        "Search inside files with a regular expression (Python re syntax). "
        "Returns matching lines as path:line:text."
    ),
    "find_files": (
        "Find files by name anywhere under a folder. Use it when you know part of a file's "
        "name but not where it is. To search inside files, use grep."
    ),
    "list_directory": "List the files and folders in a directory. Folders end with /.",
    "task_list": (
        "Keep a checklist for a job that needs several steps. Call it once at the start with "
        "the steps, then again each time a step is finished. Always send the whole list. "
        "Do not use it for a simple question or a one-step job."
    ),
    "ask_user": (
        "Ask the user a question and wait for their reply. Use it when you cannot "
        "continue without their answer, such as a choice only they can make. Ask one thing at a time. "
        "Do not ask about things you can find out with your other tools."
    ),
    "download_file": "Download a URL and save it to a file.",
    "replace_text": (
        "Replace text in a file using a regular expression (Python re syntax). "
        "Use it only for pattern-based changes; for an ordinary edit use edit_file."
    ),
    "call_python": (
        "Run Python code and return what it prints, plus the values of its variables. "
        "The code must be valid Python only: no shell commands and no prose."
    ),
    "session_command": (
        "Run one of this agent's own slash commands and return its output. "
        "Use it for questions about this session: /show model (model in use), /show models "
        "(models available), /show (settings changed from default), /show NAME (one setting, e.g. /show thinking), /tools (tools and whether each is on), /help. "
        "Change a setting with /set NAME VALUE, e.g. /set thinking high or /set streaming off. "
        "It cannot run /quit, /while or /skill run."
    ),
}


def core_tool_description(tool_id: str) -> str:
    """Description of a core tool, or empty string if unknown."""
    return str(CORE_TOOL_DESCRIPTIONS.get(str(tool_id or "").strip(), "") or "")


TOOL_ALIASES: dict[str, str] = {}


def canonicalize_user_tool_phrase(phrase: str) -> str:
    s = (phrase or "").strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = s.replace("-", "_")
    return s


def all_known_tools() -> frozenset[str]:
    from agentlib.llm.tool_schemas import SECOND_OPINION_TOOL_ID

    return frozenset(
        {tid for tid, _label, _aliases in CORE_TOOL_ENTRIES}
        | set(PLUGIN_TOOL_HANDLERS.keys())
        | set(mcp_registry.all_ids())
        | {SECOND_OPINION_TOOL_ID}
    )


def register_tool_aliases() -> None:
    TOOL_ALIASES.clear()
    for internal, _label, aliases in (*CORE_TOOL_ENTRIES, *plugin_tool_entries()):
        for phrase in (internal, *aliases):
            key = canonicalize_user_tool_phrase(phrase)
            if key:
                TOOL_ALIASES[key] = internal


def resolve_tool_token(phrase: str) -> Optional[str]:
    c = canonicalize_user_tool_phrase(phrase)
    if not c:
        return None
    if c in all_known_tools():
        return c
    return TOOL_ALIASES.get(c)


def normalize_tool_name(token: str) -> Optional[str]:
    return resolve_tool_token(token)


def _all_tool_name_suggestion_pool() -> list[str]:
    pool = set(all_known_tools())
    pool.update(TOOL_ALIASES.keys())
    pool.add("second_opinion")
    return sorted(pool)


def format_unknown_tool_hint(phrase: str) -> str:
    c = canonicalize_user_tool_phrase(phrase)
    lines = [f"Unknown tool {phrase!r}."]
    if c:
        near = difflib.get_close_matches(c, _all_tool_name_suggestion_pool(), n=4, cutoff=0.55)
        if near:
            bits = []
            for m in near:
                if m == "second_opinion":
                    bits.append("second_opinion (native tool when enabled in session)")
                    continue
                internal = resolve_tool_token(m) or m
                bits.append(f"{m} → {internal}" if m != internal else internal)
            lines.append("Did you mean: " + ", ".join(bits) + "?")
    lines.append("Run /tools (or --list-tools) for every tool and its id.")
    return "\n".join(lines)


def format_settings_tools_list(enabled_tools: AbstractSet[str]) -> str:
    lines = ["Core tools for this session (id in parentheses, use either):"]
    for internal, label, _aliases in CORE_TOOL_ENTRIES:
        on = "on" if internal in enabled_tools else "off"
        lines.append(f"  [{on}] {label}  ({internal})")
    mcp_ids = sorted(mcp_registry.all_ids())
    if mcp_ids:
        lines.append("")
        lines.append("MCP tools (this process; on by default per session, /mcp session off to opt out):")
        for tid in mcp_ids:
            on = "on" if tid in enabled_tools else "off"
            lines.append(f"  [{on}] {tid}")
    lines.append(
        "Enable/disable: /tools enable NAME, /tools disable NAME  "
        "(e.g. /tools enable web search)  or  -enable_tool shell"
    )
    lines.append(
        "Note: /skill run or the skill_auto_match_triggers setting may narrow tools per message; "
        "use /set verbose 1 to see the tools in effect for a turn."
    )
    return "\n".join(lines)


def route_active_toolsets_for_request(user_query: str, enabled_toolsets: AbstractSet[str]) -> set[str]:
    ets = {str(x).strip().lower() for x in (enabled_toolsets or set()) if str(x).strip()}
    if not ets:
        return set()
    if len(ets) == 1:
        return set(ets)
    q = (user_query or "").strip().lower()
    if not q:
        return set(ets)
    active: set[str] = set()
    for ts in sorted(ets):
        tr = PLUGIN_TOOLSET_TRIGGERS.get(ts) or []
        for one in tr:
            s = str(one).strip()
            if not s:
                continue
            if s.startswith("regex:"):
                pat = s[len("regex:") :].strip()
                if pat:
                    try:
                        if re.search(pat, q, flags=re.I):
                            active.add(ts)
                            break
                    except re.error:
                        continue
            else:
                if s.lower() in q:
                    active.add(ts)
                    break
    return active or set(ets)


def effective_enabled_tools_for_turn(
    *,
    base_enabled_tools: AbstractSet[str],
    enabled_toolsets: AbstractSet[str],
    user_query: str,
) -> frozenset[str]:
    base = set(base_enabled_tools or set())
    active_ts = route_active_toolsets_for_request(user_query, enabled_toolsets)
    for ts in active_ts:
        base.update(plugin_tools_for_toolset(ts))
    # MCP tools are per-session via ``enabled_tools``: sessions seed discovered ids by default
    # (``AgentSession.seed_mcp_tools_if_connected``) and can opt out with ``/mcp session off``.
    base = base & set(all_known_tools())
    return frozenset(base)


def describe_tool_call_contract(tool_id: str) -> str:
    tid = (tool_id or "").strip()
    if not tid:
        return "Unknown tool."
    if mcp_registry.is_mcp_tool(tid):
        doc = mcp_registry.prompt_doc(tid)
        out = [f"Tool: {tid} (MCP)"]
        if doc:
            out.append(doc)
        else:
            out.append("Contract: parameters JSON object per MCP inputSchema for this tool.")
        out.append("Returns: string (tool output)")
        return "\n".join(out)
    if tid in PLUGIN_TOOL_HANDLERS:
        ts = PLUGIN_TOOL_TO_TOOLSET.get(tid) or ""
        rec = PLUGIN_TOOLSETS.get(ts) or {}
        tools = rec.get("tools") if isinstance(rec, dict) else None
        td = None
        if isinstance(tools, list):
            for one in tools:
                if isinstance(one, dict) and str(one.get("id") or "").strip() == tid:
                    td = one
                    break
        desc = str((td or {}).get("description") or "").strip() if isinstance(td, dict) else ""
        aliases = (td or {}).get("aliases") if isinstance(td, dict) else None
        if not isinstance(aliases, (list, tuple)):
            aliases = ()
        params = (td or {}).get("params") if isinstance(td, dict) else None
        returns = str((td or {}).get("returns") or "").strip() if isinstance(td, dict) else ""
        out = [f"Tool: {tid} (plugin toolset {ts!r})"]
        if desc:
            out.append(f"Description: {desc}")
        if aliases:
            out.append("Aliases: " + ", ".join(str(a) for a in aliases))
        if isinstance(params, dict) and params:
            out.append("Parameters:")
            for k, v in params.items():
                out.append(f"  - {k}: {str(v).strip()}")
        else:
            out.append("Parameters: (tool-specific; accepts a JSON object in parameters)")
        out.append("Returns: " + (returns if returns else "string (tool output)"))
        return "\n".join(out)

    if tid in CORE_TOOL_DESCRIPTIONS:
        from agentlib.llm.tool_schemas import tool_parameters_text

        return (
            f"Tool: {tid} (core)\n"
            f"Description: {CORE_TOOL_DESCRIPTIONS[tid]}\n"
            f"Parameters: {tool_parameters_text(tid) or '(none)'}"
        )
    return "Unknown tool."

