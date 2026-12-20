"""JSON Schema tool definitions for native LLM tool-calling."""

from __future__ import annotations

from typing import AbstractSet, Any, Optional

from agentlib.tools.routing import CORE_TOOL_DESCRIPTIONS

SECOND_OPINION_TOOL_ID = "second_opinion"

# Core tools with hand-maintained native schemas.
NATIVE_CORE_TOOL_IDS: frozenset[str] = frozenset(
    {
        "search_web",
        "read_file",
        "edit_file",
        "run_command",
        "fetch_page",
        "write_file",
        "grep",
        "list_directory",
        "replace_text",
        "use_git",
        "call_python",
        "find_files",
        "task_list",
        "ask_user",
        "download_file",
        "session_command",
    }
)

# Back-compat alias used in docs/tests.
NATIVE_PHASE1_TOOL_IDS: frozenset[str] = frozenset(
    {
        "search_web",
        "read_file",
        "edit_file",
        "run_command",
        "fetch_page",
        "write_file",
        "grep",
        "list_directory",
        "replace_text",
    }
)

_CORE_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "search_web": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Web search terms (non-empty).",
            },
            "max_results": {
                "type": "integer",
                "description": "Number of results (1–30).",
                "minimum": 1,
                "maximum": 30,
            },
            "fetch_top_n": {
                "type": "integer",
                "description": (
                    "Also fetch the text of this many top result pages (1–10). "
                    "Long pages are cut to the parts that match the query."
                ),
                "minimum": 1,
                "maximum": 10,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    "read_file": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File path to read.",
            },
            "offset": {
                "type": "integer",
                "description": (
                    "First line to read (1 is the first line). "
                    "A negative number counts from the end: -20 reads the last 20 lines."
                ),
            },
            "limit": {
                "type": "integer",
                "description": "Most lines to return. Leave it out to get as much of the file as fits in one result.",
                "minimum": 1,
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    },
    "edit_file": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File path to edit.",
            },
            "old_text": {
                "type": "string",
                "description": "The exact text to replace. It must match one place in the file.",
            },
            "new_text": {
                "type": "string",
                "description": "The text to put in its place (empty to delete old_text).",
            },
            "replace_all": {
                "type": "boolean",
                "description": "Replace every occurrence instead of exactly one (default false).",
            },
        },
        "required": ["path", "old_text", "new_text"],
        "additionalProperties": False,
    },
    "run_command": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "Shell command to run.",
            },
            "timeout": {
                "type": "integer",
                "description": "Seconds to wait before stopping the command (default 60, max 600).",
                "minimum": 1,
                "maximum": 600,
            },
            "password": {
                "type": "string",
                "description": "Only with ssh HOST: the password for that login, when the user gave one.",
            },
        },
        "required": ["command"],
        "additionalProperties": False,
    },
    "fetch_page": {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "Single http(s) URL to fetch.",
            },
            "urls": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Multiple http(s) URLs to fetch (batch limit applies).",
            },
            "find": {
                "type": "string",
                "description": (
                    "What you are looking for on the page, in a few words. A long page is cut "
                    "to its opening plus the parts that match this."
                ),
            },
            "part": {
                "type": "integer",
                "description": (
                    "Read a long page in order: 1 for its first part, 2 for the next, and so on. "
                    "Use it with a single url when a result says the page was cut and you need all of it."
                ),
            },
        },
        "additionalProperties": False,
    },
    "write_file": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File path to write.",
            },
            "content": {
                "type": "string",
                "description": "Full file contents to write.",
            },
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    },
    "grep": {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Non-empty Python re regex to search for.",
            },
            "path": {
                "type": "string",
                "description": "File or directory to search (default .).",
            },
            "glob_pattern": {
                "type": "string",
                "description": "Glob filter when searching a directory (e.g. *.py).",
            },
            "max_matches": {
                "type": "integer",
                "description": "Maximum matching lines to return (default 200, max 5000).",
                "minimum": 1,
                "maximum": 5000,
            },
            "max_files": {
                "type": "integer",
                "description": "Maximum files to scan in a directory search (default 8000).",
                "minimum": 1,
            },
            "ignore_case": {
                "type": "boolean",
                "description": "Case-insensitive regex match.",
            },
        },
        "required": ["pattern"],
        "additionalProperties": False,
    },
    "find_files": {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": (
                    "File name pattern, for example *.py, test_* or config. "
                    "Include a folder to match the path, for example src/**/*.md."
                ),
            },
            "path": {
                "type": "string",
                "description": "Folder to search in (default: the working directory).",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of files to list (default 200).",
                "minimum": 1,
            },
        },
        "required": ["pattern"],
        "additionalProperties": False,
    },
    "task_list": {
        "type": "object",
        "properties": {
            "tasks": {
                "type": "array",
                "description": "Every task in order, each with its current status.",
                "items": {
                    "type": "object",
                    "properties": {
                        "task": {"type": "string", "description": "What to do, in a few words."},
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "done"],
                            "description": "pending, in_progress or done.",
                        },
                    },
                    "required": ["task", "status"],
                },
            },
        },
        "required": ["tasks"],
        "additionalProperties": False,
    },
    "ask_user": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question, written so the user can answer in a few words.",
            },
        },
        "required": ["question"],
        "additionalProperties": False,
    },
    "list_directory": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Directory path to list.",
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    },
    "replace_text": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File path to edit.",
            },
            "pattern": {
                "type": "string",
                "description": "Python re regex to find.",
            },
            "replacement": {
                "type": "string",
                "description": "Replacement text (may use regex backrefs).",
            },
            "replace_all": {
                "type": "boolean",
                "description": "Replace all matches (default true).",
            },
        },
        "required": ["path", "pattern", "replacement"],
        "additionalProperties": False,
    },
    "use_git": {
        "type": "object",
        "properties": {
            "op": {
                "type": "string",
                "description": "Git operation: status, log, diff, add, commit, push, pull, or branch.",
            },
            "worktree": {"type": "string", "description": "Repository path."},
            "message": {"type": "string", "description": "Commit message (for commit)."},
            "remote": {"type": "string", "description": "Remote name (for push/pull)."},
            "branch": {"type": "string", "description": "Branch name (for push/pull/branch)."},
            "staged": {"type": "boolean", "description": "Staged diff only (for diff)."},
            "paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Paths for git add.",
            },
        },
        "required": ["op"],
        "additionalProperties": False,
    },
    "call_python": {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Syntactically valid Python source to execute.",
            },
            "globals": {
                "type": "object",
                "description": "Extra global variables for the code.",
            },
        },
        "required": ["code"],
        "additionalProperties": False,
    },
    "session_command": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "One slash command, e.g. /show model.",
            },
        },
        "required": ["command"],
        "additionalProperties": False,
    },
    "download_file": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "Source URL."},
            "path": {"type": "string", "description": "Destination file path."},
        },
        "required": ["url", "path"],
        "additionalProperties": False,
    },
    SECOND_OPINION_TOOL_ID: {
        "type": "object",
        "properties": {
            "draft_answer": {
                "type": "string",
                "description": "Your best draft answer for the user so far.",
            },
            "rationale": {
                "type": "string",
                "description": "Why you want an independent review before finalizing.",
            },
        },
        "required": ["draft_answer", "rationale"],
        "additionalProperties": False,
    },
}


def core_tool_parameters_schema(tool_id: str) -> Optional[dict[str, Any]]:
    """Return JSON Schema for a core tool's parameters, or None."""
    return _CORE_TOOL_SCHEMAS.get(tool_id)


def _generic_object_schema(*, description: str = "") -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "additionalProperties": True}
    if description:
        schema["description"] = description
    return schema


def plugin_parameters_schema(tool_id: str) -> Optional[dict[str, Any]]:
    """Build a JSON Schema for a plugin tool from its TOOLSET metadata."""
    from agentlib.tools.plugins import PLUGIN_TOOLSETS

    tid = (tool_id or "").strip()
    if not tid:
        return None
    for ts in PLUGIN_TOOLSETS.values():
        tools = ts.get("tools") if isinstance(ts, dict) else None
        if not isinstance(tools, list):
            continue
        for td in tools:
            if not isinstance(td, dict) or str(td.get("id") or "").strip() != tid:
                continue
            custom = td.get("parameters_schema")
            if isinstance(custom, dict):
                return custom
            params = td.get("params")
            if isinstance(params, dict) and params:
                properties: dict[str, Any] = {}
                required: list[str] = []
                for key, desc in params.items():
                    ds = str(desc or "")
                    properties[str(key)] = {
                        "type": "string",
                        "description": ds or str(key),
                    }
                    if "optional" not in ds.lower():
                        required.append(str(key))
                schema: dict[str, Any] = {
                    "type": "object",
                    "properties": properties,
                    "additionalProperties": True,
                }
                if required:
                    schema["required"] = required
                return schema
            return _generic_object_schema(description=str(td.get("description") or tid))
    return None


def mcp_parameters_schema(tool_id: str) -> Optional[dict[str, Any]]:
    from agentlib.tools import mcp_registry

    schema = mcp_registry.parameters_schema(tool_id)
    if isinstance(schema, dict):
        return schema
    return None


def tool_parameters_schema(tool_id: str) -> Optional[dict[str, Any]]:
    """Native schema for any known tool id (core, plugin, MCP, second_opinion)."""
    tid = (tool_id or "").strip()
    if not tid:
        return None
    schema = core_tool_parameters_schema(tid)
    if schema is None:
        schema = plugin_parameters_schema(tid)
    if schema is None:
        schema = mcp_parameters_schema(tid)
    return _well_formed_parameters(schema)


def _well_formed_parameters(schema: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """An object schema that always has a ``properties`` object.

    A tool that takes no arguments is often written ``{"type": "object"}`` (MCP servers do
    this). Models whose chat template comes from the GGUF file reject the whole request for
    that: Ollama answers 500 "properties must be an object".
    """
    if schema is None:
        return None
    props = schema.get("properties")
    if schema.get("type") == "object" and isinstance(props, dict):
        return schema
    fixed = dict(schema)
    fixed["type"] = "object"
    fixed["properties"] = props if isinstance(props, dict) else {}
    if not isinstance(fixed.get("required"), list):
        fixed.pop("required", None)
    return fixed


def tool_has_native_schema(tool_id: str) -> bool:
    return tool_parameters_schema(tool_id) is not None


def native_tool_ids_for_enabled(
    enabled_tools: Optional[AbstractSet[str]],
    *,
    include_second_opinion: bool = False,
) -> frozenset[str]:
    """Tool ids that will be sent on the Ollama ``tools`` API for this session."""
    et = set(enabled_tools or ())
    out: set[str] = set()
    for tid in et:
        if tool_has_native_schema(tid):
            out.add(tid)
    if include_second_opinion:
        out.add(SECOND_OPINION_TOOL_ID)
    return frozenset(out)


SECOND_OPINION_DESCRIPTION = (
    "Ask a second model to review your draft answer before you give it to the user. "
    "Use it for answers where a mistake would matter."
)


def _plugin_tool_record(tool_id: str) -> Optional[dict]:
    from agentlib.tools.plugins import PLUGIN_TOOLSETS

    for ts in PLUGIN_TOOLSETS.values():
        tools = ts.get("tools") if isinstance(ts, dict) else None
        if not isinstance(tools, list):
            continue
        for td in tools:
            if isinstance(td, dict) and str(td.get("id") or "").strip() == tool_id:
                return td
    return None


def tool_description(tool_id: str) -> str:
    """What a tool does, without parameter syntax (native function ``description``)."""
    tid = (tool_id or "").strip()
    if tid == SECOND_OPINION_TOOL_ID:
        return SECOND_OPINION_DESCRIPTION
    if tid in CORE_TOOL_DESCRIPTIONS:
        return CORE_TOOL_DESCRIPTIONS[tid]
    td = _plugin_tool_record(tid)
    if td is not None:
        return str(td.get("description") or "").strip() or tid
    from agentlib.tools import mcp_registry

    doc = mcp_registry.prompt_doc(tid)
    return str(doc).split("\n", 1)[0].strip() if doc else tid


def tool_parameters_text(tool_id: str) -> str:
    """One-line parameter summary rendered from the tool's JSON Schema (required first)."""
    schema = tool_parameters_schema(tool_id)
    props = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(props, dict) or not props:
        return ""
    required = [str(x) for x in (schema.get("required") or [])]
    names = [n for n in required if n in props] + [n for n in props if n not in required]
    bits: list[str] = []
    for name in names:
        spec = props.get(name) if isinstance(props.get(name), dict) else {}
        typ = str(spec.get("type") or "value")
        opt = "" if name in required else ", optional"
        desc = str(spec.get("description") or "").strip().rstrip(".")
        bits.append(f"{name} ({typ}{opt})" + (f": {desc}" if desc else ""))
    return "; ".join(bits) + "."


def tool_prompt_doc(tool_id: str) -> str:
    """Tool-list line for prompts that describe tools in text (JSON tool-call mode).

    Core tools are rendered from their description + schema. A plugin's ``prompt_doc`` and an
    MCP server's prompt line are used as written.
    """
    tid = (tool_id or "").strip()
    if tid != SECOND_OPINION_TOOL_ID and tid not in CORE_TOOL_DESCRIPTIONS:
        from agentlib.tools import mcp_registry
        from agentlib.tools.plugins import plugin_tool_prompt_doc

        custom = plugin_tool_prompt_doc(tid) or mcp_registry.prompt_doc(tid)
        if custom:
            return custom
    params = tool_parameters_text(tid)
    line = f"{tid}: {tool_description(tid)}"
    return f"{line} Parameters: {params}" if params else line


def ollama_function_tool_definition(tool_id: str) -> Optional[dict[str, Any]]:
    """Build one OpenAI/Ollama-style tool entry for ``tool_id``."""
    params = tool_parameters_schema(tool_id)
    if params is None:
        return None
    return {
        "type": "function",
        "function": {
            "name": tool_id,
            "description": tool_description(tool_id),
            "parameters": params,
        },
    }


def ollama_tools_for_enabled(
    enabled_tools: Optional[AbstractSet[str]],
    *,
    include_second_opinion: bool = False,
) -> list[dict[str, Any]]:
    """Build Ollama ``tools`` list for session-enabled tools that have native schemas."""
    native_ids = native_tool_ids_for_enabled(
        enabled_tools, include_second_opinion=include_second_opinion
    )
    out: list[dict[str, Any]] = []
    for tid in sorted(native_ids):
        entry = ollama_function_tool_definition(tid)
        if entry is not None:
            out.append(entry)
    return out


def tool_transport_label(tool_id: str, transport: str) -> str:
    """Short tag for logs, e.g. ``[native] search_web``."""
    tid = (tool_id or "?").strip() or "?"
    kind = (transport or "json").strip().lower()
    return f"[{kind}] {tid}"


def tool_transport_uses_native(*, tool_call_mode: str, primary_profile=None) -> bool:
    """True when agent turns should use Ollama native ``tools`` (not JSON-in-content)."""
    from agentlib.prompts import use_native_tool_prompt

    return use_native_tool_prompt(tool_call_mode=tool_call_mode, primary_profile=primary_profile)


def tool_call_only_nudge(*, tool_call_mode: str, primary_profile=None) -> str:
    """Short suffix for gates where the model must call a tool instead of answering."""
    if tool_transport_uses_native(tool_call_mode=tool_call_mode, primary_profile=primary_profile):
        return "Call the tool now."
    return "Respond with a JSON tool_call only."


def _native_mode(*, tool_call_mode: str, primary_profile=None) -> bool:
    return tool_transport_uses_native(tool_call_mode=tool_call_mode, primary_profile=primary_profile)


# The messages below are sent to the model when its last reply could not be used. Native-mode
# wording never spells out the JSON tool-call shape: showing a small model the format it must
# not write makes it write it.

def invalid_agent_response_user_content(*, tool_call_mode: str, primary_profile=None) -> str:
    """Nudge when the model response could not be read as an answer or a tool call."""
    if _native_mode(tool_call_mode=tool_call_mode, primary_profile=primary_profile):
        return (
            "Your last message could not be used. "
            "Either call one of your tools, or reply to the user in plain text."
        )
    return (
        "Your last message was not valid JSON for this agent. Reply with one JSON object: "
        '{"action":"tool_call","tool":"TOOL_NAME","parameters":{...}} or '
        '{"action":"answer","answer":"..."}.'
    )


def truncated_json_recovery_user_content(*, tool_call_mode: str, primary_profile=None) -> str:
    if _native_mode(tool_call_mode=tool_call_mode, primary_profile=primary_profile):
        return "Your last message was cut off. Send it again in full: call a tool, or reply in plain text."
    return (
        "Your last message was cut off (the JSON object was not closed). "
        "Send it again as one complete JSON object and nothing else."
    )


def malformed_tool_call_user_content(*, tool_call_mode: str, primary_profile=None) -> str:
    if _native_mode(tool_call_mode=tool_call_mode, primary_profile=primary_profile):
        return (
            "Your last message was a tool call written as text, and it was not valid, so nothing "
            "was run. Make the tool call again, or reply to the user in plain text."
        )
    return (
        "Your last message was a tool call but its JSON was not valid, so nothing was run. "
        "Send it again as one valid JSON object and nothing else: "
        '{"action":"tool_call","tool":"TOOL_NAME","parameters":{"name":"value"}}. '
        "Check that every brace and quote is closed."
    )


def garbled_answer_user_content(*, tool_call_mode: str, primary_profile=None) -> str:
    if _native_mode(tool_call_mode=tool_call_mode, primary_profile=primary_profile):
        return (
            "Your last reply was a broken code fragment, not something the user can read. "
            "Reply in plain text with the full script or explanation. "
            "To run Python instead, call call_python with valid Python code only."
        )
    return (
        "Your last reply was a broken code fragment, not something the user can read. "
        'Reply with {"action":"answer","answer":"..."} where answer is the full script or explanation '
        "as plain text with real line breaks. "
        "To run Python instead, the call_python code parameter must be valid Python only."
    )


def missing_answer_field_user_content(*, tool_call_mode: str, primary_profile=None) -> str:
    if _native_mode(tool_call_mode=tool_call_mode, primary_profile=primary_profile):
        return "Your last message had no answer text. Reply to the user in plain text."
    return (
        'Your last message had "action":"answer" but no answer text. '
        'Reply with {"action":"answer","answer":"..."} with your reply in the answer string.'
    )


def deliverable_full_document_user_content(*, tool_call_mode: str, primary_profile=None) -> str:
    tail = (
        "then reply in plain text with the FULL document"
        if _native_mode(tool_call_mode=tool_call_mode, primary_profile=primary_profile)
        else "then put the FULL document text in the answer string"
    )
    return (
        "Your answer is too short to be the document the user asked for. "
        f"Use read_file to load the file you wrote, {tail}. "
        "If the file itself is too short, expand it with write_file and read it again."
    )


def second_opinion_missing_rationale_user_content(*, tool_call_mode: str, primary_profile=None) -> str:
    return f"The {SECOND_OPINION_TOOL_ID} tool needs both draft_answer and a non-empty rationale. Call it again with both."


def second_opinion_unavailable_user_content(*, tool_call_mode: str, primary_profile=None) -> str:
    return "A second opinion is not available in this session. Give the user your final answer now."


def second_opinion_limit_user_content(*, tool_call_mode: str, primary_profile=None) -> str:
    return "The second-opinion limit for this session is reached. Give the user your final answer now."


def web_search_required_user_content(
    tool_name: str,
    suggested_query: str,
    *,
    tool_call_mode: str,
    primary_profile=None,
    lead_in: str = "Before answering",
) -> str:
    """Message injected when web verification is required before answering."""
    q = (suggested_query or "").strip()
    tool = (tool_name or "search_web").strip()
    nudge = tool_call_only_nudge(tool_call_mode=tool_call_mode, primary_profile=primary_profile)
    return f'{lead_in}, check the web: call {tool}. Suggested query: "{q}". {nudge}'
