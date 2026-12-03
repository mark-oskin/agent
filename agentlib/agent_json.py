"""Parse model output into agent JSON dicts (tool_call / answer / router shapes)."""

from __future__ import annotations

import json
import re
from contextvars import ContextVar
from dataclasses import dataclass
from typing import AbstractSet, Callable, FrozenSet, Optional, Tuple

from agentlib.tools.python_validate import (
    CALL_PYTHON_SHOWN_AS_TEXT_NOTE,
    answer_looks_like_garbled_tool_output,
    call_python_code_rejected_reason,
)

# Per-turn scratch state. ContextVars (not module globals) so concurrent agent turns on
# different threads (agent_tui lanes, embedders) cannot read each other's values.
_PARSE_RECOVERY_NOTE: ContextVar[Optional[str]] = ContextVar("_agent_json_parse_note", default=None)
# (tool_id, "native"|"json")
_LAST_TOOL_TRANSPORT: ContextVar[Optional[Tuple[str, str]]] = ContextVar(
    "_agent_json_tool_transport", default=None
)


def consume_last_json_parse_note() -> Optional[str]:
    """Return and clear the last JSON parse recovery/diagnostic message, if any."""
    n = _PARSE_RECOVERY_NOTE.get()
    _PARSE_RECOVERY_NOTE.set(None)
    return n


def _record_parse_recovery(note: str) -> None:
    _PARSE_RECOVERY_NOTE.set(note)


def consume_last_tool_transport() -> Optional[Tuple[str, str]]:
    """Return and clear (tool_id, transport) from the last ``message_to_agent_json_text`` call."""
    n = _LAST_TOOL_TRANSPORT.get()
    _LAST_TOOL_TRANSPORT.set(None)
    return n


def _record_tool_transport(tool_id: str, transport: str) -> None:
    tid = (tool_id or "").strip() or "?"
    kind = (transport or "json").strip().lower()
    _LAST_TOOL_TRANSPORT.set((tid, "native" if kind == "native" else "json"))


def _maybe_record_json_tool_transport(raw: str, deps: AgentJsonDeps) -> None:
    """If ``raw`` parses to a tool_call, record json transport (content/thinking path)."""
    if not raw or not raw.strip().startswith("{"):
        return
    try:
        d = json.loads(raw)
    except json.JSONDecodeError:
        best = best_agent_dict_from_text(raw, deps.all_known_tools())
        if not best:
            return
        d = best
    if not isinstance(d, dict):
        return
    tool = d.get("tool")
    action = d.get("action")
    known = deps.all_known_tools()
    if action == "tool_call" and tool:
        _record_tool_transport(str(tool), "json")
    elif action in known:
        _record_tool_transport(str(action), "json")
    else:
        inferred = infer_tool_call_from_bare_args(d, known)
        if inferred and inferred.get("tool"):
            _record_tool_transport(str(inferred["tool"]), "json")


_AGENT_TOP_LEVEL_PARAM_KEYS = frozenset(
    {
        "query",
        "url",
        "command",
        "path",
        "content",
        "lines",
        "pattern",
        "replacement",
        "replace_all",
        "code",
        "globals",
        "op",
        "operation",
        "worktree",
        "message",
        "remote",
        "branch",
        "staged",
        "paths",
        "m",
        "n",
        "max_results",
        "max",
        "num_results",
        "limit",
        "script",
    }
)


@dataclass(frozen=True)
class AgentJsonDeps:
    """Callbacks supplied by the host (agent.py wiring) for tool sets and param normalization."""

    all_known_tools: Callable[[], FrozenSet[str]]
    coerce_enabled_tools: Callable[[Optional[AbstractSet[str]]], AbstractSet[str]]
    merge_tool_param_aliases: Callable[[str, dict], dict]


def clean_json_response(resp_text):
    if resp_text is None:
        return ""
    try:
        start = resp_text.index("{")
        return resp_text[start:]
    except Exception:
        return resp_text


def iter_balanced_brace_objects(text: str):
    """Yield `{...}` spans with brace depth matching outside of JSON strings (double-quoted)."""
    depth = 0
    start = -1
    in_str = False
    escape = False
    for i, c in enumerate(text):
        if escape:
            escape = False
            continue
        if in_str:
            if c == "\\":
                escape = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
            continue
        if c == "{":
            if depth == 0:
                start = i
            depth += 1
        elif c == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    yield text[start : i + 1]
                    start = -1


def normalize_unicode_json_quotes(s: str) -> str:
    """Map common Unicode “smart” double quotes to ASCII so delimiters parse as JSON."""
    if not s:
        return s
    trans = str.maketrans(
        {
            "\u201c": '"',
            "\u201d": '"',
            "\u201e": '"',
            "\u2033": '"',
            "\uff02": '"',
        }
    )
    return s.translate(trans)


def escape_controls_inside_json_strings(s: str) -> str:
    """
    RFC 8259 forbids literal ASCII control characters inside JSON strings.
    Many LLMs emit literal newlines/tabs inside \"answer\" values anyway — escape them so json.loads succeeds.
    Tracks double-quoted regions using the same rules as iter_balanced_brace_objects.
    """
    if not s:
        return s
    out: list[str] = []
    in_str = False
    escape = False
    for c in s:
        if escape:
            escape = False
            out.append(c)
            continue
        if in_str:
            if c == "\\":
                escape = True
                out.append(c)
                continue
            if c == '"':
                in_str = False
                out.append(c)
                continue
            o = ord(c)
            if o < 32:
                if c == "\n":
                    out.append("\\n")
                elif c == "\r":
                    out.append("\\r")
                elif c == "\t":
                    out.append("\\t")
                elif c == "\f":
                    out.append("\\f")
                elif c == "\b":
                    out.append("\\b")
                else:
                    out.append("\\u%04x" % o)
                continue
            out.append(c)
            continue
        if c == '"':
            in_str = True
        out.append(c)
    return "".join(out)


def fallback_extract_answer_field(raw: str) -> Optional[str]:
    """
    Last resort when JSON is too broken to parse: scan for \"answer\"\\s*:\\s*\" and read a
    double-quoted string with standard JSON-style escapes (handles embedded quotes and newlines badly; good enough).
    """
    text = normalize_unicode_json_quotes(raw.strip())
    # Avoid scraping unrelated JSON fragments that mention "answer" as a word or nested keys.
    if not re.search(r'"action"\s*:\s*"answer"', text):
        return None
    m = re.search(r'"answer"\s*:\s*"', text)
    if not m:
        return None
    i = m.end()
    buf: list[str] = []
    escape = False
    while i < len(text):
        c = text[i]
        if escape:
            escape = False
            # Map common JSON escapes back to literal text for the answer we return.
            if c == "n":
                buf.append("\n")
            elif c == "r":
                buf.append("\r")
            elif c == "t":
                buf.append("\t")
            elif c == '"':
                buf.append('"')
            elif c == "\\":
                buf.append("\\")
            elif c == "/":
                buf.append("/")
            elif c == "f":
                buf.append("\f")
            elif c == "b":
                buf.append("\b")
            elif c == "u":
                hex_part = text[i + 1 : i + 5]
                if len(hex_part) == 4 and all(ch in "0123456789abcdefABCDEF" for ch in hex_part):
                    buf.append(chr(int(hex_part, 16)))
                    i += 4
                elif len(hex_part) < 4 and allow_unterminated:
                    # The escape is still arriving: stop before it, so streamed text only grows.
                    break
                else:
                    buf.append("\\")
                    buf.append(c)
            else:
                buf.append("\\")
                buf.append(c)
            i += 1
            continue
        if c == "\\":
            escape = True
            i += 1
            continue
        if c == '"':
            return "".join(buf)
        buf.append(c)
        i += 1
    return None


_STREAM_ANSWER_UNTERMINATED_SENTINELS = (
    '"},{"action"',
    '"},{"tool"',
    '"}',
)


def _read_json_quoted_string_body(
    text: str, start: int, *, allow_unterminated: bool
) -> Optional[str]:
    """Read a JSON string body starting at ``start`` (first char inside quotes)."""
    i = start
    buf: list[str] = []
    escape = False
    while i < len(text):
        c = text[i]
        if escape:
            escape = False
            if c == "n":
                buf.append("\n")
            elif c == "r":
                buf.append("\r")
            elif c == "t":
                buf.append("\t")
            elif c == '"':
                buf.append('"')
            elif c == "\\":
                buf.append("\\")
            elif c == "/":
                buf.append("/")
            elif c == "f":
                buf.append("\f")
            elif c == "b":
                buf.append("\b")
            elif c == "u":
                hex_part = text[i + 1 : i + 5]
                if len(hex_part) == 4 and all(ch in "0123456789abcdefABCDEF" for ch in hex_part):
                    buf.append(chr(int(hex_part, 16)))
                    i += 4
                elif len(hex_part) < 4 and allow_unterminated:
                    # The escape is still arriving: stop before it, so streamed text only grows.
                    break
                else:
                    buf.append("\\")
                    buf.append(c)
            else:
                buf.append("\\")
                buf.append(c)
            i += 1
            continue
        if c == "\\":
            escape = True
            i += 1
            continue
        if c == '"':
            return "".join(buf)
        buf.append(c)
        i += 1
    if allow_unterminated and buf:
        joined = "".join(buf)
        for marker in _STREAM_ANSWER_UNTERMINATED_SENTINELS:
            pos = joined.find(marker)
            if pos >= 0:
                return joined[:pos]
        return joined
    return None


def _extract_json_string_field(
    raw: str,
    field: str,
    *,
    allow_unterminated: bool = False,
    use_last: bool = False,
) -> Optional[str]:
    """
    Scan for ``"field": "`` and read a JSON double-quoted string body with escape handling
    (same rules as ``fallback_extract_answer_field``). Returns None if not found or unterminated,
    unless ``allow_unterminated`` is True (then returns the partial string at EOF).
    """
    text = normalize_unicode_json_quotes(raw.strip())
    pat = re.compile(r'"' + re.escape(field) + r'"\s*:\s*"')
    matches = list(pat.finditer(text))
    if not matches:
        return None
    m = matches[-1] if use_last else matches[0]
    return _read_json_quoted_string_body(text, m.end(), allow_unterminated=allow_unterminated)


def fallback_extract_run_applescript_field(raw: str) -> Optional[dict]:
    """
    When JSON is invalid but the model clearly intended ``run_applescript``, recover ``script``
    from a ``"script": "…"`` span (handles broken outer JSON if the script string itself is well-formed).
    """
    text = normalize_unicode_json_quotes(raw.strip())
    if not (
        re.search(r'"action"\s*:\s*"run_applescript"', text)
        or re.search(r'"tool"\s*:\s*"run_applescript"', text)
    ):
        return None
    extracted = _extract_json_string_field(text, "script")
    if extracted is None or not extracted.strip():
        return None
    _record_parse_recovery(
        "Recovered run_applescript from malformed JSON (script extracted via string scanner)."
    )
    return {"action": "tool_call", "tool": "run_applescript", "parameters": {"script": extracted}}


def fallback_extract_write_file_field(raw: str) -> Optional[dict]:
    """
    When JSON is invalid or truncated mid-string, recover ``write_file`` by scanning for
    ``path`` and ``content`` string fields (content may be unterminated at EOF).
    """
    text = normalize_unicode_json_quotes(raw.strip())
    if not (
        re.search(r'"action"\s*:\s*"write_file"', text)
        or re.search(r'"tool"\s*:\s*"write_file"', text)
    ):
        return None
    path = _extract_json_string_field(text, "path", allow_unterminated=False)
    if path is None or not str(path).strip():
        return None
    content = _extract_json_string_field(text, "content", allow_unterminated=True)
    if content is None:
        return None
    _record_parse_recovery(
        "Recovered write_file from malformed or truncated JSON (file body may be incomplete if output was cut off)."
    )
    return {"action": "tool_call", "tool": "write_file", "parameters": {"path": path, "content": content}}


def _repair_call_python_code(code: str) -> str:
    """Fix rare JSON-recovery artifacts in model-emitted Python source."""
    if not code:
        return code
    return code.replace("\\le:", "\n            ")


def fallback_extract_call_python_field(raw: str) -> Optional[dict]:
    """
    When JSON is invalid but the model clearly intended ``call_python``, recover ``code``
    from a ``"code": "…"`` span (handles broken outer JSON if the code string is readable).
    """
    text = normalize_unicode_json_quotes(raw.strip())
    if not (
        re.search(r'"action"\s*:\s*"call_python"', text)
        or re.search(r'"tool"\s*:\s*"call_python"', text)
        or re.search(r'"action"\s*:\s*"tool_call"[^}]*"tool"\s*:\s*"call_python"', text)
    ):
        return None
    extracted = _extract_json_string_field(text, "code", allow_unterminated=True)
    if extracted is None or not extracted.strip():
        return None
    code = _repair_call_python_code(extracted)
    if call_python_code_rejected_reason(code):
        return None
    _record_parse_recovery(
        "Recovered call_python from malformed JSON (code extracted via string scanner)."
    )
    return {"action": "tool_call", "tool": "call_python", "parameters": {"code": code}}


def trailing_brace_repair_candidates(s: str) -> list[str]:
    """Extra closing braces/lines models append after an otherwise complete JSON object."""
    t = s.strip()
    out: list[str] = []
    if t.endswith("}}"):
        out.append(t[:-1])
    lines = t.splitlines()
    while len(lines) > 1 and lines[-1].strip() == "}":
        candidate = "\n".join(lines[:-1]).rstrip()
        if candidate and candidate not in out:
            out.append(candidate)
        lines = lines[:-1]
    return out


def _looks_like_code_not_json(text: str) -> bool:
    """True when a leading ``{`` is likely Python/code, not a JSON object."""
    t = text.strip()
    if not t.startswith("{"):
        return False
    if answer_looks_like_garbled_tool_output(t):
        return False
    if re.match(r'^\{\s*"', t):
        return False
    code_signals = (
        "def ",
        "import ",
        "except ",
        "if __name__",
        "print(",
        "class ",
        "for ",
        "while ",
        "return ",
        "elif ",
        "else:",
        "sys.",
        "\n    ",
    )
    return any(s in t for s in code_signals)


def try_json_loads_object(s: str):
    """Parse a JSON object string; apply light repairs for common model mistakes."""
    if not s or not s.strip():
        return None
    s = s.strip()

    variants = [
        s,
        normalize_unicode_json_quotes(s),
        escape_controls_inside_json_strings(s),
        escape_controls_inside_json_strings(normalize_unicode_json_quotes(s)),
    ]
    for base in list(variants):
        variants.extend(trailing_brace_repair_candidates(base))
    seen = set()
    uniq_variants = []
    for v in variants:
        if v not in seen:
            seen.add(v)
            uniq_variants.append(v)

    for cand in uniq_variants:
        fixes = (
            cand,
            re.sub(r",\s*}", "}", cand),
            re.sub(r",\s*]", "]", cand),
        )
        for fix in fixes:
            try:
                v = json.loads(fix)
                if isinstance(v, dict):
                    return v
            except json.JSONDecodeError:
                continue

    wf = fallback_extract_write_file_field(s)
    if wf is not None:
        return wf

    cp = fallback_extract_call_python_field(s)
    if cp is not None:
        return cp

    extracted = fallback_extract_answer_field(normalize_unicode_json_quotes(s))
    if extracted is not None and extracted.strip():
        return {"action": "answer", "answer": extracted}

    apple = fallback_extract_run_applescript_field(s)
    if apple is not None:
        return apple

    return None


def best_agent_dict_from_text(text: str, known_tools: FrozenSet[str]) -> Optional[dict]:
    """
    Find the best JSON object in mixed prose: prefer dicts with 'action',
    then dicts whose tool name is known.
    """
    if not text or not text.strip():
        return None
    candidates = []
    for span in iter_balanced_brace_objects(text):
        parsed = try_json_loads_object(span)
        if isinstance(parsed, dict):
            candidates.append(parsed)
    if not candidates:
        return None

    def score(d: dict) -> tuple:
        action = d.get("action")
        tool = d.get("tool") or (action if action in known_tools else None)
        has_action = 1 if action else 0
        known_tool = 1 if tool in known_tools else 0
        tool_call_shape = 1 if action == "tool_call" and tool in known_tools else 0
        script_ok = 0
        if tool == "run_applescript":
            p = d.get("parameters")
            if isinstance(p, dict) and str(p.get("script", "")).strip():
                script_ok = 1
            elif str(d.get("script", "")).strip():
                script_ok = 1
        return (tool_call_shape + script_ok, known_tool, has_action)

    candidates.sort(key=score, reverse=True)
    return candidates[0]


def extract_json_object_from_text(text: str, deps: AgentJsonDeps) -> Optional[str]:
    """If the model buried JSON in prose/thinking, pull out the best object span."""
    best = best_agent_dict_from_text(text, deps.all_known_tools())
    if not best:
        return None
    try:
        return json.dumps(best)
    except (TypeError, ValueError):
        return None


_SALVAGE_TOOL = re.compile(r"""["']?tool["']?\s*[:=]\s*["']([A-Za-z0-9_\-]+)["']""")
_SALVAGE_PAIR = re.compile(
    r""""?([A-Za-z_][A-Za-z0-9_\-]*)"?\s*:\s*("(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?|true|false|null)"""
)
MALFORMED_TOOL_CALL_KEY = "_malformed_tool_call"


def looks_like_tool_call_attempt(text: str, known_tools: FrozenSet[str]) -> bool:
    """True when unparseable model output was plainly meant as a tool call, not an answer."""
    t = (text or "").strip()
    if "{" not in t[:200]:
        return False
    head = t[: 400]
    if re.search(r"""["']action["']?\s*[:=]\s*["']?tool_call""", head):
        return True
    m = _SALVAGE_TOOL.search(head)
    return bool(m and m.group(1) in known_tools and t.lstrip("`json \n").startswith("{"))


def salvage_broken_tool_call(text: str, known_tools: FrozenSet[str]) -> Optional[dict]:
    """Recover a tool call whose JSON is damaged (a missing brace or quote) but whose content is clear.

    Deliberately narrow, because a wrong guess would run a tool with wrong arguments: the tool
    must be known, every recovered parameter must be one the tool declares, every required
    parameter must be present, and nothing but punctuation may be left over. Anything else
    returns None and the caller asks the model to send the call again.
    """
    from agentlib.llm.tool_schemas import tool_parameters_schema

    t = (text or "").strip()
    if len(t) > 4000:
        return None
    m = _SALVAGE_TOOL.search(t)
    if not m or m.group(1) not in known_tools:
        return None
    tool = m.group(1)
    schema = tool_parameters_schema(tool)
    props = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(props, dict):
        return None
    k = re.search(r"""["']?(parameters|arguments|args)["']?\s*:""", t)
    body = t[k.end() :] if k else ""
    params: dict = {}
    for pm in _SALVAGE_PAIR.finditer(body):
        try:
            params[pm.group(1)] = json.loads(pm.group(2))
        except ValueError:
            return None
    leftover = _SALVAGE_PAIR.sub("", body)
    if re.search(r"[^\s{}\[\],:\"'`]", leftover):
        return None  # something we could not account for (nested value, broken string, ...)
    if any(key not in props for key in params):
        return None
    if any(req not in params for req in (schema.get("required") or [])):
        return None
    return {"action": "tool_call", "tool": tool, "parameters": params}


def parse_tool_arguments(arguments):
    """Normalize tool `arguments` from Ollama (str, dict, or malformed JSON)."""
    if arguments is None:
        return {}
    if isinstance(arguments, dict):
        return dict(arguments)
    if isinstance(arguments, str):
        s = arguments.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            return dict(parsed) if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            pass
        # Trailing commas / truncated fragments
        for fix in (s, re.sub(r",\s*}", "}", s), re.sub(r",\s*]", "]", s)):
            try:
                parsed = json.loads(fix)
                return dict(parsed) if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                continue
        # Single quotes used like Python dict (best-effort)
        if "'" in s and '"' not in s:
            try:
                parsed = json.loads(s.replace("'", '"'))
                return dict(parsed) if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}


def tool_call_to_agent_dict(function_name: str, arguments):
    """Map Ollama native tool_calls to our agent JSON shape."""
    raw = parse_tool_arguments(arguments)
    if not raw:
        raw = {}
    if raw.get("action") == "tool_call" and raw.get("tool"):
        return {
            "action": "tool_call",
            "tool": raw["tool"],
            "parameters": raw.get("parameters") or {},
        }
    name = (function_name or "").strip()
    if name == "tool_call" and raw.get("tool"):
        return {
            "action": "tool_call",
            "tool": raw["tool"],
            "parameters": raw.get("parameters") or {},
        }
    params = dict(raw)
    if name.startswith("tool."):
        tool = name.split(".", 1)[1]
    elif name.startswith("functions.") or name.startswith("function."):
        tool = name.split(".", 1)[1]
    else:
        tool = name or "unknown"
    if "filename" in params and "path" not in params:
        params["path"] = params.pop("filename")
    return {"action": "tool_call", "tool": tool, "parameters": params}


def tool_calls_to_agent_json_text(
    tool_calls, enabled_tools: Optional[AbstractSet[str]], deps: AgentJsonDeps
) -> Optional[str]:
    """Pick the first native tool_call that maps to a known, session-enabled tool."""
    et = deps.coerce_enabled_tools(enabled_tools)
    if not tool_calls:
        return None
    known = deps.all_known_tools()
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = fn.get("name") or ""
        args = fn.get("arguments")
        mapped = tool_call_to_agent_dict(name, args)
        t = mapped.get("tool") if mapped else None
        if mapped and t in known and t in et:
            return json.dumps(mapped)
    return None


def message_to_agent_json_text(
    msg: dict, enabled_tools: Optional[AbstractSet[str]], deps: AgentJsonDeps
) -> str:
    """Build a JSON string for parse_agent_json from an Ollama chat message."""
    _LAST_TOOL_TRANSPORT.set(None)
    # Prefer structured native tool_calls when present (works even if content is noise).
    from_tools = tool_calls_to_agent_json_text(msg.get("tool_calls"), enabled_tools, deps)
    if from_tools:
        try:
            mapped = json.loads(from_tools)
            if isinstance(mapped, dict) and mapped.get("tool"):
                _record_tool_transport(str(mapped["tool"]), "native")
        except json.JSONDecodeError:
            pass
        return from_tools

    text = (msg.get("content") or "").strip()
    if text:
        extracted = extract_json_object_from_text(text, deps)
        if extracted:
            _maybe_record_json_tool_transport(extracted, deps)
            return extracted
        best = best_agent_dict_from_text(text, deps.all_known_tools())
        if best:
            try:
                out = json.dumps(best)
                _maybe_record_json_tool_transport(out, deps)
                return out
            except (TypeError, ValueError):
                pass
        return text

    thinking = (msg.get("thinking") or "").strip()
    if thinking:
        extracted = extract_json_object_from_text(thinking, deps)
        if extracted:
            _maybe_record_json_tool_transport(extracted, deps)
            return extracted
        best = best_agent_dict_from_text(thinking, deps.all_known_tools())
        if best:
            try:
                out = json.dumps(best)
                _maybe_record_json_tool_transport(out, deps)
                return out
            except (TypeError, ValueError):
                pass
        return thinking
    return ""


def infer_tool_call_from_bare_args(d: dict, known_tools: FrozenSet[str]) -> Optional[dict]:
    """
    Map bare parameter objects (no action/tool) to tool_call shape.

    Models in native mode often emit {"query": "..."} or {"url": "..."} in content
    instead of structured agent JSON or native tool_calls.
    """
    if not isinstance(d, dict) or not d:
        return None
    action = d.get("action")
    if action in ("answer", "error", "tool_call"):
        return None
    if action in known_tools or d.get("tool") in known_tools:
        return None
    if d.get("answer") is not None:
        return None

    path = d.get("path")
    pattern = d.get("pattern")
    replacement = d.get("replacement")

    if (
        path is not None
        and pattern is not None
        and replacement is not None
        and "replace_text" in known_tools
    ):
        return {
            "action": "tool_call",
            "tool": "replace_text",
            "parameters": {
                k: d[k]
                for k in ("path", "pattern", "replacement", "replace_all", "glob_pattern")
                if k in d
            },
        }

    if path is not None and "content" in d and "write_file" in known_tools:
        return {
            "action": "tool_call",
            "tool": "write_file",
            "parameters": {k: d[k] for k in ("path", "content") if k in d},
        }

    for cmd_key in ("command", "cmd", "shell", "line"):
        if cmd_key in d and d[cmd_key] is not None and "run_command" in known_tools:
            return {
                "action": "tool_call",
                "tool": "run_command",
                "parameters": {"command": d[cmd_key]},
            }

    query = d.get("query")
    if query is None and d.get("q") is not None:
        query = d.get("q")
    if query is not None and str(query).strip():
        if "search_web" in known_tools:
            params = {"query": query}
            for k in ("max_results", "fetch_top_n", "region", "max", "num_results", "limit"):
                if k in d:
                    params[k] = d[k]
            return {"action": "tool_call", "tool": "search_web", "parameters": params}

    if ("url" in d or "urls" in d) and "fetch_page" in known_tools:
        params = {}
        for k in ("url", "urls", "max_chars", "timeout"):
            if k in d:
                params[k] = d[k]
        if params:
            return {"action": "tool_call", "tool": "fetch_page", "parameters": params}

    if pattern is not None and "grep" in known_tools:
        params = {k: d[k] for k in ("pattern", "path", "glob_pattern", "max_results") if k in d}
        if params:
            return {"action": "tool_call", "tool": "grep", "parameters": params}

    if (
        path is not None
        and "edit_file" in known_tools
        and d.get("old_text") is not None
        and d.get("new_text") is not None
    ):
        params = {"path": path, "old_text": d["old_text"], "new_text": d["new_text"]}
        if "replace_all" in d:
            params["replace_all"] = d["replace_all"]
        return {"action": "tool_call", "tool": "edit_file", "parameters": params}

    if path is not None and "read_file" in known_tools and "content" not in d:
        params = {"path": path}
        for k in ("lines", "m", "n"):
            if k in d:
                params[k] = d[k]
        return {"action": "tool_call", "tool": "read_file", "parameters": params}

    if d.get("script") is not None and "run_applescript" in known_tools:
        return {
            "action": "tool_call",
            "tool": "run_applescript",
            "parameters": {"script": d["script"]},
        }

    draft = d.get("draft_answer") or d.get("answer")
    rationale = d.get("rationale")
    if draft is not None and rationale is not None and "second_opinion" in known_tools:
        if str(draft).strip() and str(rationale).strip():
            return {
                "action": "tool_call",
                "tool": "second_opinion",
                "parameters": {"draft_answer": draft, "rationale": rationale},
            }

    return None


def _is_tool_call_intent(out: dict, known_tools: FrozenSet[str]) -> bool:
    a = out.get("action")
    if a == "tool_call":
        return True
    if a in known_tools:
        return True
    if out.get("tool") in known_tools:
        return True
    return False


def normalize_agent_dict(d: dict, deps: AgentJsonDeps) -> dict:
    """
    Coerce common alternate shapes into what main() expects:
    - tool name as action, args at top level, tool_name vs tool, etc.
    """
    known_tools = deps.all_known_tools()
    if not isinstance(d, dict):
        return {"action": "answer", "answer": str(d)}
    out = dict(d)
    action = out.get("action")
    if isinstance(action, str):
        action = action.strip()
        out["action"] = action
    elif action is None or action is False:
        out.pop("action", None)
        action = None
    else:
        # Models sometimes emit JSON null / numbers for action; treat as missing.
        out.pop("action", None)
        action = None

    # answer synonyms (avoid "content" — it is also a tool parameter name)
    if out.get("answer") is None:
        for k in ("response", "message", "text"):
            if k in out and out[k] is not None and isinstance(out[k], str):
                out["answer"] = out[k]
                break
        # Some models use {"content": "..."} as the final answer without action.
        if out.get("answer") is None and isinstance(out.get("content"), str) and out["content"].strip():
            out["answer"] = out["content"]

    # tool name aliases
    if out.get("tool") is None:
        for alias in ("tool_name", "toolName", "function_name", "function"):
            v = out.get(alias)
            if isinstance(v, str) and v in known_tools:
                out["tool"] = v
                break
        if out.get("tool") is None and isinstance(out.get("name"), str) and out["name"] in known_tools:
            out["tool"] = out["name"]

    if not _is_tool_call_intent(out, known_tools) and out.get("answer") is None:
        inferred = infer_tool_call_from_bare_args(out, known_tools)
        if inferred:
            out = dict(inferred)
            action = "tool_call"
            out["action"] = "tool_call"

    # Infer missing action after aliases / answer fields are filled in.
    if not action or (isinstance(action, str) and action.lower() in ("null", "none", "")):
        if out.get("tool") in known_tools:
            out["action"] = "tool_call"
            action = "tool_call"
        elif out.get("answer") is not None and isinstance(out.get("answer"), str) and out["answer"].strip():
            out["action"] = "answer"
            action = "answer"
            # If we promoted content -> answer, drop content to avoid ambiguity with write_file's content param.
            if "content" in out and out.get("answer") == out.get("content"):
                out.pop("content", None)

    # {"action": "run_command", "command": "..."}  (action is the tool id)
    if action in known_tools and out.get("tool") is None:
        out["tool"] = action
        out["action"] = "tool_call"

    tool_intent = _is_tool_call_intent(out, known_tools)
    params = out.get("parameters") if tool_intent else {}
    if not isinstance(params, dict):
        params = {}
    if tool_intent:
        for alias in ("args", "arguments", "params"):
            alt = out.get(alias)
            if isinstance(alt, dict):
                params = {**alt, **params}
                out.pop(alias, None)

        for k in list(out.keys()):
            if k in _AGENT_TOP_LEVEL_PARAM_KEYS:
                params.setdefault(k, out[k])

        tool_name = out.get("tool")
        if tool_name == "search_web":
            for alt in ("q", "search", "keywords", "keyword"):
                if alt in out and out[alt] is not None:
                    params.setdefault("query", out[alt])
        elif tool_name == "fetch_page":
            for alt in ("href", "link", "uri"):
                if alt in out and out[alt] is not None:
                    params.setdefault("url", out[alt])
        elif tool_name == "run_command":
            for alt in ("cmd", "shell", "line"):
                if alt in out and out[alt] is not None:
                    params.setdefault("command", out[alt])
        elif tool_name == "run_applescript":
            for alt in ("applescript", "code", "source", "text", "body"):
                if alt in out and out[alt] is not None:
                    params.setdefault("script", out[alt])
        elif tool_name == "use_git":
            for alt in ("operation", "git_op", "subcommand", "sub_cmd"):
                if alt in out and out[alt] is not None:
                    params.setdefault("op", out[alt])
            for alt in ("cwd", "repo", "work_tree"):
                if alt in out and out[alt] is not None:
                    params.setdefault("worktree", out[alt])
            for alt in ("files", "file", "file_paths"):
                if alt in out and out[alt] is not None and "paths" not in params:
                    params.setdefault("paths", out[alt])
        elif tool_name == "grep":
            for alt in ("regex", "regexp", "re"):
                if alt in out and out[alt] is not None:
                    params.setdefault("pattern", out[alt])
            for alt in ("root", "directory", "dir", "folder"):
                if alt in out and out[alt] is not None:
                    params.setdefault("path", out[alt])
            for alt in ("glob", "include", "file_glob"):
                if alt in out and out[alt] is not None and "glob_pattern" not in params:
                    params.setdefault("glob_pattern", out[alt])

        merge = deps.merge_tool_param_aliases
        params = merge(tool_name or "", params)

        out["parameters"] = params

        _extra_top = frozenset(
            {
                "q",
                "search",
                "keywords",
                "keyword",
                "href",
                "link",
                "uri",
                "cmd",
                "shell",
                "line",
                "operation",
                "git_op",
                "subcommand",
                "sub_cmd",
                "cwd",
                "repo",
                "work_tree",
                "files",
                "file",
                "file_paths",
                "regex",
                "regexp",
                "re",
                "root",
                "directory",
                "dir",
                "folder",
                "glob",
                "include",
                "file_glob",
                "applescript",
                "code",
                "source",
                "text",
                "body",
            }
        )
        for k in list(out.keys()):
            if k in _AGENT_TOP_LEVEL_PARAM_KEYS or k in _extra_top:
                if k != "parameters":
                    del out[k]
    else:
        out["parameters"] = {}

    if out.get("action") == "tool_call" and out.get("tool") == "call_python":
        params = out.get("parameters") if isinstance(out.get("parameters"), dict) else {}
        code = params.get("code")
        if isinstance(code, str) and code.strip():
            reject = call_python_code_rejected_reason(code)
            if reject and not answer_looks_like_garbled_tool_output(code):
                _record_parse_recovery(CALL_PYTHON_SHOWN_AS_TEXT_NOTE)
                return {"action": "answer", "answer": code, "parameters": {}}

    return out


def parse_agent_json(resp_text, deps: AgentJsonDeps) -> dict:
    """Parse model output into a dict. Handles markdown fences, partial JSON, and plain text."""
    _PARSE_RECOVERY_NOTE.set(None)
    if resp_text is None or (isinstance(resp_text, str) and not resp_text.strip()):
        return {"action": "answer", "answer": "No response from model."}
    text = resp_text.strip().lstrip("\ufeff")
    # Strip ```json ... ``` fences if present
    fence = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()

    candidates = []
    if text:
        candidates.append(text)
        tail = clean_json_response(text)
        if tail and tail != text:
            candidates.append(tail)

    for candidate in candidates:
        if not candidate:
            continue
        parsed = try_json_loads_object(candidate)
        if isinstance(parsed, dict):
            return normalize_agent_dict(parsed, deps)

    # Balanced `{...}` spans (avoids broken first-{ to last-} when multiple objects exist)
    best = best_agent_dict_from_text(text, deps.all_known_tools())
    if best:
        return normalize_agent_dict(best, deps)

    for candidate in candidates:
        if not candidate:
            continue
        try:
            start = candidate.index("{")
            end = candidate.rindex("}") + 1
            parsed = try_json_loads_object(candidate[start:end])
            if isinstance(parsed, dict):
                return normalize_agent_dict(parsed, deps)
        except ValueError:
            continue

    fb_apple = fallback_extract_run_applescript_field(text)
    if fb_apple is not None:
        return normalize_agent_dict(fb_apple, deps)

    fb_python = fallback_extract_call_python_field(text)
    if fb_python is not None:
        return normalize_agent_dict(fb_python, deps)

    known = deps.all_known_tools()
    if looks_like_tool_call_attempt(text, known):
        salvaged = salvage_broken_tool_call(text, known)
        if salvaged is not None:
            _record_parse_recovery("Recovered a tool call from malformed JSON.")
            return normalize_agent_dict(salvaged, deps)
        # Never show a broken tool call to the user as the answer: the turn loop asks again.
        out = normalize_agent_dict({"action": "answer", "answer": text}, deps)
        out[MALFORMED_TOOL_CALL_KEY] = True
        return out

    # Last resort: treat as a direct answer (general Q&A without valid JSON)
    if (
        text.strip().startswith("{")
        and not _looks_like_code_not_json(text)
        and not answer_looks_like_garbled_tool_output(text)
    ):
        _record_parse_recovery(
            "Could not parse model output as JSON; treating the response as a plain-text answer."
        )
    return normalize_agent_dict({"action": "answer", "answer": text}, deps)
