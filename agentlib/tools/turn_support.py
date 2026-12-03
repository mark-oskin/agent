"""Tool-parameter normalization, dedupe fingerprints, recovery, and tool-result UX."""

from __future__ import annotations

import json
import os
import re
from typing import AbstractSet, Any, Callable, Optional, Tuple

from agentlib.agent_json import try_json_loads_object
from agentlib.coercion import scalar_to_str


TOOL_RECOVERY_TOOLS = frozenset(
    {"run_command", "call_python", "search_web", "fetch_page"}
)


def normalize_fetch_urls(params: dict, *, scalar_to_str_fn=scalar_to_str, dedupe: bool = True) -> list[str]:
    """
    Ordered URL list from ``parameters.urls`` (list), then ``parameters.url`` (string or list).

    Used by fetch_page budgeting and execution.
    """
    if not isinstance(params, dict):
        return []
    st = scalar_to_str_fn
    seen: set[str] = set()
    out: list[str] = []

    def push(u: str) -> None:
        u = (u or "").strip()
        if not u:
            return
        key = u.casefold()
        if dedupe:
            if key in seen:
                return
            seen.add(key)
        out.append(u)

    raw_urls = params.get("urls")
    if isinstance(raw_urls, list):
        for item in raw_urls:
            push(st(item, ""))
    uone = params.get("url")
    if isinstance(uone, list):
        for item in uone:
            push(st(item, ""))
    elif uone is not None:
        push(st(uone, ""))
    return out


def _match_schema_param_names(tool: str, params: dict) -> dict:
    """Rename keys that differ from a schema parameter only by case or ``-``/``_``/spaces.

    Models regularly send ``Pattern`` or ``old-text``; without this the tool reports a missing
    parameter that the model can see it supplied, and it repeats the same call.
    """
    from agentlib.llm.tool_schemas import tool_parameters_schema

    schema = tool_parameters_schema(tool)
    props = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(props, dict) or not props:
        return params

    def norm(k: object) -> str:
        return re.sub(r"[\s_\-]+", "", str(k)).lower()

    wanted = {norm(k): k for k in props}
    out: dict = {}
    for key, val in params.items():
        target = key if key in props else wanted.get(norm(key), key)
        if target in out and target != key:
            continue  # the exact-named key wins
        out[target] = val
    return out


def merge_tool_param_aliases(tool: str, params: dict, *, scalar_to_str_fn=scalar_to_str) -> dict:
    """Map alternate parameter names models use into the keys our tools expect."""
    p = _match_schema_param_names(tool, dict(params) if isinstance(params, dict) else {})
    st = scalar_to_str_fn
    if tool == "search_web":
        if not st(p.get("query"), "").strip():
            for alt in ("q", "search", "keywords", "keyword", "text"):
                t = st(p.get(alt), "").strip()
                if t:
                    p["query"] = t
                    p.pop(alt, None)
                    break
    elif tool == "fetch_page":
        has_urls = isinstance(p.get("urls"), list) and len(p.get("urls") or []) > 0
        has_single = bool(st(p.get("url"), "").strip())
        if not has_urls and not has_single:
            for alt in ("href", "link", "uri"):
                t = st(p.get(alt), "").strip()
                if t:
                    p["url"] = t
                    p.pop(alt, None)
                    break
    elif tool == "run_command":
        if not st(p.get("command"), "").strip():
            for alt in ("cmd", "shell", "line"):
                t = st(p.get(alt), "").strip()
                if t:
                    p["command"] = t
                    p.pop(alt, None)
                    break
    elif tool == "use_git":
        if not st(p.get("op"), "").strip():
            for alt in ("operation", "git_op", "subcommand", "sub_cmd"):
                t = st(p.get(alt), "").strip()
                if t:
                    p["op"] = t
                    p.pop(alt, None)
                    break
        if not st(p.get("worktree"), "").strip():
            for alt in ("cwd", "repo", "work_tree", "path_root"):
                t = st(p.get(alt), "").strip()
                if t:
                    p["worktree"] = t
                    p.pop(alt, None)
                    break
        if not st(p.get("message"), "").strip():
            for alt in ("m", "msg", "commit_message"):
                t = st(p.get(alt), "").strip()
                if t:
                    p["message"] = t
                    p.pop(alt, None)
                    break
        if p.get("paths") is None:
            for alt in ("files", "file", "file_paths"):
                if p.get(alt) is not None:
                    p["paths"] = p.get(alt)
                    p.pop(alt, None)
                    break
    elif tool == "write_file":
        if not st(p.get("content"), "").strip():
            for alt in ("body", "text", "contents", "data"):
                t = st(p.get(alt), "").strip()
                if t:
                    p["content"] = t
                    p.pop(alt, None)
                    break
    elif tool == "browser_navigate":
        if not st(p.get("url"), "").strip():
            for alt in ("href", "link", "uri", "target"):
                t = st(p.get(alt), "").strip()
                if t:
                    p["url"] = t
                    p.pop(alt, None)
                    break
    elif tool in ("browser_click", "browser_fill", "browser_type", "browser_press", "browser_snapshot", "browser_wait"):
        if not st(p.get("selector"), "").strip():
            for alt in ("css", "locator", "element"):
                t = st(p.get(alt), "").strip()
                if t:
                    p["selector"] = t
                    p.pop(alt, None)
                    break
        if tool in ("browser_fill", "browser_type") and p.get("text") is None:
            for alt in ("value", "input", "string"):
                if p.get(alt) is not None:
                    p["text"] = p.get(alt)
                    p.pop(alt, None)
                    break
    elif tool == "grep":
        if not st(p.get("pattern"), "").strip():
            for alt in ("regex", "regexp", "re"):
                t = st(p.get(alt), "").strip()
                if t:
                    p["pattern"] = t
                    p.pop(alt, None)
                    break
        if not st(p.get("path"), "").strip():
            for alt in ("root", "directory", "dir", "folder"):
                t = st(p.get(alt), "").strip()
                if t:
                    p["path"] = t
                    p.pop(alt, None)
                    break
        if p.get("glob_pattern") is None:
            for alt in ("glob", "include", "file_glob"):
                if p.get(alt) is not None:
                    p["glob_pattern"] = p.get(alt)
                    p.pop(alt, None)
                    break
    elif tool == "read_file":
        for alt, key in (("start_line", "offset"), ("line", "offset"), ("max_lines", "limit"), ("num_lines", "limit")):
            if p.get(key) is None and p.get(alt) is not None:
                p[key] = p.pop(alt)
    elif tool == "edit_file":
        for alt, key in (
            ("old_string", "old_text"),
            ("old_str", "old_text"),
            ("old", "old_text"),
            ("search", "old_text"),
            ("new_string", "new_text"),
            ("new_str", "new_text"),
            ("new", "new_text"),
            ("replace", "new_text"),
        ):
            if p.get(key) is None and p.get(alt) is not None:
                p[key] = p.pop(alt)
    elif tool == "find_files":
        for alt in ("glob", "glob_pattern", "name", "filename", "query"):
            if not st(p.get("pattern"), "").strip() and st(p.get(alt), "").strip():
                p["pattern"] = p.pop(alt)
        for alt in ("root", "directory", "dir", "folder"):
            if not st(p.get("path"), "").strip() and st(p.get(alt), "").strip():
                p["path"] = p.pop(alt)
    elif tool == "task_list":
        for alt in ("todos", "items", "steps", "list"):
            if p.get("tasks") is None and p.get(alt) is not None:
                p["tasks"] = p.pop(alt)
    elif tool == "ask_user":
        for alt in ("prompt", "text", "message", "query"):
            if not st(p.get("question"), "").strip() and st(p.get(alt), "").strip():
                p["question"] = p.pop(alt)
    elif tool == "run_applescript":
        if not st(p.get("script"), "").strip():
            for alt in ("code", "applescript", "source", "text", "body"):
                t = st(p.get(alt), "").strip()
                if t:
                    p["script"] = t
                    p.pop(alt, None)
                    break
    return p


def prepare_plugin_tool_browser_params(tool: str, params: dict, *, default_engine: str) -> dict:
    """
    For Playwright ``browser_*`` plugin tools, set ``parameters.engine`` when the model
    omitted both ``engine`` and ``browser`` (prefs ``agent.default_browser_engine``).
    """
    if not str(tool).startswith("browser_"):
        return params if isinstance(params, dict) else {}
    if not isinstance(params, dict):
        return {}
    out = dict(params)
    if out.get("engine") is not None or out.get("browser") is not None:
        return out
    raw = (default_engine or "").strip()
    out["engine"] = raw if raw else "chromium"
    return out


def ensure_tool_defaults(tool: str, params: dict, user_query: str, *, scalar_to_str_fn=scalar_to_str) -> dict:
    """Fill required parameters when the model emits an empty object."""
    p = dict(params) if isinstance(params, dict) else {}
    st = scalar_to_str_fn
    uq = (user_query or "").strip()
    if tool == "search_web":
        if not st(p.get("query"), "").strip():
            p["query"] = uq if uq else "web search"
    if tool in ("grep", "find_files"):
        if not st(p.get("path"), "").strip():
            p["path"] = "."
    if tool == "fetch_page":
        # A long page is cut to what matters; the user's question says what that is.
        if not st(p.get("find"), "").strip() and uq:
            p["find"] = uq[:200]
    return p


def resolve_path_under_session(raw: object, base: Optional[str], scalar_to_str_fn: Callable[..., str]) -> str:
    """If ``base`` is set, join relative paths to it; absolute paths and ``~`` are unchanged."""
    p = scalar_to_str_fn(raw, "").strip()
    if not p:
        return ""
    p = os.path.expanduser(p)
    if os.path.isabs(p):
        return os.path.normpath(p)
    b = (base or "").strip()
    if not b:
        return os.path.normpath(p)
    return os.path.normpath(os.path.join(os.path.abspath(os.path.expanduser(b)), p))


_PLUGIN_PATH_PARAM_KEYS = frozenset(
    {
        "path",
        "paths",
        "file",
        "files",
        "filepath",
        "destination",
        "dest",
        "output",
        "outfile",
        "out_path",
        "cwd",
        "worktree",
        "root",
        "repo",
        "directory",
        "dir",
        "target_path",
    }
)


def _looks_like_url_or_scheme(s: str) -> bool:
    t = (s or "").strip()
    if t.startswith(("http://", "https://", "file://", "stdin:", "stdout:", "stderr:")):
        return True
    return bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", t))


def apply_session_cwd_plugin_params(params: dict, base: str, scalar_to_str_fn: Callable[..., str]) -> dict:
    """Best-effort path resolution for plugin tools (common filesystem-like parameter names)."""
    p = dict(params)
    for key in list(p.keys()):
        if key not in _PLUGIN_PATH_PARAM_KEYS:
            continue
        val = p.get(key)
        if isinstance(val, list):
            out = []
            for item in val:
                if isinstance(item, str):
                    s = item.strip()
                    if s and not _looks_like_url_or_scheme(s):
                        out.append(resolve_path_under_session(item, base, scalar_to_str_fn))
                    else:
                        out.append(item)
                elif item is None:
                    out.append(item)
                else:
                    s = scalar_to_str_fn(item, "").strip()
                    if s and not _looks_like_url_or_scheme(s):
                        out.append(resolve_path_under_session(item, base, scalar_to_str_fn))
                    else:
                        out.append(item)
            p[key] = out
        else:
            s = scalar_to_str_fn(val, "").strip() if val is not None else ""
            if s and not _looks_like_url_or_scheme(s):
                p[key] = resolve_path_under_session(val, base, scalar_to_str_fn)
    return p


def apply_session_cwd_tool_params(tool: str, params: dict, deps: Any) -> dict:
    """Rewrite filesystem-related tool parameters relative to ``deps.session_cwd`` when set."""
    raw_base = getattr(deps, "session_cwd", None)
    if not raw_base or not str(raw_base).strip():
        return params
    base = os.path.abspath(os.path.expanduser(str(raw_base).strip()))
    st = deps.scalar_to_str
    p = dict(params)

    def rp(v: object) -> str:
        return resolve_path_under_session(v, base, st)

    if tool == "write_file":
        if "path" in p:
            p["path"] = rp(p.get("path"))
    elif tool == "read_file":
        if "path" in p:
            p["path"] = rp(p.get("path"))
    elif tool in ("grep", "find_files"):
        if "path" in p and st(p.get("path"), "").strip():
            p["path"] = rp(p.get("path"))
    elif tool == "list_directory":
        if "path" in p:
            p["path"] = rp(p.get("path"))
    elif tool == "download_file":
        if "path" in p:
            p["path"] = rp(p.get("path"))
    elif tool == "edit_file":
        if "path" in p:
            p["path"] = rp(p.get("path"))
    elif tool == "replace_text":
        if "path" in p:
            p["path"] = rp(p.get("path"))
    elif tool == "use_git":
        for key in ("worktree", "cwd", "repo", "work_tree", "path_root"):
            if key not in p:
                continue
            if st(p.get(key), "").strip():
                p[key] = rp(p.get(key))
        wt = st(p.get("worktree") or p.get("cwd") or p.get("path_root") or "", "").strip()
        if not wt:
            p["worktree"] = base
    elif tool in getattr(deps, "plugin_tool_handlers", {}):
        p = apply_session_cwd_plugin_params(p, base, st)
    return p


def run_command_with_session_cwd(deps: Any, cmd: str, *, timeout: object = None) -> str:
    """Invoke ``deps.run_command`` with subprocess cwd when ``deps.session_cwd`` is set."""
    kwargs: dict = {}
    if timeout is not None:
        kwargs["timeout"] = timeout
    raw_base = getattr(deps, "session_cwd", None)
    if raw_base and str(raw_base).strip():
        kwargs["cwd"] = os.path.abspath(os.path.expanduser(str(raw_base).strip()))
    return deps.run_command(cmd, **kwargs)


def tool_params_fingerprint(
    tool: str,
    params,
    *,
    scalar_to_str_fn=scalar_to_str,
    search_web_effective_max_results: Callable[[object], int],
) -> str:
    """Stable key for deduplicating identical tool calls."""
    if not isinstance(params, dict):
        params = {}
    if tool == "search_web":
        q = scalar_to_str_fn(params.get("query"), "").strip()
        qn = re.sub(r"\s+", " ", q).lower().strip(" \t.?!")
        mrx = search_web_effective_max_results(params)
        d: dict = {"query": qn, "max_results": mrx}
        ftp = params.get("fetch_top_n")
        if ftp is not None:
            try:
                d["fetch_top_n"] = int(ftp)
            except (TypeError, ValueError):
                d["fetch_top_n"] = scalar_to_str_fn(ftp, "")
        return f"{tool}\0{json.dumps(d, sort_keys=True, ensure_ascii=False)}"
    return f"{tool}\0{json.dumps(params, sort_keys=True, ensure_ascii=False)}"


_WEB_PAGES_NOTE = (
    "State only what these pages say. If they do not give the answer, say so or fetch "
    "another page; do not fill the gap from memory."
)


def web_tool_result_followup_hint(tool: str, result: str) -> str:
    """
    Short, tool-specific nudge when web tools return errors or no usable data,
    so the model can recover without an extra model round in some clients.
    """
    r = (result or "").strip()
    if not r:
        return ""
    t = (tool or "").strip().lower()
    if t == "fetch_page":
        if "Fetch error:" in r[:400] or r.startswith("Fetch error:"):
            return (
                "The page fetch did not return usable content. If HTTP 4xx/5xx: try another "
                "URL (official docs, archive, or a different path). Use your enabled web search tool to find a "
                "credible page if you do not have a working link. Do not use run_command with curl/wget."
            )
        return _WEB_PAGES_NOTE
    if t == "search_web":
        if "No results found" in r:
            return (
                "Narrow or rephrase the query, add a product/site/organization name, or include a year; "
                "or fetch a URL the user gave with fetch_page."
            )
        if "anomaly-modal" in r or "bot-check" in r or "bots use DuckDuckGo" in r:
            return (
                "DuckDuckGo may be rate-limiting. Rely on Wikipedia/inline results if present, "
                "or use fetch_page on a URL from the user or a known-credible source."
            )
        if "[Fetched excerpts]" in r:
            return _WEB_PAGES_NOTE
        return (
            "These are titles and snippets only, not the pages. Fetch a page before stating "
            "facts from it."
        )
    return ""


def is_tool_result_weak_for_dedup(result: str) -> bool:
    """If true, search_web output does not count toward saw_strong_web_result (no URL-backed sources)."""
    r = (result or "").strip()
    if not r:
        return True
    if "No results found" in r:
        return True
    if r.startswith("Fetch error:") or "Fetch error:" in r[:200]:
        return True
    if r.startswith("Read error:") or r.startswith("List dir error:") or r.startswith("Grep error:"):
        return True
    if ("[DuckDuckGo instant answer]" in r or "[Web results]" in r or "[Wikipedia search]" in r) and not re.search(
        r"https?://", r
    ):
        # DuckDuckGo HTML links are often scheme-relative redirects:
        #   //duckduckgo.com/l/?uddg=https%3A%2F%2F...
        # Treat encoded destination URLs as URL-backed for verification gating.
        low = r.lower()
        if "uddg=" in low and "duckduckgo" in low:
            return False
        return True
    return False


def tool_result_user_message(
    tool: str,
    params: dict,
    result: str,
    *,
    deliverable_reminder: str = "",
    tool_output_max: int,
    scalar_to_str_fn=scalar_to_str,
    native_transport: bool = False,
    bare: bool = False,
) -> str:
    """Text that returns a tool's output to the model.

    ``bare=True`` gives the content of a native ``tool`` role message: the (length-capped)
    output plus any hint, and nothing else. Otherwise the result is delivered as a user
    message (JSON tool-call mode has no tool role) with a one-line header and a one-line
    reminder of what to do next. Web advice is only attached to web tools that failed.
    """
    _ = params, scalar_to_str_fn
    max_len = max(1, int(tool_output_max))
    body = result if isinstance(result, str) else str(result)
    if len(body) > max_len:
        cut = len(body) - max_len
        body = body[:max_len] + f"\n...[output truncated: {cut} more characters not shown]"
    notes = [n for n in (web_tool_result_followup_hint(tool or "", body), deliverable_reminder.strip()) if n]
    text = body + ("\n\n" + "\n".join(f"[Note: {n}]" for n in notes) if notes else "")
    if bare:
        return text
    if native_transport:
        next_step = "If you need more, call another tool. Otherwise answer the user."
    else:
        next_step = (
            "Reply with one JSON object: another tool_call if you still need something, "
            'otherwise {"action":"answer","answer":"..."}.'
        )
    return f"Result of {tool}:\n{text}\n\n{next_step}"


def tool_result_indicates_retryable_failure(tool: str, result) -> bool:
    """True when output looks like a hard tool failure (not normal STDERR on stderr)."""
    r = (result if isinstance(result, str) else str(result)).strip()
    if not r:
        return False
    if tool == "grep":
        return r.startswith("Grep error:")
    if tool == "run_command":
        return r.startswith("Command error:")
    if tool == "call_python":
        return r.startswith("Exec error:")
    if tool == "fetch_page":
        return r.startswith("Fetch error:") or "Fetch error:" in r[:200]
    if tool == "search_web":
        return "No results found" in r
    return False


def parse_tool_recovery_payload(resp_text: str) -> Optional[Tuple[dict, str]]:
    """Parse a recovery-only JSON object (not normalized as agent tool_call JSON)."""
    if not (resp_text or "").strip():
        return None
    text = resp_text.strip()
    fence = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    parsed = try_json_loads_object(text)
    if not isinstance(parsed, dict):
        return None
    if (parsed.get("recovery") or "").strip().lower() != "retry":
        return None
    p = parsed.get("parameters")
    if not isinstance(p, dict):
        return None
    rationale = scalar_to_str(parsed.get("rationale"), "").strip()
    return p, rationale


def suggest_tool_recovery_params(
    tool: str,
    params: dict,
    result: str,
    user_query: str,
    primary_profile,
    et: AbstractSet[str],
    verbose: int,
    *,
    call_ollama_chat: Callable[..., str],
    merge_aliases: Callable[[str, dict], dict],
    ensure_defaults: Callable[[str, dict, str], dict],
) -> Optional[Tuple[dict, str]]:
    """Ask the primary model for corrected parameters for one retry."""
    ctx = {
        "tool": tool,
        "parameters": params,
        "error_output": (result if isinstance(result, str) else str(result))[:8000],
        "user_request": (user_query or "")[:4000],
    }
    rec_extra = (
        "For run_command, parameters.command must be the full shell command string. "
        "For call_python, parameters.code must be syntactically valid Python (string). "
        "For search_web, parameters.query must be a different, non-empty search string than before "
        "(e.g. shorter, alternate keywords, add a year, or a site/product name). "
        "For fetch_page, parameters.url or parameters.urls must differ (different http(s) URL(s)) from before: "
        "e.g. official site, different path, or URLs from search results."
    )
    prompt = (
        "A tool run failed or returned no usable data inside an autonomous agent. Read the error, "
        "then propose fixed parameters for exactly ONE retry of the SAME tool (same tool name).\n\n"
        f"Context JSON:\n{json.dumps(ctx, ensure_ascii=False, indent=2)}\n\n"
        "Respond with JSON only, a single object, no markdown:\n"
        '{"recovery":"retry","parameters":{...},"rationale":"one short line"}\n'
        'or {"recovery":"abort","rationale":"why a blind retry is unsafe or useless"}.\n'
        f"{rec_extra}"
    )
    raw = call_ollama_chat(
        [{"role": "user", "content": prompt}],
        primary_profile,
        et,
        verbose=verbose,
    )
    parsed = parse_tool_recovery_payload(raw)
    if not parsed:
        if verbose >= 1:
            from agentlib.sink import sink_emit

            sink_emit({"type": "output", "text": "[*] Tool recovery: no retry proposal (recovery≠retry or invalid JSON)."})
        return None
    new_params, rationale = parsed
    new_params = merge_aliases(tool, new_params)
    new_params = ensure_defaults(tool, new_params, user_query)
    return new_params, rationale or "(no rationale)"


def confirm_tool_recovery_retry(
    tool: str,
    old_params: dict,
    new_params: dict,
    rationale: str,
    *,
    interactive_tool_recovery: bool,
    stdin_isatty: bool,
) -> bool:
    """Log model-proposed recovery; always proceed with one automatic retry (no y/N prompt)."""
    if interactive_tool_recovery and stdin_isatty:
        from agentlib.sink import sink_emit

        sink_emit({"type": "output", "text": "\n--- Tool failed; model proposed a corrected retry ---"})
        sink_emit({"type": "output", "text": f"Tool: {tool}"})
        sink_emit({"type": "output", "text": f"Rationale: {rationale}"})
        sink_emit({"type": "output", "text": f"Was: {json.dumps(old_params, ensure_ascii=False)}"})
        sink_emit({"type": "output", "text": f"Now: {json.dumps(new_params, ensure_ascii=False)}"})
    return True
