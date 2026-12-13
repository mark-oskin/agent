from __future__ import annotations

from typing import Optional

from agentlib.coercion import scalar_to_str
from agentlib.tools.websearch import search_backend_banner_line


def _clip(s: object, max_len: int = 120) -> str:
    t = scalar_to_str(s, "").replace("\n", " ").strip()
    if len(t) > max_len:
        return t[: max_len - 1] + "…"
    return t


def _line_range(offset: object, limit: object) -> str:
    """`` lines 201-400`` and the like for a read that names where it starts or how much it wants."""

    def whole(v: object) -> Optional[int]:
        try:
            return int(str(v).strip())
        except (TypeError, ValueError):
            return None

    off, lim = whole(offset), whole(limit)
    if lim is not None and lim < 1:
        lim = None
    if off is None or off == 0 or off == 1:
        return f" first {lim} lines" if lim else ""
    if off < 0:
        return f" last {-off} lines"
    return f" lines {off}-{off + lim - 1}" if lim else f" from line {off}"


def _shown_path(path: object) -> object:
    """A path inside the working directory, shown relative to it (shorter to read)."""
    if not isinstance(path, str) or not path.startswith("/"):
        return path
    try:
        import os

        from agentlib.session_context import current_session

        sess = current_session()
        cwd = os.path.realpath(getattr(sess, "session_cwd", "") or "") if sess is not None else ""
        if not cwd or cwd == "/":
            return path
        real = os.path.realpath(path)
        if real == cwd:
            return "."
        if real.startswith(cwd.rstrip("/") + "/"):
            return real[len(cwd.rstrip("/")) + 1 :]
    except Exception:
        pass
    return path


def tool_progress_message(tool: str, params: dict, *, search_backend_banner: str = "") -> str:
    """Compact, useful progress line for verbose=0 heartbeats."""
    t = (tool or "").strip()
    p = params if isinstance(params, dict) else {}
    if t == "search_web":
        banner = search_backend_banner.strip()
        banner_bit = f"{banner} " if banner else ""
        top = f" fetch_top_n={_clip(p.get('fetch_top_n'))!r}" if p.get("fetch_top_n") is not None else ""
        return f"Tool: search_web {banner_bit}query={_clip(p.get('query'))!r}{top}"
    if t == "fetch_page":
        ulist = p.get("urls")
        if isinstance(ulist, list) and ulist:
            return f"Tool: fetch_page urls={_clip(ulist)!r}"
        return f"Tool: fetch_page url={_clip(p.get('url'))!r}"
    if t == "read_file":
        # A long file is read in parts; without the lines, the parts look like one call repeated.
        return f"Tool: read_file path={_clip(_shown_path(p.get('path')))!r}{_line_range(p.get('offset'), p.get('limit'))}"
    if t == "grep":
        glo = p.get("glob_pattern") if p.get("glob_pattern") is not None else p.get("glob")
        return (
            f"Tool: grep pattern={_clip(p.get('pattern'))!r} path={_clip(_shown_path(p.get('path')))!r} "
            f"glob={_clip(glo)!r}"
        )
    if t == "list_directory":
        return f"Tool: list_directory path={_clip(_shown_path(p.get('path')))!r}"
    if t == "find_files":
        return f"Tool: find_files pattern={_clip(p.get('pattern'))!r}"
    if t == "task_list":
        return "Tool: task_list"
    if t == "ask_user":
        return "Waiting for your answer"
    if t == "edit_file":
        return f"Tool: edit_file path={_clip(_shown_path(p.get('path')))!r}"
    if t == "run_command":
        return f"Tool: run_command command={_clip(p.get('command'))!r}"
    if t == "write_file":
        return f"Tool: write_file path={_clip(_shown_path(p.get('path')))!r}"
    if t == "replace_text":
        return (
            f"Tool: replace_text path={_clip(_shown_path(p.get('path')))!r} "
            f"pattern={_clip(p.get('pattern'))!r}"
        )
    if t == "download_file":
        return (
            f"Tool: download_file url={_clip(p.get('url'))!r} "
            f"path={_clip(_shown_path(p.get('path')))!r}"
        )
    if t == "use_git":
        op = _clip(p.get("op") or p.get("operation"))
        return f"Tool: use_git op={op!r}"
    if t == "call_python":
        return "Tool: call_python"
    if t == "session_command":
        cmd = _clip(p.get("command"))
        return f"Tool: session_command command={cmd!r}" if cmd else "Tool: session_command"
    # Plugin and MCP tools: show what they were called with, briefly.
    bits = [f"{k}={_clip(v, 48)!r}" for k, v in list(p.items())[:3] if isinstance(v, (str, int, float, bool))]
    return f"Tool: {t}" + (" " + " ".join(bits) if bits else "")


def tool_progress_message_with_settings(tool: str, params: dict, *, settings) -> str:
    return tool_progress_message(
        tool,
        params,
        search_backend_banner=search_backend_banner_line(settings),
    )

