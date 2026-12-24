from __future__ import annotations

import contextlib
import fnmatch
import io
import json
import os
import re
import subprocess
import threading
import time
import types
from typing import Any, Optional, Union

import requests

from agentlib.tools.python_validate import call_python_code_rejected_reason
from agentlib.tools.turn_support import normalize_fetch_urls
from agentlib.tools.pagetext import page_report

FETCH_PAGE_MAX_URLS_PER_CALL = 25
FETCH_PAGE_BODY_TEXT_MAX = 8000


def _scalar_to_str(x, default: str) -> str:
    if x is None:
        return default
    if isinstance(x, str):
        return x
    try:
        return str(x)
    except Exception:
        return default


def _scalar_to_int(x, default: int) -> int:
    if x is None:
        return int(default)
    if isinstance(x, bool):
        return int(default)
    try:
        if isinstance(x, (int, float)):
            return int(x)
        s = str(x).strip()
        if not s:
            return int(default)
        return int(float(s))
    except Exception:
        return int(default)


# ---- core built-in tools (simple / local) ----


def write_file(path, content):
    path = _scalar_to_str(path, "")
    if not path.strip():
        return "Write error: path is empty."
    if content is None:
        return "Write error: content is missing. Give the complete file text in content."
    content = _scalar_to_str(content, "")
    try:
        parent = os.path.dirname(os.path.abspath(path))
        if parent and not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        n_lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        return f"File {path} written successfully ({n_lines} lines)."
    except Exception as e:
        return f"Write error: {e}"


def list_directory(path):
    """One entry per line, folders first and marked with a trailing ``/``; files show their size."""
    path = _scalar_to_str(path, "").strip() or "."
    try:
        dirs: list[str] = []
        files: list[str] = []
        with os.scandir(path) as it:
            for ent in it:
                try:
                    if ent.is_dir():
                        dirs.append(ent.name + "/")
                    else:
                        files.append(f"{ent.name}  ({_human_size(ent.stat().st_size)})")
                except OSError:
                    files.append(ent.name)
    except Exception as e:
        return f"List dir error: {e}"
    if not dirs and not files:
        return f"{path} is an empty directory."
    entries = sorted(dirs, key=str.lower) + sorted(files, key=str.lower)
    shown = entries[:LIST_DIRECTORY_MAX_ENTRIES]
    out = "\n".join(shown)
    if len(entries) > len(shown):
        out += f"\n[{len(entries) - len(shown)} more entries not shown]"
    return out


LIST_DIRECTORY_MAX_ENTRIES = 500
READ_FILE_DEFAULT_LIMIT = 5000
READ_FILE_DEFAULT_MAX_CHARS = 100_000


def _human_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.1f} MB"


def _optional_int(x) -> Optional[int]:
    if x is None or isinstance(x, bool) or (isinstance(x, str) and not x.strip()):
        return None
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def read_file(path, offset=None, limit=None, max_chars=None):
    """
    Read a text file, a window of lines at a time.

    ``offset`` is the first line (1-based); a negative offset counts from the end (``-20`` is
    the last 20 lines). ``limit`` is the number of lines (default 5000). The window is also cut
    at a line boundary to fit ``max_chars``. A file that fits is returned exactly as stored;
    a partial read ends with a note giving the line range and the offset for the next call.
    """
    path = _scalar_to_str(path, "")
    off = _optional_int(offset)
    lim = _optional_int(limit)
    budget = _optional_int(max_chars) or READ_FILE_DEFAULT_MAX_CHARS
    budget = max(200, budget)
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except Exception as e:
        return f"Read error: {e}"
    lines = text.splitlines(keepends=True)
    total = len(lines)
    if off is None and lim is None and len(text) <= budget and total <= READ_FILE_DEFAULT_LIMIT:
        return text
    if lim is None or lim < 1:
        lim = READ_FILE_DEFAULT_LIMIT
    if off is None or off == 0:
        start = 0
    elif off < 0:
        start = max(0, total + off)
    else:
        start = off - 1
    if start >= total:
        return f"Read error: offset {off} is past the end of the file ({total} lines)."
    window = lines[start : start + lim]
    kept: list[str] = []
    used = 0
    for ln in window:
        if kept and used + len(ln) > budget:
            break
        if not kept and len(ln) > budget:
            ln = ln[:budget] + "…[line cut]\n"
        kept.append(ln)
        used += len(ln)
    end = start + len(kept)
    body = "".join(kept)
    if start == 0 and end >= total:
        return body
    if not body.endswith("\n"):
        body += "\n"
    note = f"[Showing lines {start + 1}-{end} of {total}."
    if end < total:
        note += f" To read more, call read_file with offset={end + 1}."
    return body + note + "]"


def edit_file(path, old_text, new_text, replace_all=False):
    """Replace an exact piece of text in a file (no regular expressions)."""
    path = _scalar_to_str(path, "")
    if old_text is None or not _scalar_to_str(old_text, ""):
        return "Edit error: old_text is empty. Give the exact text to replace, copied from the file."
    old = _scalar_to_str(old_text, "")
    new = _scalar_to_str(new_text, "")
    if isinstance(replace_all, str):
        replace_all = replace_all.strip().lower() in ("1", "true", "yes", "on")
    if old == new:
        return "Edit error: old_text and new_text are the same."
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    except Exception as e:
        return f"Edit error: {e}"
    count = text.count(old)
    if count == 0:
        hint = ""
        stripped = old.strip()
        if stripped and stripped in text:
            hint = " The text exists with different spaces or line breaks around it; copy it exactly, including indentation."
        return (
            f"Edit error: old_text was not found in {path} (file unchanged).{hint} "
            "Use read_file to see the current contents."
        )
    if count > 1 and not replace_all:
        return (
            f"Edit error: old_text appears {count} times in {path} (file unchanged). "
            "Include more of the surrounding lines so it matches one place, or set replace_all to true."
        )
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text.replace(old, new) if replace_all else text.replace(old, new, 1))
    except Exception as e:
        return f"Edit error: {e}"
    n = count if replace_all else 1
    return f"Edited {path}: replaced {n} occurrence{'s' if n != 1 else ''}."


_GREP_SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        ".tox",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".nox",
        "dist",
        "build",
        ".eggs",
        ".gradle",
        ".idea",
        ".vscode",
    }
)
_GREP_MAX_FILE_BYTES = 2 * 1024 * 1024
_GREP_MAX_OUTPUT_CHARS = 120_000


def _grep_scalar_bool(x, default: bool = False) -> bool:
    if x is None:
        return default
    if isinstance(x, bool):
        return x
    s = str(x).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off", ""):
        return False
    return default


def _grep_file_matches_glob(rel_path: str, pat: str) -> bool:
    if not pat.strip():
        return True
    rel = rel_path.replace(os.sep, "/")
    bn = os.path.basename(rel)
    return fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(bn, pat)


def grep(pattern, path=".", glob_pattern=None, max_matches=200, max_files=8000, ignore_case=False):
    """
    Search for ``pattern`` (Python ``re`` regex) under ``path`` (file or directory).

    Optional ``glob_pattern`` (e.g. ``*.py``) filters relative paths when searching a directory.
    """
    pattern = _scalar_to_str(pattern, "")
    path = _scalar_to_str(path, ".") or "."
    gp = glob_pattern
    glob_pattern = _scalar_to_str(gp, "").strip() if gp is not None else ""
    glob_pattern = glob_pattern or None
    max_matches = max(1, min(_scalar_to_int(max_matches, 200), 5000))
    max_files = max(1, min(_scalar_to_int(max_files, 8000), 50_000))
    ignore_case = _grep_scalar_bool(ignore_case, False)
    if not pattern.strip():
        return "Grep error: pattern is required and must be a non-empty regular expression."
    flags = re.IGNORECASE if ignore_case else 0
    try:
        cre = re.compile(pattern, flags)
    except re.error as e:
        return f"Grep error: invalid regex: {e}"
    root = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(root):
        return f"Grep error: path does not exist: {root!r}"

    lines_out: list[str] = []
    out_len = 0
    total_matches = 0
    files_scanned = 0
    truncated = False

    def emit(line: str) -> bool:
        nonlocal out_len, truncated
        if truncated:
            return False
        if out_len + len(line) + 1 > _GREP_MAX_OUTPUT_CHARS:
            truncated = True
            return False
        lines_out.append(line)
        out_len += len(line) + 1
        return True

    def scan_one_file(fp: str, rel_disp: str) -> bool:
        """Return False if caller should stop scanning (limits or output cap)."""
        nonlocal files_scanned, total_matches, truncated
        if total_matches >= max_matches or truncated:
            return False
        try:
            sz = os.path.getsize(fp)
        except OSError:
            return True
        if sz > _GREP_MAX_FILE_BYTES:
            return True
        if files_scanned >= max_files:
            return False
        files_scanned += 1
        try:
            with open(fp, "rb") as bf:
                probe = bf.read(8192)
            if b"\x00" in probe:
                return True
            with open(fp, "r", encoding="utf-8", errors="replace") as f:
                for lineno, line in enumerate(f, 1):
                    if total_matches >= max_matches:
                        return False
                    if cre.search(line):
                        piece = line.rstrip("\n\r")
                        if len(piece) > 2000:
                            piece = piece[:2000] + "…"
                        if not emit(f"{rel_disp}:{lineno}:{piece}"):
                            return False
                        total_matches += 1
        except (OSError, UnicodeError):
            return not truncated
        return not truncated

    if os.path.isfile(root):
        rel_disp = os.path.basename(root)
        if glob_pattern and not _grep_file_matches_glob(rel_disp, glob_pattern):
            return (
                "Grep: 0 matches (optional glob_pattern did not match this file; "
                "omit glob_pattern or point path at a directory)."
            )
        scan_one_file(root, rel_disp)
    elif os.path.isdir(root):
        stop_walk = False
        for dirpath, dirnames, filenames in os.walk(root):
            if stop_walk:
                break
            dirnames[:] = [
                d
                for d in dirnames
                if d not in _GREP_SKIP_DIR_NAMES and not str(d).endswith(".egg-info")
            ]
            for fn in filenames:
                fp = os.path.join(dirpath, fn)
                rel = os.path.relpath(fp, root).replace(os.sep, "/")
                if glob_pattern and not _grep_file_matches_glob(rel, glob_pattern):
                    continue
                if not scan_one_file(fp, rel):
                    stop_walk = True
                    break
    else:
        return f"Grep error: not a file or directory: {root!r}"

    if not lines_out:
        hint = ""
        if glob_pattern:
            hint = f" (glob_pattern={glob_pattern!r})"
        return f"Grep: 0 matches under {root!r}{hint}."

    footer = []
    footer.append(f"[Grep summary] matches={total_matches} files_opened={files_scanned}")
    if truncated or total_matches >= max_matches or files_scanned >= max_files:
        footer.append(
            "[Grep limits] Output or match/file budget was reached; narrow pattern, path, or glob_pattern "
            "or raise max_matches / max_files."
        )
    body = "\n".join(lines_out)
    return body + "\n" + "\n".join(footer)


FIND_FILES_DEFAULT_MAX = 200


def _path_glob_regex(pattern: str) -> "re.Pattern[str]":
    """Glob for relative paths: ``*`` and ``?`` stay inside one folder, ``**/`` spans any (or none)."""
    out: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z", re.IGNORECASE)


def find_files(pattern, path=".", max_results=FIND_FILES_DEFAULT_MAX):
    """
    Find files by name. ``pattern`` is a glob matched against the file name (``*.py``) or,
    when it contains ``/``, against the path relative to ``path`` (``src/**/*.md``).
    Returns one relative path per line, sorted. Skips the same folders as ``grep``.
    """
    pattern = _scalar_to_str(pattern, "").strip()
    path = _scalar_to_str(path, ".").strip() or "."
    limit = max(1, min(_scalar_to_int(max_results, FIND_FILES_DEFAULT_MAX), 5000))
    if not pattern:
        return "Find error: pattern is required, for example *.py or test_*."
    root = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(root):
        return f"Find error: not a directory: {root!r}"
    by_path = "/" in pattern
    if by_path:
        rx = _path_glob_regex(pattern)
    # A bare word such as "config" is taken to mean "name contains config".
    name_pat = pattern if any(c in pattern for c in "*?[") else f"*{pattern}*"
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames if d not in _GREP_SKIP_DIR_NAMES and not str(d).endswith(".egg-info")
        ]
        for fn in filenames:
            rel = os.path.relpath(os.path.join(dirpath, fn), root).replace(os.sep, "/")
            if by_path:
                ok = rx.match(rel) is not None
            else:
                ok = fnmatch.fnmatch(fn.lower(), name_pat.lower())
            if ok:
                found.append(rel)
    if not found:
        return f"No files match {pattern!r} under {root!r}."
    found.sort(key=str.lower)
    shown = found[:limit]
    out = "\n".join(shown)
    if len(found) > len(shown):
        out += f"\n[{len(found) - len(shown)} more files not shown; use a narrower pattern or path]"
    return out


_TASK_STATUS_ALIASES = {
    "done": "done",
    "complete": "done",
    "completed": "done",
    "finished": "done",
    "x": "done",
    "in_progress": "in_progress",
    "in progress": "in_progress",
    "inprogress": "in_progress",
    "doing": "in_progress",
    "active": "in_progress",
    "started": "in_progress",
    "pending": "pending",
    "todo": "pending",
    "to do": "pending",
    "not started": "pending",
    "open": "pending",
    "": "pending",
}
_TASK_MARKS = {"done": "[x]", "in_progress": "[>]", "pending": "[ ]"}


def task_list(tasks) -> str:
    """
    Render the model's checklist. The tool keeps no state: the model sends the whole list each
    time and the rendered list (with what to do next) comes back into the conversation.
    """
    if isinstance(tasks, str):
        tasks = [ln.strip(" -*\t") for ln in tasks.splitlines() if ln.strip(" -*\t")]
    if not isinstance(tasks, list) or not tasks:
        return (
            "Task list error: tasks must be a non-empty list. Each item needs the task text and "
            "a status: pending, in_progress or done."
        )
    rows: list[tuple[str, str]] = []
    for item in tasks:
        if isinstance(item, dict):
            text = _scalar_to_str(
                item.get("task") or item.get("title") or item.get("content") or item.get("description"), ""
            ).strip()
            raw = _scalar_to_str(item.get("status"), "").strip().lower()
            if item.get("done") is True:
                raw = "done"
        else:
            text, raw = _scalar_to_str(item, "").strip(), ""
        if not text:
            continue
        rows.append((text, _TASK_STATUS_ALIASES.get(raw, "pending")))
    if not rows:
        return "Task list error: no task had any text."
    n_done = sum(1 for _t, st in rows if st == "done")
    lines = [f"Task list ({n_done} of {len(rows)} done):"]
    lines += [f"{_TASK_MARKS[st]} {text}" for text, st in rows]
    if n_done == len(rows):
        lines.append("All tasks are done. Give the user the final answer.")
    else:
        nxt = next((t for t, st in rows if st == "in_progress"), None) or next(
            t for t, st in rows if st != "done"
        )
        lines.append(f"Next: {nxt}")
    return "\n".join(lines)


def _confined_get(url, **kw):
    """``requests.get``, kept to public addresses when the session calling is confined."""
    from agentlib import confine

    return confine.get(requests.get, url, **kw)


def download_file(url, path):
    url = _scalar_to_str(url, "")
    path = _scalar_to_str(path, "")
    try:
        resp = _confined_get(url, timeout=20)
        resp.raise_for_status()
        parent = os.path.dirname(os.path.abspath(path))
        if parent and not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)
        with open(path, "wb") as f:
            f.write(resp.content)
        return f"File downloaded to {path}."
    except Exception as e:
        return f"Download error: {e}"


def replace_text(path, pattern, replacement, replace_all=True):
    path = _scalar_to_str(path, "")
    pattern = _scalar_to_str(pattern, "")
    replacement = _scalar_to_str(replacement, "")
    if replace_all is None:
        replace_all = True
    if isinstance(replace_all, str):
        replace_all = replace_all.strip().lower() in ("1", "true", "yes", "on")
    try:
        with open(path, "r") as f:
            text = f.read()
        count = 0 if bool(replace_all) else 1
        new_text, n_subs = re.subn(pattern, replacement, text, count=count)
        if n_subs == 0:
            return (
                f"No matches in {path} for the given regex (file left unchanged). "
                "The pattern is a regular expression, so characters like . ( ) [ ] * + ? must be escaped. "
                "To replace exact text, use edit_file instead."
            )
        with open(path, "w") as f:
            f.write(new_text)
        if n_subs == 1:
            return f"Replaced 1 occurrence in {path}."
        return f"Replaced {n_subs} occurrences in {path}."
    except Exception as e:
        return f"Replace error: {e}"


def call_python(code, globals=None):
    code = _scalar_to_str(code, "")
    reject = call_python_code_rejected_reason(code)
    if reject:
        return (
            "Exec error: not valid Python source (call_python only runs Python, not shell scripts or prose). "
            f"{reject}. To give the user text or a file, use write_file or answer directly."
        )
    try:
        compiled = compile(code, "<call_python>", "exec")
    except SyntaxError as e:
        return (
            "Exec error: not valid Python source (call_python only runs Python, not shell scripts or prose). "
            f"{e.msg} at line {e.lineno}. To give the user text or a file, use write_file or answer directly."
        )
    except Exception as e:
        return f"Exec error: could not compile code: {e}"
    g = dict(globals) if isinstance(globals, dict) else {}
    local_vars: dict = {}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compiled, g, local_vars)
    except Exception as e:
        out = buf.getvalue()
        prefix = f"STDOUT (partial, before error):\n{out.rstrip()}\n\n" if out.strip() else ""
        return f"{prefix}Exec error: {e}"
    out = buf.getvalue().rstrip()
    to_dump = {
        k: v
        for k, v in local_vars.items()
        if not (isinstance(k, str) and k.startswith("__"))
        and not isinstance(v, (types.ModuleType, types.FunctionType, type))
    }
    try:
        j = json.dumps(to_dump, default=str, ensure_ascii=False, indent=2, sort_keys=True)
    except Exception as e:
        j = f"(error encoding locals as JSON: {e}; keys: {list(to_dump.keys())!r})"
    if not out:
        return j
    return f"STDOUT:\n{out}\n\n--- locals (JSON) ---\n{j}"


RUN_COMMAND_DEFAULT_TIMEOUT_S = 60
RUN_COMMAND_MAX_TIMEOUT_S = 600


def run_command(command, cwd: Optional[str] = None, timeout=None):
    """Run a shell command; the result always ends with the exit code."""
    command = _scalar_to_str(command, "")
    if not command.strip():
        return "Command error: command is empty."
    t = _optional_int(timeout) or RUN_COMMAND_DEFAULT_TIMEOUT_S
    t = max(1, min(t, RUN_COMMAND_MAX_TIMEOUT_S))
    try:
        cwd0 = None
        if isinstance(cwd, str) and cwd.strip():
            cwd0 = os.path.abspath(os.path.expanduser(cwd.strip()))
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=t,
            cwd=cwd0,
        )
    except subprocess.TimeoutExpired:
        return (
            f"Command error: timed out after {t} seconds and was stopped. "
            f"For a slow command, pass a larger timeout (up to {RUN_COMMAND_MAX_TIMEOUT_S})."
        )
    except Exception as e:
        return f"Command error: {e}"
    status = "success" if result.returncode == 0 else "failed"
    return f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}\nExit code: {result.returncode} ({status})"


def _settings_get_bool(settings: Any, group: str, key: str, default: bool) -> bool:
    if settings is None:
        return default
    try:
        return bool(settings.get_bool((group, key), default=default))  # type: ignore[attr-defined]
    except Exception:
        return default


def _response_looks_like_pdf(resp: requests.Response, body: bytes) -> bool:
    ct = ""
    try:
        hdr = getattr(resp, "headers", None)
        if hdr is not None:
            ct = (hdr.get("Content-Type") or "").lower()
    except Exception:
        ct = ""
    if "application/pdf" in ct:
        return True
    sample = body[:8]
    return sample.startswith(b"%PDF")


def _pdf_bytes_to_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        return "(PDF text extraction unavailable: pypdf is not installed.)"
    try:
        reader = PdfReader(io.BytesIO(data))
        parts: list[str] = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                parts.append(t)
        return "\n\n".join(parts).strip()
    except Exception as e:
        return f"(Could not parse PDF: {e})"


# Pages fetched a moment ago, so that reading one in parts, or again with another ``find``,
# does not download it again: url -> (when, final url, "pdf" or "html", text). Kept briefly
# and dropped when a new line is run (``AgentSession.execute_line``), so a request that
# checks a page for changes sees the page as it is now.
_PAGE_CACHE: "dict[str, tuple]" = {}
_PAGE_CACHE_SECONDS = 120
_PAGE_CACHE_PAGES = 8
_PAGE_CACHE_LOCK = threading.Lock()


def _kept_page(url: str) -> Optional[tuple]:
    with _PAGE_CACHE_LOCK:
        hit = _PAGE_CACHE.get(url)
        if hit is not None and time.time() - hit[0] > _PAGE_CACHE_SECONDS:
            _PAGE_CACHE.pop(url, None)
            hit = None
        return hit


def _keep_page(url: str, final_url: str, kind: str, text: str) -> None:
    with _PAGE_CACHE_LOCK:
        _PAGE_CACHE.pop(url, None)
        _PAGE_CACHE[url] = (time.time(), final_url, kind, text)
        while len(_PAGE_CACHE) > _PAGE_CACHE_PAGES:
            _PAGE_CACHE.pop(next(iter(_PAGE_CACHE)))


def forget_fetched_pages() -> None:
    with _PAGE_CACHE_LOCK:
        _PAGE_CACHE.clear()


def _page_result(prefix: str, kind: str, text: str, *, find: str, max_chars: int, part: int) -> str:
    """What the model is given of a fetched page or PDF whose content is ``text``."""
    from agentlib.tools.pagetext import cut_note, page_report, part_of, select_passages

    if kind == "pdf":
        head = prefix + "Content-Type: PDF (extracted text)\n\n"
        if not text.strip():
            return head + "(No extractable text from this PDF; it may be image-only or encrypted.)"
        if part > 0:
            return head + part_of(text, part, max_chars)
        shown, cut = select_passages(text, find, max_chars)
        if cut:
            shown += "\n\n[Document cut: " + cut_note(text, len(shown), max_chars) + " To jump to something, call fetch_page again with find set to what you need.]"
        return head + shown
    title, excerpt = page_report(text, find=find, max_chars=max_chars, part=part)
    excerpt = (excerpt or "").strip()
    if excerpt:
        parts = [prefix]
        if (title or "").strip():
            parts.append(f"Title: {(title or '').strip()}\n\n")
        parts.append(excerpt)
        return "".join(parts)
    plain = re.sub(r"<[^>]*>", " ", text)
    plain = re.sub(r"\s+", " ", plain).strip()
    return prefix + plain[:5000]


def _fetch_single_page(
    url: str, *, settings: Any = None, find: str = "", max_chars: int = FETCH_PAGE_BODY_TEXT_MAX, part: int = 0
) -> str:
    url = _scalar_to_str(url, "").strip()
    if not url:
        return "Fetch error: empty url string."
    if not re.match(r"^https?://", url, re.IGNORECASE):
        return f"Fetch error: URL must start with http:// or https:// (got {url!r})."
    kept = _kept_page(url)
    if kept is not None:
        _when, final_url, kind, text = kept
        prefix = f"Fetched URL: {url}\nFinal URL: {final_url}\n\n"
        return _page_result(prefix, kind, text, find=find, max_chars=max_chars, part=part)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
    }
    last_exc: Optional[BaseException] = None
    for attempt in (0, 1):
        timeout = 12.0 if attempt == 0 else 22.0
        try:
            resp = _confined_get(url, headers=headers, timeout=timeout, allow_redirects=True)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            last_exc = e
            if attempt == 0:
                time.sleep(0.35)
                continue
            return f"Fetch error: {e}"
        except requests.exceptions.RequestException as e:
            return f"Fetch error: {e}"
        st = int(resp.status_code)
        if st in (429, 500, 502, 503, 504) and attempt == 0:
            time.sleep(0.4)
            continue
        if st >= 400:
            return (
                f"Fetch error: HTTP {st} for this URL. "
                "If access is denied, try a different page (docs, help, or search_web for an official link). "
                "Do not use run_command with curl."
            )
        final_url = resp.url
        raw_bytes = getattr(resp, "content", b"") or b""
        prefix = f"Fetched URL: {url}\nFinal URL: {final_url}\n\n"
        if attempt == 1:
            prefix = "[After automatic retry] " + prefix

        if _response_looks_like_pdf(resp, raw_bytes):
            if not _settings_get_bool(settings, "agent", "fetch_page_pdf_to_text", True):
                return (
                    prefix
                    + "Content-Type: PDF (binary). Text extraction is disabled "
                    "(agent.fetch_page_pdf_to_text=false). Enable it to receive extracted text.\n"
                )
            kind, text = "pdf", _pdf_bytes_to_text(raw_bytes)
        else:
            kind, text = "html", resp.text or ""
        _keep_page(url, final_url, kind, text)
        return _page_result(prefix, kind, text, find=find, max_chars=max_chars, part=part)
    if last_exc is not None:
        return f"Fetch error: {last_exc}"
    return f"Fetch error: could not retrieve {url!r} after retry."


def fetch_page(
    url_or_params: Union[str, dict, None] = None,
    *,
    settings: Any = None,
    max_chars: int = FETCH_PAGE_BODY_TEXT_MAX,
) -> str:
    """
    Fetch one or more http(s) URLs and return their text.

    - Pass a string URL (single fetch; used by search_web helpers).
    - Pass a parameters dict with ``url`` and/or ``urls`` (non-empty strings) and optionally
      ``find``: what the caller is looking for. A page longer than its share of ``max_chars``
      is cut to its opening plus the parts that match ``find``. ``part`` (from 1) reads one
      page in order instead, a share of ``max_chars`` at a time.

    A page is kept for two minutes after it is fetched, and no longer than the request
    that fetched it, so reading it in parts, or again with another ``find``, does not
    download it again.
    """
    find = ""
    part = 0
    if isinstance(url_or_params, dict):
        find = _scalar_to_str(url_or_params.get("find"), "").strip()
        try:
            part = max(0, int(str(url_or_params.get("part") or 0).strip()))
        except ValueError:
            return "Fetch error: part is a number, 1 or more."
    urls: list[str]
    if isinstance(url_or_params, str):
        u = url_or_params.strip()
        urls = [u] if u else []
    elif isinstance(url_or_params, dict):
        urls = normalize_fetch_urls(url_or_params, scalar_to_str_fn=_scalar_to_str)
    elif url_or_params is None:
        urls = []
    else:
        urls = []

    if not urls:
        return (
            "Fetch error: no URL given. Provide url (one http/https URL) or urls (a list of them)."
        )
    if len(urls) > FETCH_PAGE_MAX_URLS_PER_CALL:
        return (
            f"Fetch error: at most {FETCH_PAGE_MAX_URLS_PER_CALL} URLs per fetch_page call "
            f"(got {len(urls)}). Split into multiple tool calls."
        )

    if part and len(urls) > 1:
        return "Fetch error: part reads one page in order; give a single url with it."
    per_page = max(1500, (int(max_chars) - 300) // len(urls))
    parts_out: list[str] = []
    for i, u in enumerate(urls, start=1):
        block = _fetch_single_page(u, settings=settings, find=find, max_chars=per_page, part=part)
        if len(urls) > 1:
            header = f"=== Page {i}/{len(urls)} ===\n"
            parts_out.append(header + block)
        else:
            parts_out.append(block)
    return "\n\n---\n\n".join(parts_out)


def use_git(params) -> str:
    """Vetted git operations via argument lists (no shell)."""
    p = params if isinstance(params, dict) else {}
    op = _scalar_to_str(p.get("op") or p.get("operation"), "").strip().lower()
    wt = _scalar_to_str(p.get("worktree") or p.get("cwd") or p.get("path") or "", "").strip()
    try:
        cwd0 = os.path.abspath(os.path.expanduser(wt)) if wt else os.getcwd()
    except Exception:
        cwd0 = os.getcwd()
    if not os.path.isdir(cwd0):
        return f"use_git error: worktree is not a directory: {cwd0}"

    def _git_run(args: list, timeout: int = 180) -> str:
        try:
            r = subprocess.run(
                ["git", *args],
                cwd=cwd0,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            out = (r.stdout or "").rstrip()
            err = (r.stderr or "").rstrip()
            lines = []
            if out:
                lines.append(out)
            if err:
                lines.append("STDERR:\n" + err)
            lines.append(f"(exit {r.returncode})")
            return "\n".join(lines)
        except Exception as e:
            return f"use_git error: {e}"

    check = subprocess.run(
        ["git", "-C", cwd0, "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if check.returncode != 0:
        return (
            f"use_git error: not a git work tree (or git missing): {cwd0}\n"
            f"{(check.stderr or check.stdout or '').strip()}"
        )

    def _repo_path(one: str) -> str:
        s = str(one).strip()
        if not s:
            return s
        pth = os.path.expanduser(s)
        if not os.path.isabs(pth):
            pth = os.path.join(cwd0, pth)
        return os.path.normpath(pth)

    if not op:
        return "use_git error: op is required (status, log, diff, add, commit, push, pull, branch)."
    if op in ("status", "st"):
        return _git_run(["status", "-sb"])
    if op == "log":
        n = _scalar_to_int(p.get("n") or p.get("lines"), 20)
        if n < 1:
            n = 20
        n = min(int(n), 200)
        return _git_run(["log", "--oneline", f"-n{n}"])
    if op == "diff":
        stg = p.get("staged")
        if isinstance(stg, str):
            stg = stg.strip().lower() in ("1", "true", "yes", "on")
        return _git_run(["diff", "--staged"] if stg else ["diff"])
    if op == "add":
        paths = p.get("paths")
        if paths is None and p.get("path"):
            paths = [p.get("path")]
        if isinstance(paths, str):
            paths = [paths]
        if not isinstance(paths, list) or not paths:
            return "use_git error: add requires parameters.paths (non-empty list of path strings)."
        args = ["add", "--"]
        for one in paths:
            args.append(_repo_path(str(one)))
        return _git_run(args)
    if op == "commit":
        msg = _scalar_to_str(p.get("message") or p.get("m"), "").strip()
        if not msg:
            return "use_git error: commit requires parameters.message."
        return _git_run(["commit", "-m", msg], timeout=120)
    if op == "push":
        rem = _scalar_to_str(p.get("remote"), "origin").strip() or "origin"
        br = _scalar_to_str(p.get("branch"), "").strip()
        args = ["push", rem]
        if br:
            args.append(br)
        return _git_run(args, timeout=300)
    if op == "pull":
        rem = _scalar_to_str(p.get("remote"), "origin").strip() or "origin"
        br = _scalar_to_str(p.get("branch"), "").strip()
        args = ["pull", rem]
        if br:
            args.append(br)
        return _git_run(args, timeout=300)
    if op in ("branch", "branches"):
        return _git_run(["branch", "-a", "-vv"])
    return f"use_git error: unknown op {op!r} (try status, log, diff, add, commit, push, pull, branch)."


def search_web(query, params: Optional[dict] = None, *, settings=None) -> str:
    from . import websearch

    def _fp(u: str) -> str:
        return fetch_page(u, settings=settings)

    return websearch.search_web(
        str(query or ""),
        params=params,
        settings=settings,
        fetch_page=_fp,
    )


def search_web_fetch_top(
    query, params: Optional[dict] = None, *, settings=None, max_chars: int = 12000
) -> str:
    from . import websearch

    def _fp(u: str) -> str:
        return fetch_page(u, settings=settings)

    return websearch.search_web_fetch_top(
        str(query or ""),
        params=params,
        settings=settings,
        fetch_page=_fp,
        max_chars=max_chars,
    )

