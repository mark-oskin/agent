"""Save a whole working session to a file and bring it back (``/session save``, ``/session load``).

A session file holds the settings, every open agent (its conversation, model, tools, skill,
directory, shells and schedule) and, in ``agent_tui``, which agent was in view. This module
turns one agent or the settings into plain data and back; the host decides which agents there
are (one in the plain REPL, every lane in ``agent_tui``).

Never written: API keys and MCP server definitions (they can hold secrets). On load, the
ones in effect are kept.
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import os
import re
import shlex
import shutil
from typing import Any, Dict, List, Optional, Tuple

VERSION = 1
KIND = "agent-session"
DEFAULT_NAME = "default"
AUTOSAVE_NAME = "autosave"
AUTOSAVE_PREVIOUS_NAME = "autosave-previous"
SESSIONS_DIR = "~/.agent_sessions"

_SECRET_KEY_RE = re.compile(r"api_key|token|password|secret", re.I)
# Settings left alone on load: they may carry credentials, or are about the file on disk.
_SETTINGS_NOT_SAVED = frozenset({"mcp_servers"})


# --- where files live ----------------------------------------------------------------------


def sessions_dir() -> str:
    return os.path.expanduser(SESSIONS_DIR)


def resolve_path(name: str, cwd: str) -> str:
    """A bare name is a file in the sessions directory; anything path-like is used as a path.

    ``autosave`` is the latest automatic save for the directory ``cwd``, and
    ``autosave-previous`` the one before it.
    """
    raw = (name or "").strip() or DEFAULT_NAME
    if raw.lower() in (AUTOSAVE_NAME, AUTOSAVE_PREVIOUS_NAME):
        latest = latest_autosave() or autosave_candidates("")[0]  # by the directory the program started in
        return previous_path(latest) if raw.lower() == AUTOSAVE_PREVIOUS_NAME else latest
    if os.sep in raw or raw.startswith(("~", ".")) or raw.lower().endswith(".json"):
        p = os.path.expanduser(raw)
        return p if os.path.isabs(p) else os.path.abspath(os.path.join(cwd or os.getcwd(), p))
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).strip("-") or DEFAULT_NAME
    return os.path.join(sessions_dir(), safe + ".json")


def list_saved() -> List[Tuple[str, str, int]]:
    """``(name, saved_at, number of agents)`` for each file in the sessions directory, newest first."""
    out = []
    d = sessions_dir()
    try:
        names = [n for n in os.listdir(d) if n.endswith(".json")]
    except OSError:
        return []
    for n in names:
        try:
            with open(os.path.join(d, n), "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("kind") != KIND:
                continue
            out.append((n[:-5], str(data.get("saved_at") or ""), len(data.get("agents") or [])))
        except Exception:
            continue
    return sorted(out, key=lambda r: r[1], reverse=True)


def write_file(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)  # conversations are private
    except OSError:
        pass


# The automatic save belongs to a working directory, so two projects do not overwrite each
# other, and to one running program: a second one started in the same directory takes the
# next free name (autosave-NAME-2). ``_autosave`` holds this run's choice.
_autosave: Dict[str, Any] = {"path": None, "rotated": False}


def reset_autosave_for_tests() -> None:
    _autosave.update(path=None, rotated=False)


def _dir_key(cwd: str) -> str:
    real = os.path.realpath(cwd or os.getcwd())
    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", os.path.basename(real)).strip("-") or "root"
    return f"{name}-{hashlib.sha1(real.encode('utf-8')).hexdigest()[:8]}"


def _owner_alive(path: str) -> bool:
    """True when the program that wrote ``path`` is another one that is still running."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            pid = int(json.load(f).get("pid") or 0)
    except Exception:
        return False
    if pid <= 0 or pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def autosave_candidates(cwd: str) -> List[str]:
    base = f"{AUTOSAVE_NAME}-{_dir_key(cwd)}"
    return [os.path.join(sessions_dir(), base + (f"-{i}" if i > 1 else "") + ".json") for i in range(1, 10)]


def autosave_path(cwd: str = "") -> str:
    """Where this run saves automatically (chosen once: the first name no other run is using)."""
    if _autosave["path"] is None:
        options = autosave_candidates(cwd)
        _autosave["path"] = next((p for p in options if not _owner_alive(p)), options[-1])
    return _autosave["path"]


def latest_autosave(cwd: str = "") -> str:
    """The most recent automatic save for this directory that no running program owns ("" if none)."""
    found = [p for p in autosave_candidates(cwd) if os.path.isfile(p) and not _owner_alive(p)]
    return max(found, key=os.path.getmtime) if found else ""


def previous_path(path: str) -> str:
    return path[:-5] + "-previous.json"


def data_dir(path: str) -> str:
    """Where a session file keeps its conversations: ``NAME.data`` beside ``NAME.json``."""
    return (path[:-5] if path.lower().endswith(".json") else path) + ".data"


def rotate_autosave_once(cwd: str = "") -> None:
    """Before the first automatic save of a run: keep what the last run left as
    ``...-previous``, so starting a new conversation does not destroy the one before."""
    if _autosave["rotated"]:
        return
    _autosave["rotated"] = True
    path = autosave_path(cwd)
    if not os.path.isfile(path):
        return
    prev = previous_path(path)
    try:
        shutil.rmtree(data_dir(prev), ignore_errors=True)
        os.replace(path, prev)
        if os.path.isdir(data_dir(path)):
            os.replace(data_dir(path), data_dir(prev))
    except OSError:
        pass


# --- conversations: an append-only history, and the part of the context that is not in it -----
#
# A conversation can be megabytes, and a save may happen after every turn. So nothing large
# is rewritten: new history entries are appended to ``NN-name.history.jsonl``, and what the
# last compaction left (``NN-name.base.json``) is written only when a compaction happened.
# The context is that base followed by the history from ``hist_from`` on.


def _stem(index: int, name: str) -> str:
    return f"{index:02d}-" + (re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-") or "agent")


def collect_conversation(session: Any, path: str, index: int, name: str, *, full: bool = False):
    """What must be written to save ``session``'s conversation under session file ``path``.

    Returns ``(pointer, ops)``: ``pointer`` goes into the agent's entry of the state file;
    ``ops`` are ``(mode, file, payload)`` with mode ``"append"``/``"lines"`` (history entries)
    or ``"json"``. Reads the session once, so it is safe to call on a UI thread and run the
    ops elsewhere. Only what changed since the last call for this ``path`` is included,
    unless ``full``.
    """
    ddir = data_dir(path)
    stem = _stem(index, name)
    hist_file = os.path.join(ddir, stem + ".history.jsonl")
    base_file = os.path.join(ddir, stem + ".base.json")
    history = session.history
    n = len(history)
    base_len, hist_from, gen = int(session._ctx_base_len), int(session._ctx_base_hist), int(session._ctx_gen)
    cache = session.__dict__.setdefault("_save_cache", {}).setdefault((path, stem), {"hist": None, "gen": None})
    ops: List[tuple] = []
    known = cache["hist"]
    if full or known is None or known > n or not os.path.isfile(hist_file):
        ops.append(("lines", hist_file, list(history[:n])))
    elif known < n:
        ops.append(("append", hist_file, list(history[known:n])))
    if full or cache["gen"] != gen or not os.path.isfile(base_file):
        ops.append(("json", base_file, list(session.messages[:base_len])))
    cache["hist"], cache["gen"] = n, gen
    pointer = {
        "history_file": os.path.basename(hist_file),
        "base_file": os.path.basename(base_file),
        "hist_from": min(hist_from, n),
        "hist_len": n,
    }
    return pointer, ops


def run_ops(ops: List[tuple]) -> None:
    for mode, file, payload in ops:
        os.makedirs(os.path.dirname(file), exist_ok=True)
        if mode == "json":
            tmp = file + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, default=str)
            os.replace(tmp, file)
        else:
            with open(file, "a" if mode == "append" else "w", encoding="utf-8") as f:
                for entry in payload:
                    f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        try:
            os.chmod(file, 0o600)
        except OSError:
            pass


def prepare_save(
    path: str,
    host: str,
    settings: Any,
    agents: List[tuple],
    *,
    active: str = "",
    extra: Optional[dict] = None,
    full: bool = False,
    skip_conversation_of: Any = (),
):
    """``(state, ops)`` for saving ``agents`` (``(session, name)`` pairs) to ``path``.

    A session in ``skip_conversation_of`` (one in the middle of a turn) keeps the pointer of
    its last save, so its files are not touched while it is writing to its conversation.
    """
    entries, ops = [], []
    for i, (sess, name) in enumerate(agents):
        entry = snapshot_agent(sess, name)
        last = sess.__dict__.setdefault("_save_pointer", {})
        if sess in skip_conversation_of and (path, i, name) in last:
            pointer = last[(path, i, name)]
        else:
            sess.history_sync()
            pointer, more = collect_conversation(sess, path, i, name, full=full)
            ops.extend(more)
            last.clear()
            last[(path, i, name)] = pointer
        entry["conversation"] = pointer
        entries.append(entry)
    return new_file(host, snapshot_settings(settings), entries, active=active, extra=extra), ops


def save_session(path: str, host: str, settings: Any, agents: List[tuple], **kw) -> dict:
    """Save now, writing every conversation file whole (``/session save``)."""
    state, ops = prepare_save(path, host, settings, agents, full=True, **kw)
    keep = {os.path.basename(f) for _m, f, _p in ops}
    ddir = data_dir(path)
    if os.path.isdir(ddir):
        for old in os.listdir(ddir):  # files of agents that are no longer part of the session
            if old not in keep and old.endswith((".history.jsonl", ".base.json")):
                try:
                    os.remove(os.path.join(ddir, old))
                except OSError:
                    pass
    run_ops(ops)
    write_file(path, state)
    return state


def save_autosave(host: str, settings: Any, agents: List[tuple], *, cwd: str = "", **kw) -> None:
    """The automatic save, done here and now (the plain REPL, and on quit)."""
    rotate_autosave_once(cwd)
    state, ops = prepare_save(autosave_path(cwd), host, settings, agents, **kw)
    run_ops(ops)
    write_file(autosave_path(cwd), state)


def load_conversation(path: str, agent: dict) -> Tuple[list, list, int]:
    """``(messages, history, base_len)`` of a saved agent."""
    if isinstance(agent.get("messages"), list):  # a file from before conversations had their own files
        msgs = copy.deepcopy(agent["messages"])
        return msgs, [dict(m) for m in msgs if isinstance(m, dict)], 0
    ptr = agent.get("conversation") if isinstance(agent.get("conversation"), dict) else {}
    ddir = data_dir(path)
    history: list = []
    try:
        with open(os.path.join(ddir, str(ptr.get("history_file") or "")), "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue  # a line cut short by a crash mid-write
                if isinstance(entry, dict):
                    history.append(entry)
    except OSError:
        pass
    history = history[: int(ptr.get("hist_len") or len(history))]
    base: list = []
    try:
        with open(os.path.join(ddir, str(ptr.get("base_file") or "")), "r", encoding="utf-8") as f:
            loaded = json.load(f)
        base = [m for m in loaded if isinstance(m, dict)] if isinstance(loaded, list) else []
    except (OSError, ValueError):
        pass
    tail = [
        {k: v for k, v in e.items() if k != "time"}
        for e in history[int(ptr.get("hist_from") or 0) :]
        if e.get("role") != "note"
    ]
    return base + tail, history, len(base)


def auto_save_on(settings: Any) -> bool:
    try:
        return bool(settings.get_bool(("agent", "auto_save"), False))
    except Exception:
        return False


def read_file(path: str) -> Tuple[Optional[dict], str]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None, f"no session file at {path}"
    except Exception as e:
        return None, f"could not read {path}: {e}"
    if not isinstance(data, dict) or data.get("kind") != KIND or not isinstance(data.get("agents"), list):
        return None, f"{path} is not a session file"
    if int(data.get("version") or 0) > VERSION:
        return None, f"{path} was written by a newer version of the agent"
    if not data["agents"]:
        return None, f"{path} holds no agents"
    return data, ""


def new_file(host: str, settings: dict, agents: List[dict], *, active: str = "", extra: Optional[dict] = None) -> dict:
    data = {
        "kind": KIND,
        "version": VERSION,
        "saved_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "pid": os.getpid(),
        "host": host,
        "settings": settings,
        "active": active,
        "agents": agents,
    }
    data.update(extra or {})
    return data


# --- settings ------------------------------------------------------------------------------


def snapshot_settings(settings: Any) -> dict:
    """Every setting as it is now, without credentials."""
    out: Dict[str, dict] = {}
    for group, mapping in (settings.as_groups_dict() or {}).items():
        if not isinstance(mapping, dict):
            continue
        out[group] = {
            k: v for k, v in mapping.items() if k not in _SETTINGS_NOT_SAVED and not _SECRET_KEY_RE.search(str(k))
        }
    return out


def restore_settings(settings: Any, data: object) -> List[str]:
    """Apply saved settings. Returns the names this version does not have."""
    if not isinstance(data, dict):
        return []
    clean = {
        g: {k: v for k, v in m.items() if k not in _SETTINGS_NOT_SAVED and not _SECRET_KEY_RE.search(str(k))}
        for g, m in data.items()
        if isinstance(m, dict)
    }
    return list(settings.apply_prefs(clean) or [])


# --- one agent -----------------------------------------------------------------------------


def _profile_out(profile: Any) -> Optional[dict]:
    if profile is None:
        return None
    return {
        "backend": getattr(profile, "backend", "ollama"),
        "base_url": getattr(profile, "base_url", "") or "",
        "model": getattr(profile, "model", "") or "",
        "request_options": copy.deepcopy(getattr(profile, "request_options", {}) or {}),
    }


def _profile_in(session: Any, data: object, current: Any) -> Any:
    """A profile from saved data; the API key is taken from the one in use for the same endpoint."""
    if not isinstance(data, dict):
        return current
    key = ""
    if current is not None and (getattr(current, "base_url", "") or "") == (data.get("base_url") or ""):
        key = getattr(current, "api_key", "") or ""
    return session._LlmProfile(
        backend=str(data.get("backend") or "ollama"),
        base_url=str(data.get("base_url") or ""),
        model=str(data.get("model") or ""),
        api_key=key,
        request_options=dict(data.get("request_options") or {}),
    )


def snapshot_agent(session: Any, name: str) -> dict:
    """Everything about an agent except its conversation (see :func:`collect_conversation`)."""
    from agentlib.scheduler import SCHEDULER

    shells = []
    for sh in session.shells.shells.values():
        shells.append(
            {
                "name": sh.name,
                "remote": sh.remote,
                "ssh_args": list(sh.ssh_args or []),
                "host": sh.host,
                "cwd": sh.cwd,
                "managed": bool(getattr(sh, "managed", False)),
            }
        )
    explicit = bool(getattr(session, "_system_prompt_explicit", False))
    return {
        "name": name,
        "cwd": session.session_cwd,
        "primary_llm": _profile_out(session.primary_profile),
        "reviewer_llm": _profile_out(session.reviewer_hosted_profile),
        "reviewer_ollama_model": session.reviewer_ollama_model,
        "second_opinion_on": bool(session.second_opinion_on),
        "cloud_ai_enabled": bool(session.cloud_ai_enabled),
        "enabled_tools": sorted(session.enabled_tools),
        "enabled_toolsets": sorted(session.enabled_toolsets),
        "mcp_tools_opt_out": bool(getattr(session, "mcp_tools_opt_out", False)),
        "skill": session.session_skill,
        "system_prompt": session.session_system_prompt if explicit else None,
        "system_prompt_path": session.session_system_prompt_path if explicit else None,
        "last_query": session.repl_last_user_query,
        "last_answer": session.repl_last_assistant_answer,
        "extensions": [
            {"path": e.path, "flags": sorted(e.load_flags)} for e in getattr(session, "_repl_extensions_loaded", [])
        ],
        "shells": shells,
        "current_shell": session.shells.current,
        "schedule": [
            {
                "name": j.name,
                "command": j.command,
                "next_run": j.next_run,
                "interval": j.interval,
                "remaining": j.remaining,
                "runs": j.runs,
            }
            for j in SCHEDULER.jobs(session)
        ],
    }


def restore_agent(session: Any, data: dict, path: str = "") -> List[str]:
    """Put a saved agent's state into ``session``. Returns notes for the user.

    Shells and extensions are separate (:func:`restore_shells`, :func:`restore_extensions`): they
    run commands, which a host must not do on its UI thread.
    """
    notes: List[str] = []
    messages, history, base_len = load_conversation(path, data)
    session.messages = messages
    session.history = history
    session._history_mark = len(messages)
    session._ctx_base_len = base_len
    session._ctx_base_hist = len(history) - (len(messages) - base_len)
    session._ctx_gen = int(getattr(session, "_ctx_gen", 0)) + 1
    session.__dict__.pop("_save_cache", None)
    session.__dict__.pop("_save_pointer", None)
    session.__dict__.pop("_context_usage_note", None)
    cwd = str(data.get("cwd") or "")
    if cwd and os.path.isdir(cwd):
        session.session_cwd = cwd
        session._rebind_session_fs_tools()
    elif cwd:
        notes.append(f"its directory {cwd} no longer exists; staying in {session.session_cwd}")
    session.primary_profile = _profile_in(session, data.get("primary_llm"), session.primary_profile)
    if data.get("reviewer_llm") is not None:
        session.reviewer_hosted_profile = _profile_in(session, data.get("reviewer_llm"), session.reviewer_hosted_profile)
    else:
        session.reviewer_hosted_profile = None
    session.reviewer_ollama_model = data.get("reviewer_ollama_model")
    session.second_opinion_on = bool(data.get("second_opinion_on"))
    session.cloud_ai_enabled = bool(data.get("cloud_ai_enabled"))
    if isinstance(data.get("enabled_tools"), list):
        session.enabled_tools = set(data["enabled_tools"])
    if isinstance(data.get("enabled_toolsets"), list):
        session.enabled_toolsets = set(data["enabled_toolsets"])
    session.mcp_tools_opt_out = bool(data.get("mcp_tools_opt_out"))
    session.session_skill = data.get("skill")
    session.session_system_prompt = data.get("system_prompt")
    session.session_system_prompt_path = data.get("system_prompt_path")
    session._system_prompt_explicit = data.get("system_prompt") is not None or bool(data.get("system_prompt_path"))
    session.repl_last_user_query = data.get("last_query")
    session.repl_last_assistant_answer = data.get("last_answer")

    notes.extend(restore_schedule(session, data.get("schedule")))
    return notes


def restore_extensions(session: Any, data: dict) -> List[str]:
    """``/load`` the extensions the agent had that are not loaded now."""
    notes: List[str] = []
    have = {e.path for e in getattr(session, "_repl_extensions_loaded", [])}
    for ext in data.get("extensions") or []:
        path = str((ext or {}).get("path") or "")
        if not path or path in have:
            continue
        if not os.path.isfile(path):
            notes.append(f"extension {path} is gone and was not loaded")
            continue
        flags = " ".join(str(f) for f in (ext.get("flags") or []))
        try:
            session.execute_line(f"/load {shlex.quote(path)} {flags}".strip())
        except Exception as e:
            notes.append(f"extension {path} failed to load: {e}")
    return notes


def restore_schedule(session: Any, jobs: object) -> List[str]:
    from agentlib.scheduler import SCHEDULER, describe_when

    SCHEDULER.cancel_session(session)
    notes: List[str] = []
    now = SCHEDULER.now()
    missed = []
    for j in jobs if isinstance(jobs, list) else []:
        try:
            command, name = str(j["command"]), str(j.get("name") or "")
            next_run = float(j["next_run"])
            interval = float(j["interval"]) if j.get("interval") else None
        except Exception:
            continue
        if interval is None and next_run <= now:
            missed.append(f"{name} ({command})" if name else command)  # its moment passed while closed
            continue
        if interval is not None and next_run <= now:
            next_run += (int((now - next_run) // interval) + 1) * interval  # same rhythm, next slot
        job, err = SCHEDULER.add(
            session, command, first_run=next_run, interval=interval, times=j.get("remaining"), name=name
        )
        if job is None:
            notes.append(f"scheduled command {name or command!r} was not restored: {err}")
        else:
            job.runs = int(j.get("runs") or 0)
            notes.append(f"schedule: {job.name} next runs at {describe_when(job.next_run, now)}")
    if missed:
        notes.append(
            "not restored, their time passed while the session was closed: " + ", ".join(missed)
        )
    return notes


def restore_shells(session: Any, data: dict) -> List[str]:
    """Reopen the saved shells. Can take a while (ssh), so hosts call it off the UI thread.

    Shells opened with ``/shell`` come back: local ones in their directory, remote ones
    reconnected. A connection made by running ``ssh`` in the shell is not reopened; the agent is
    told so in its conversation, because the saved conversation says it is connected.
    """
    notes: List[str] = []
    try:
        session.shells.close_all()
    except Exception:
        pass
    lost: List[str] = []
    for sh in data.get("shells") or []:
        name, cwd = str(sh.get("name") or ""), str(sh.get("cwd") or "")
        if not name:
            continue
        if not sh.get("remote"):
            if name == "local" or not sh.get("managed"):
                continue  # the main shell starts with the first command, in the agent's directory
            err = session.shells.open_local(name)
            if err:
                notes.append(f"shell {name} was not reopened: {err}")
            elif cwd:
                session.shells.shells[name].run("cd -- " + shlex.quote(cwd), 10)
            continue
        host = str(sh.get("host") or name)
        if not sh.get("managed"):
            lost.append(host)
            continue
        got, err = session.shells.connect(list(sh.get("ssh_args") or []), name, managed=True)
        if got is None:
            notes.append(f"could not reconnect to {host}: {err}")
            lost.append(host)
            continue
        if cwd:
            got.run("cd -- " + shlex.quote(cwd), 15)
        notes.append(f"reconnected to {host}" + (f" in {got.cwd}" if got.cwd else ""))
    current = str(data.get("current_shell") or "local")
    session.shells.current = current if current in session.shells.shells else "local"
    if lost:
        hosts = ", ".join(dict.fromkeys(lost))
        notes.append(f"not reconnected: {hosts} (run ssh again, or /shell ssh, to go back)")
        session.messages.append(
            {
                "role": "user",
                "content": (
                    f"[Session restored from a saved file. The ssh connection to {hosts} is closed: "
                    "commands now run on this computer until you connect again. Variables set in "
                    "any shell before are gone.]"
                ),
            }
        )
    return notes


def summary_line(name: str, data: dict, notes: List[str], n: int = 0) -> str:
    line = f"{name}: {n} message{'' if n == 1 else 's'}, in {data.get('cwd') or '?'}"
    return line + "".join(f"\n    {note}" for note in notes)
