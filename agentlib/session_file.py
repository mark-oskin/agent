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
import json
import os
import re
import shlex
from typing import Any, Dict, List, Optional, Tuple

VERSION = 1
KIND = "agent-session"
DEFAULT_NAME = "default"
SESSIONS_DIR = "~/.agent_sessions"

_SECRET_KEY_RE = re.compile(r"api_key|token|password|secret", re.I)
# Settings left alone on load: they may carry credentials, or are about the file on disk.
_SETTINGS_NOT_SAVED = frozenset({"mcp_servers"})


# --- where files live ----------------------------------------------------------------------


def sessions_dir() -> str:
    return os.path.expanduser(SESSIONS_DIR)


def resolve_path(name: str, cwd: str) -> str:
    """A bare name is a file in the sessions directory; anything path-like is used as a path."""
    raw = (name or "").strip() or DEFAULT_NAME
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
        "messages": copy.deepcopy(session.messages),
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


def restore_agent(session: Any, data: dict) -> List[str]:
    """Put a saved agent's state into ``session``. Returns notes for the user.

    Shells and extensions are separate (:func:`restore_shells`, :func:`restore_extensions`): they
    run commands, which a host must not do on its UI thread.
    """
    notes: List[str] = []
    msgs = data.get("messages")
    session.messages = copy.deepcopy(msgs) if isinstance(msgs, list) else []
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


def summary_line(name: str, data: dict, notes: List[str]) -> str:
    n = len(data.get("messages") or [])
    line = f"{name}: {n} message{'' if n == 1 else 's'}, in {data.get('cwd') or '?'}"
    return line + "".join(f"\n    {note}" for note in notes)
