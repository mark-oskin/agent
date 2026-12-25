"""Helper agents: start another agent, give it work, read its answer, stop it.

Works in ``agent_tui`` only, where each agent has a pane of its own. The host (the TUI) is
installed with :func:`set_agents_host`; everything here is wording and argument checking, so
that one verb per tool is all a model has to learn.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional

ASK_TIMEOUT_S = 300
MAX_TIMEOUT_S = 1800
ANSWER_CHARS = 8000
SNIPPET_CHARS = 100

_host: Any = None
# Who is waiting for whom (agent_ask), so two agents cannot wait for each other for ever.
_waiting_on: Dict[str, str] = {}
_waiting_lock = threading.Lock()


def set_agents_host(host: Any) -> None:
    """Install the host that owns the agents (``AgentTuiApp``), or ``None`` to remove it."""
    global _host
    _host = host
    with _waiting_lock:
        _waiting_on.clear()


_NO_HOST = (
    "This tool works only in agent_tui, the screen with several agents. "
    "There are no other agents here: do the work yourself."
)


def _caller() -> Any:
    from agentlib.session_context import current_session

    return current_session()


def _name(params: dict) -> str:
    p = params or {}
    for key in ("name", "agent", "helper", "to"):
        v = p.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _message(params: dict) -> str:
    p = params or {}
    for key in ("message", "task", "line", "text", "prompt", "question"):
        v = p.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _timeout(params: dict) -> int:
    try:
        t = int((params or {}).get("timeout") or 0)
    except (TypeError, ValueError):
        t = 0
    return max(1, min(t or ASK_TIMEOUT_S, MAX_TIMEOUT_S))


def _clip(text: str, n: int = ANSWER_CHARS) -> str:
    text = (text or "").strip()
    if len(text) <= n:
        return text
    return text[:n].rstrip() + f"\n[... cut: {n} of {len(text)} characters shown]"


def _others(host: Any, caller: Any) -> List[str]:
    return [r["name"] for r in host.agents_list(caller) if not r.get("you")]


def _unknown(host: Any, caller: Any, name: str) -> str:
    names = _others(host, caller)
    known = f" The agents are: {', '.join(names)}." if names else " There are no other agents yet."
    return f'No agent is named "{name}".{known} agent_start starts a new one.'


def _error(host: Any, caller: Any, name: str, err: str) -> str:
    if err == "unknown":
        return _unknown(host, caller, name)
    if err == "self":
        return f'"{name}" is you. Give the name of another agent; agent_end is the tool that closes you.'
    return f"{err}"


# --- the tools ---------------------------------------------------------------------------


def _start(params: dict, *, copy: bool) -> str:
    tool = "agent_fork" if copy else "agent_start"
    host = _host
    if host is None:
        return _NO_HOST
    name = _name(params)
    if not name:
        return f"{tool} error: give the new agent a name."
    task = _message(params)
    caller = _caller()
    res = host.agents_start(caller, name, copy=copy)
    if not res.get("ok"):
        return f"{tool} error: {res.get('error') or 'could not start the agent'}"
    knows = (
        "It has a copy of this conversation up to now."
        if copy
        else "It started with an empty conversation and knows nothing of this one, so put everything it needs in each message."
    )
    if not task:
        return (
            f'Started agent "{name}". {knows} '
            f'agent_ask sends it a message and waits for its answer; agent_stop closes it when you are done.'
        )
    sent = host.agents_tell(caller, name, task)
    if not sent.get("ok"):
        return f'Started agent "{name}", but the task could not be sent: {_error(host, caller, name, sent.get("error") or "")}'
    return (
        f'Started agent "{name}" and it is working on the task now. Do not send the task again: '
        f'call agent_read with name "{name}" to wait for its answer. {knows}'
    )


def agent_start(params: dict) -> str:
    return _start(params, copy=False)


def agent_fork(params: dict) -> str:
    return _start(params, copy=True)


def agent_ask(params: dict) -> str:
    host = _host
    if host is None:
        return _NO_HOST
    name, message = _name(params), _message(params)
    if not name:
        return "agent_ask error: give the name of the agent to ask."
    if not message:
        return "agent_ask error: give the message to send."
    caller = _caller()
    me = host.agents_name_of(caller)
    target = host.agents_resolve(caller, name)
    if not target.get("ok"):
        return "agent_ask error: " + _error(host, caller, name, target.get("error") or "")
    them = target["name"]
    with _waiting_lock:
        # Follow who they are waiting for; if it leads back here, nobody would ever answer.
        seen, cur = set(), them
        while cur in _waiting_on and cur not in seen:
            seen.add(cur)
            cur = _waiting_on[cur]
            if me and cur == me:
                return (
                    f'agent_ask error: "{them}" is waiting for an answer from you, so it cannot answer '
                    "now. Finish your reply first, or use agent_tell to leave it a message."
                )
        if me:
            _waiting_on[me] = them
    timeout = _timeout(params)
    try:
        res = host.agents_ask(caller, them, message, timeout)
    finally:
        with _waiting_lock:
            if me:
                _waiting_on.pop(me, None)
    if res.get("timeout"):
        return (
            f'"{them}" is still working after {timeout} seconds. '
            f'agent_read with name "{them}" waits for its answer.'
        )
    if not res.get("ok"):
        return "agent_ask error: " + _error(host, caller, name, res.get("error") or "")
    answer = _clip(res.get("answer") or "")
    return f'"{them}" answered:\n{answer}' if answer else f'"{them}" finished without an answer.'


def agent_tell(params: dict) -> str:
    host = _host
    if host is None:
        return _NO_HOST
    name, message = _name(params), _message(params)
    if not name:
        return "agent_tell error: give the name of the agent."
    if not message:
        return "agent_tell error: give the message to send."
    caller = _caller()
    res = host.agents_tell(caller, name, message)
    if not res.get("ok"):
        return "agent_tell error: " + _error(host, caller, name, res.get("error") or "")
    them = res.get("name") or name
    how = "It will start on it when it finishes what it is doing." if res.get("queued") else "It is working on it now."
    return f'Sent to "{them}". {how} agent_read with name "{them}" waits for its answer.'


def agent_read(params: dict) -> str:
    host = _host
    if host is None:
        return _NO_HOST
    name = _name(params)
    if not name:
        return "agent_read error: give the name of the agent."
    caller = _caller()
    timeout = _timeout(params)
    res = host.agents_wait(caller, name, timeout)
    if not res.get("ok"):
        return "agent_read error: " + _error(host, caller, name, res.get("error") or "")
    them = res.get("name") or name
    answer = _clip(res.get("answer") or "")
    if res.get("ended"):
        return f'"{them}" has ended. Its final answer:\n{answer}' if answer else f'"{them}" has ended without an answer.'
    if res.get("busy"):
        tail = f' Its answer before this one:\n{answer}' if answer else ""
        return f'"{them}" is still working after {timeout} seconds. Call agent_read again to keep waiting.{tail}'
    if not answer:
        return f'"{them}" is idle and has not answered anything yet. agent_ask sends it a message.'
    return f'"{them}" is done. Its latest answer:\n{answer}'


def agent_list(params: dict) -> str:
    host = _host
    if host is None:
        return _NO_HOST
    rows = host.agents_list(_caller())
    if not rows:
        return "There are no agents."
    lines = []
    for r in rows:
        if r.get("you"):
            lines.append(f'{r["name"]} (you)')
            continue
        last = " ".join((r.get("last") or "").split())
        if len(last) > SNIPPET_CHARS:
            last = last[: SNIPPET_CHARS - 1] + "…"
        state = "working" if r.get("busy") else "idle"
        lines.append(f'{r["name"]}: {state}' + (f'; last answer: "{last}"' if last else "; no answer yet"))
    if len(rows) == 1:
        lines.append("There are no other agents. agent_start starts one.")
    return "\n".join(lines)


def agent_stop(params: dict) -> str:
    host = _host
    if host is None:
        return _NO_HOST
    name = _name(params)
    if not name:
        return "agent_stop error: give the name of the agent to stop."
    caller = _caller()
    res = host.agents_stop(caller, name)
    if not res.get("ok"):
        return "agent_stop error: " + _error(host, caller, name, res.get("error") or "")
    was = " It was still working; that work was cancelled." if res.get("was_busy") else ""
    return f'Stopped "{res.get("name") or name}".{was}'


def agent_end(params: dict) -> str:
    host = _host
    if host is None:
        return _NO_HOST
    res = host.agents_end(_caller())
    if not res.get("ok"):
        return f"agent_end error: {res.get('error') or 'could not close this agent'}"
    return (
        f'This agent ("{res.get("name")}") closes as soon as this reply is finished. Write your final '
        "answer now; the agent that started you can still read it with agent_read."
    )


def _schema(props: dict, required: List[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": True}


_NAME_OF_OTHER = {"type": "string", "description": "Name of the agent."}
_TIMEOUT = {
    "type": "integer",
    "description": f"Seconds to wait (default {ASK_TIMEOUT_S}, max {MAX_TIMEOUT_S}). The agent keeps working after that.",
}
_NEW_NAME = {"type": "string", "description": "A short name for the new agent, e.g. researcher."}
_FIRST_TASK = {
    "type": "string",
    "description": "Optional first task. The agent starts on it at once, in the background.",
}


def _tool(tool_id: str, description: str, schema: dict, handler, **extra) -> dict:
    return {
        "id": tool_id,
        "description": description,
        "parameters_schema": schema,
        "returns": "Text: what happened, or the other agent's answer.",
        "handler": handler,
        "repeatable": True,
        **extra,
    }


TOOLSET = {
    "name": "agents",
    "description": "Start other agents, give them work, read their answers and stop them (agent_tui only).",
    "triggers": [],
    "tools": [
        _tool(
            "agent_start",
            "Start another agent to help. It begins with an empty conversation, so it knows only what "
            "you tell it. Give it a first task here, or send one later with agent_ask.",
            _schema({"name": _NEW_NAME, "task": _FIRST_TASK}, ["name"]),
            agent_start,
            aliases=("start_agent", "spawn_agent", "create_agent"),
        ),
        _tool(
            "agent_fork",
            "Start another agent that begins with a copy of this conversation, so it already knows "
            "what has been said. Use agent_start when it does not need that.",
            _schema({"name": _NEW_NAME, "task": _FIRST_TASK}, ["name"]),
            agent_fork,
            aliases=("fork_agent",),
        ),
        _tool(
            "agent_ask",
            "Send a message to another agent and wait for its answer. Returns the answer.",
            _schema(
                {
                    "name": _NAME_OF_OTHER,
                    "message": {"type": "string", "description": "The request, with everything the agent needs to know."},
                    "timeout": _TIMEOUT,
                },
                ["name", "message"],
            ),
            agent_ask,
            aliases=("ask_agent", "send_to_agent"),
        ),
        _tool(
            "agent_tell",
            "Send a message to another agent without waiting. It works in the background; "
            "agent_read gets its answer later.",
            _schema(
                {"name": _NAME_OF_OTHER, "message": {"type": "string", "description": "The request."}},
                ["name", "message"],
            ),
            agent_tell,
            aliases=("tell_agent",),
        ),
        _tool(
            "agent_read",
            "Wait until another agent has finished what it is doing and return its latest answer.",
            _schema({"name": _NAME_OF_OTHER, "timeout": _TIMEOUT}, ["name"]),
            agent_read,
            aliases=("read_agent", "agent_wait"),
        ),
        _tool(
            "agent_list",
            "List the agents: each one's name, whether it is working or idle, and the start of its last answer.",
            _schema({}, []),
            agent_list,
            aliases=("list_agents",),
        ),
        _tool(
            "agent_stop",
            "Stop another agent and close it. Work it was doing is cancelled.",
            _schema({"name": _NAME_OF_OTHER}, ["name"]),
            agent_stop,
            aliases=("stop_agent", "kill_agent", "close_agent"),
        ),
        _tool(
            "agent_end",
            "Only for an agent that another agent started with agent_start or agent_fork: close yourself "
            "once the task you were given is done, so the agent that started you can read your final "
            "answer. Never call it when you are answering the user; just answer. To close a different "
            "agent, use agent_stop.",
            _schema({}, []),
            agent_end,
            aliases=("agent_terminate", "end_agent", "agent_exit"),
        ),
    ],
}
