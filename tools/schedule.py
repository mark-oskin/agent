"""Scheduling tools: have this agent run a command later, once or at an interval.

The work is done by ``agentlib/scheduler.py``; this file is the wording a model sees.
"""

from __future__ import annotations

from typing import Any, Optional


def _session() -> Any:
    from agentlib.session_context import current_session

    return current_session()


_NO_SESSION = "schedule error: no session is running this tool."


def _first(params: dict, *keys: str) -> Optional[object]:
    for k in keys:
        v = (params or {}).get(k)
        if v is not None and str(v).strip() != "":
            return v
    return None


def schedule_add(params: dict) -> str:
    from agentlib import scheduler as S

    session = _session()
    if session is None:
        return _NO_SESSION
    command = str(_first(params, "command", "line", "message", "task", "prompt") or "").strip()
    if not command:
        return "schedule_add error: give the command to run."
    now = S.SCHEDULER.now()
    first, interval, err = S.plan(
        now,
        at=_first(params, "at", "time", "when"),
        delay=_first(params, "in", "delay", "after"),
        every=_first(params, "every", "interval"),
    )
    if err:
        return f"schedule_add error: {err}."
    times = None
    raw_times = _first(params, "times", "count", "repeat")
    if raw_times is not None and interval is not None:
        try:
            times = max(1, int(raw_times))
        except (TypeError, ValueError):
            return "schedule_add error: times must be a whole number."
    job, err = S.SCHEDULER.add(
        session, command, first_run=first, interval=interval, times=times, name=str(_first(params, "name") or "")
    )
    if job is None:
        return f"schedule_add error: {err}."
    stop = f' schedule_cancel with name "{job.name}" stops it.' if job.repeating else ""
    return S.describe_new(job, now) + stop + " You will be given the command as a new message then."


def schedule_list(params: dict) -> str:
    from agentlib import scheduler as S

    session = _session()
    if session is None:
        return _NO_SESSION
    jobs = S.SCHEDULER.jobs(session)
    if not jobs:
        return "Nothing is scheduled."
    now = S.SCHEDULER.now()
    return "\n".join(j.describe(now) for j in jobs)


def schedule_cancel(params: dict) -> str:
    from agentlib import scheduler as S

    session = _session()
    if session is None:
        return _NO_SESSION
    name = str(_first(params, "name", "id", "job") or "").strip()
    if not name:
        return 'schedule_cancel error: give the name of what to cancel, or "all".'
    gone = S.SCHEDULER.cancel(session, name)
    if not gone:
        left = ", ".join(j.name for j in S.SCHEDULER.jobs(session))
        return f'schedule_cancel error: nothing named "{name}" is scheduled.' + (
            f" Scheduled now: {left}." if left else " Nothing is scheduled."
        )
    return "Cancelled " + ", ".join(f'"{j.name}"' for j in gone) + "."


_TOOLS = [
    {
        "id": "schedule_add",
        "description": (
            "Have a command run later in this conversation: once at a time (at), once after a delay "
            "(in), or again and again (every). When it is due you receive the command as a new "
            "message and act on it then. The command is a request in words, or a slash command."
        ),
        "aliases": ("schedule", "schedule_task", "set_timer", "remind_me"),
        "parameters_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "What to run then, e.g. 'check whether the build has finished'."},
                "at": {"type": "string", "description": "A time: '15:30', '3pm', 'tomorrow 09:00' or '2026-12-08 09:00'."},
                "in": {"type": "string", "description": "A delay from now: '30s', '10m', '2h', '1h30m'."},
                "every": {
                    "type": "string",
                    "description": "Repeat at this interval: '5m', '1h', '1d'. With at or in, the first run is then.",
                },
                "times": {"type": "integer", "description": "With every: stop after this many runs."},
                "name": {"type": "string", "description": "A short name, to cancel it by later."},
            },
            "required": ["command"],
            "additionalProperties": True,
        },
        "returns": "Text: what was scheduled and when it first runs.",
        "handler": schedule_add,
        "repeatable": True,
    },
    {
        "id": "schedule_list",
        "description": "List what is scheduled for this conversation, with the next run time of each.",
        "aliases": ("list_schedule", "schedule_show"),
        "parameters_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": True},
        "returns": "Text: one line per scheduled command.",
        "handler": schedule_list,
        "repeatable": True,
    },
    {
        "id": "schedule_cancel",
        "description": "Cancel a scheduled command by its name, or all of them with name 'all'.",
        "aliases": ("cancel_schedule", "schedule_remove", "unschedule"),
        "parameters_schema": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "The name from schedule_add or schedule_list, or 'all'."}},
            "required": ["name"],
            "additionalProperties": True,
        },
        "returns": "Text: what was cancelled.",
        "handler": schedule_cancel,
        "repeatable": True,
    },
]

TOOLSET = {
    "name": "schedule",
    "description": "Run a command later, once or at an interval.",
    "triggers": [],
    "tools": _TOOLS,
}
