"""The ``/schedule`` command (see ``agentlib/scheduler.py``)."""

from __future__ import annotations

from typing import Any, List

from agentlib import scheduler as S

SCHEDULE_USAGE = (
    "/schedule — run a line in this session later\n\n"
    "  /schedule                       List what is scheduled\n"
    "  /schedule in 10m LINE           Run LINE once, ten minutes from now\n"
    "  /schedule at 15:30 LINE         Run LINE once at that time (also: 3pm, tomorrow 09:00,\n"
    "                                  2026-12-08 09:00)\n"
    "  /schedule every 5m LINE         Run LINE every five minutes (x3 after the interval: 3 times)\n"
    "  /schedule every 1d at 09:00 LINE   Every day, first at 09:00\n"
    "  /schedule cancel NAME|all       Cancel one, or everything\n\n"
    "LINE is a request to the model or a slash command. Lengths of time: 30s, 5m, 2h, 1h30m, 1d.\n"
    "The schedule is kept in memory and ends when the agent exits."
)

_AT_WORDS = 3  # an at-time is at most "2026-12-08 09:00 pm"


def _take_at(words: List[str], now_ts: float):
    """The longest run of leading words that reads as a time: ``(when_text, rest)``."""
    import datetime as dt

    now = dt.datetime.fromtimestamp(now_ts)
    for n in range(min(_AT_WORDS, len(words) - 1), 0, -1):
        text = " ".join(words[:n])
        if S.parse_at(text, now)[0] is not None:
            return text, words[n:]
    return "", words


def cmd_schedule(session: Any, line: str) -> str:
    """Run one ``/schedule`` line and return the text to show."""
    words = line.strip().split()[1:]
    sched = S.SCHEDULER
    now = sched.now()
    if not words or words[0].lower() in ("list", "ls"):
        jobs = sched.jobs(session)
        return "\n".join(j.describe(now) for j in jobs) if jobs else "Nothing is scheduled. /schedule help shows how."
    verb = words[0].lower()
    if verb in ("help", "-h", "--help"):
        return SCHEDULE_USAGE
    if verb in ("cancel", "remove", "rm", "stop"):
        if len(words) < 2:
            return "Usage: /schedule cancel NAME|all"
        gone = sched.cancel(session, words[1])
        if not gone:
            return f"/schedule: nothing named {words[1]!r} is scheduled."
        return "Cancelled " + ", ".join(j.name for j in gone) + "."
    if verb not in ("in", "at", "every"):
        return f"/schedule: unknown subcommand {words[0]!r}.\n\n{SCHEDULE_USAGE}"

    rest = words[1:]
    at = delay = every = None
    times = None
    if verb == "in":
        if len(rest) < 2:
            return "Usage: /schedule in 10m LINE"
        delay, rest = rest[0], rest[1:]
    elif verb == "at":
        at, rest = _take_at(rest, now)
        if not at:
            return "Usage: /schedule at 15:30 LINE   (also: 3pm, tomorrow 09:00, 2026-12-08 09:00)"
    else:
        if len(rest) < 2:
            return "Usage: /schedule every 5m LINE"
        every, rest = rest[0], rest[1:]
        if rest and rest[0].lower().startswith("x") and rest[0][1:].isdigit():
            times, rest = int(rest[0][1:]), rest[1:]
        if len(rest) > 1 and rest[0].lower() == "at":
            at, rest = _take_at(rest[1:], now)
            if not at:
                return "Usage: /schedule every 1d at 09:00 LINE"
        elif len(rest) > 2 and rest[0].lower() == "in":
            delay, rest = rest[1], rest[2:]
    command = " ".join(rest).strip()
    if not command:
        return "/schedule: give the line to run after the time."
    first, interval, err = S.plan(now, at=at, delay=delay, every=every)
    if err:
        return f"/schedule: {err}."
    job, err = sched.add(session, command, first_run=first, interval=interval, times=times)
    if job is None:
        return f"/schedule: {err}."
    return S.describe_new(job, now) + f" /schedule cancel {job.name} removes it."
