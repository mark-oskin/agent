"""Run a line in a session later: once at a time, or again and again at an interval.

A session (through the ``schedule_*`` tools or ``/schedule``) asks for a line to be run. When it
is due, the scheduler hands the line to that session's ``deliver_scheduled`` hook, which runs it
the way the host runs any line: ``agent_tui`` puts it in the agent's pane behind whatever it is
doing, and the plain REPL runs it between the user's own lines. Nothing is saved: the schedule
lives as long as the process.
"""

from __future__ import annotations

import datetime as _dt
import re
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

MIN_INTERVAL_S = 10
MAX_JOBS_PER_SESSION = 50
_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")

_UNITS = {
    "s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1,
    "m": 60, "min": 60, "mins": 60, "minute": 60, "minutes": 60,
    "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600,
    "d": 86400, "day": 86400, "days": 86400,
    "w": 604800, "week": 604800, "weeks": 604800,
}  # fmt: skip
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([a-z]*)")


def parse_duration(raw: object) -> Tuple[Optional[float], str]:
    """Seconds from ``"90"``, ``"90s"``, ``"5m"``, ``"1h30m"``, ``"2 hours"``. A bare number is seconds.

    Returns ``(seconds, "")`` or ``(None, why)``.
    """
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return (float(raw), "") if raw > 0 else (None, "the time must be more than zero")
    text = str(raw or "").strip().lower().replace(",", " ").replace(" and ", " ")
    if text.startswith("every "):
        text = text[6:].strip()
    if text in ("hourly",):
        return 3600.0, ""
    if text in ("daily",):
        return 86400.0, ""
    if text in ("weekly",):
        return 604800.0, ""
    if not text:
        return None, "no time was given"
    total, pos, seen = 0.0, 0, False
    for m in _DURATION_PART_RE.finditer(text):
        if text[pos : m.start()].strip():
            return None, f"could not read {raw!r} as a length of time (examples: 30s, 5m, 2h, 1h30m)"
        unit = m.group(2) or "s"
        if unit not in _UNITS:
            return None, f"could not read {raw!r} as a length of time (examples: 30s, 5m, 2h, 1h30m)"
        total += float(m.group(1)) * _UNITS[unit]
        pos, seen = m.end(), True
    if not seen or text[pos:].strip() or total <= 0:
        return None, f"could not read {raw!r} as a length of time (examples: 30s, 5m, 2h, 1h30m)"
    return total, ""


_CLOCK_RE = re.compile(r"^(\d{1,2})(?::(\d{2}))?(?::(\d{2}))?\s*(am|pm)?$")


def parse_at(raw: object, now: _dt.datetime) -> Tuple[Optional[_dt.datetime], str]:
    """A local time from ``"15:30"``, ``"3pm"``, ``"tomorrow 09:00"``, ``"2026-12-08 09:00"`` or ISO.

    A clock time already past today means tomorrow. Returns ``(when, "")`` or ``(None, why)``.
    """
    text = str(raw or "").strip().lower()
    if _looks_iso(raw):
        text = text.replace("t", " ", 1)  # 2026-12-08T09:00
    text = " ".join(text.split())
    if not text:
        return None, "no time was given"
    bad = f"could not read {raw!r} as a time (examples: 15:30, 3pm, tomorrow 09:00, 2026-12-08 09:00)"
    day: Optional[_dt.date] = None
    explicit_day = False
    words = text.split(" ")
    if words[0] in ("today", "tomorrow"):
        day = now.date() + _dt.timedelta(days=1 if words[0] == "tomorrow" else 0)
        explicit_day = True
        words = words[1:]
        if words and words[0] == "at":
            words = words[1:]
    elif re.match(r"^\d{4}-\d{2}-\d{2}$", words[0]):
        try:
            day = _dt.date.fromisoformat(words[0])
        except ValueError:
            return None, bad
        explicit_day = True
        words = words[1:]
    if words and words[0] == "at":
        words = words[1:]
    clock = "".join(words)
    if not clock:
        if not explicit_day:
            return None, bad
        hh = mm = ss = 0
    else:
        m = _CLOCK_RE.match(clock)
        if not m:
            return None, bad
        hh, mm, ss = int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0)
        if m.group(4):
            if not 1 <= hh <= 12:
                return None, bad
            hh = hh % 12 + (12 if m.group(4) == "pm" else 0)
        if hh > 23 or mm > 59 or ss > 59:
            return None, bad
    when = _dt.datetime.combine(day or now.date(), _dt.time(hh, mm, ss))
    if when <= now:
        if explicit_day:
            return None, f"{when:%Y-%m-%d %H:%M:%S} is already past (it is {now:%Y-%m-%d %H:%M:%S} now)"
        when += _dt.timedelta(days=1)
    return when, ""


def _looks_iso(raw: object) -> bool:
    return bool(re.match(r"^\s*\d{4}-\d{2}-\d{2}[Tt]\d", str(raw or "")))


def describe_duration(seconds: float) -> str:
    """``90`` → ``"1 minute 30 seconds"``; the two largest units only."""
    s = int(round(seconds))
    if s <= 0:
        return "0 seconds"
    parts = []
    for size, word in ((86400, "day"), (3600, "hour"), (60, "minute"), (1, "second")):
        n, s = divmod(s, size)
        if n:
            parts.append(f"{n} {word}{'' if n == 1 else 's'}")
    return " ".join(parts[:2])


def describe_when(ts: float, now_ts: float) -> str:
    """``"15:30:00 (in 12 minutes)"``, with the date when it is not today."""
    when, now = _dt.datetime.fromtimestamp(ts), _dt.datetime.fromtimestamp(now_ts)
    stamp = f"{when:%H:%M:%S}" if when.date() == now.date() else f"{when:%Y-%m-%d %H:%M:%S}"
    return f"{stamp} (in {describe_duration(max(1, ts - now_ts))})"


@dataclass
class Job:
    name: str
    command: str
    next_run: float
    interval: Optional[float] = None  # None: runs once
    remaining: Optional[int] = None  # runs left for a repeating job; None: no limit
    runs: int = 0
    skipped: int = 0
    in_flight: bool = False  # delivered and not finished yet
    created: float = 0.0
    session_ref: Any = field(default=None, repr=False)

    @property
    def repeating(self) -> bool:
        return self.interval is not None

    def line(self) -> str:
        """What the session is given to run. A request in words says where it comes from."""
        if self.command.lstrip().startswith(("/", "!")):
            return self.command
        return f"[Scheduled: {self.name}] {self.command}"

    def describe(self, now_ts: float) -> str:
        if self.repeating:
            how = f"every {describe_duration(self.interval or 0)}"
            if self.remaining is not None:
                how += f", {self.remaining} more time{'' if self.remaining == 1 else 's'}"
        else:
            how = "once"
        ran = f"; ran {self.runs} time{'' if self.runs == 1 else 's'}" if self.runs else ""
        return f"{self.name}: {how}; next at {describe_when(self.next_run, now_ts)}{ran}; command: {self.command}"


class Scheduler:
    """Jobs for every session in the process, fired from one thread."""

    def __init__(self, clock: Callable[[], float] = time.time, *, threaded: bool = True) -> None:
        self._clock = clock
        self._threaded = threaded
        self._jobs: List[Job] = []
        self._cv = threading.Condition()
        self._thread: Optional[threading.Thread] = None
        self._counter = 0

    def now(self) -> float:
        return self._clock()

    # --- changing the schedule ---

    def add(
        self,
        session: Any,
        command: str,
        *,
        first_run: float,
        interval: Optional[float] = None,
        times: Optional[int] = None,
        name: str = "",
    ) -> Tuple[Optional[Job], str]:
        command = (command or "").strip()
        if not command:
            return None, "give the command to run"
        if interval is not None and interval < MIN_INTERVAL_S:
            return None, f"the shortest interval is {MIN_INTERVAL_S} seconds"
        with self._cv:
            mine = self._of(session)
            if len(mine) >= MAX_JOBS_PER_SESSION:
                return None, f"{len(mine)} things are scheduled already, which is the limit. Cancel one first."
            name = _NAME_RE.sub("-", (name or "").strip()).strip("-")[:40]
            taken = {j.name.casefold() for j in mine}
            if name and name.casefold() in taken:
                return None, f'something named "{name}" is already scheduled. Cancel it first or use another name.'
            while not name or name.casefold() in taken:
                self._counter += 1
                name = f"job{self._counter}"
            job = Job(
                name=name,
                command=command,
                next_run=first_run,
                interval=interval,
                remaining=times if interval is not None else None,
                created=self.now(),
                session_ref=weakref.ref(session),
            )
            self._jobs.append(job)
            self._wake()
        return job, ""

    def jobs(self, session: Any) -> List[Job]:
        with self._cv:
            return sorted(self._of(session), key=lambda j: j.next_run)

    def cancel(self, session: Any, name: str) -> List[Job]:
        """Cancel one job by name, or every job of the session with ``all``."""
        key = (name or "").strip().casefold()
        with self._cv:
            mine = self._of(session)
            gone = mine if key in ("all", "*") else [j for j in mine if j.name.casefold() == key]
            for j in gone:
                self._jobs.remove(j)
            return gone

    def cancel_session(self, session: Any) -> None:
        with self._cv:
            for j in self._of(session):
                self._jobs.remove(j)

    def line_finished(self, session: Any, line: str) -> None:
        """A session finished running ``line``: a job that delivered it may fire again."""
        text = (line or "").strip()
        with self._cv:
            for j in self._jobs:
                if j.in_flight and j.session_ref() is session and j.line() == text:
                    j.in_flight = False

    def _of(self, session: Any) -> List[Job]:
        return [j for j in self._jobs if j.session_ref() is session]

    # --- firing ---

    def _wake(self) -> None:
        if not self._threaded:
            return
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, name="agent-scheduler", daemon=True)
            self._thread.start()
        self._cv.notify_all()

    def _loop(self) -> None:
        while True:
            with self._cv:
                if not self._jobs:
                    self._cv.wait(timeout=60)
                    if not self._jobs:
                        self._thread = None
                        return
                    continue
                wait = min(j.next_run for j in self._jobs) - self.now()
                if wait > 0:
                    self._cv.wait(timeout=min(wait, 30))
                    continue
            self.tick()

    def tick(self) -> int:
        """Deliver everything that is due. Returns how many lines were delivered."""
        due: List[Tuple[Job, Any]] = []
        with self._cv:
            now = self.now()
            for job in list(self._jobs):
                session = job.session_ref()
                if session is None:
                    self._jobs.remove(job)
                    continue
                if job.next_run > now:
                    continue
                if job.repeating:
                    step = job.interval or MIN_INTERVAL_S
                    # The next slot after now: a late run does not cause a burst of catch-up runs.
                    missed = int((now - job.next_run) // step) + 1
                    job.next_run += missed * step
                    if job.in_flight:
                        job.skipped += 1  # the last run is still going; do not pile up
                        continue
                    if job.remaining is not None:
                        job.remaining -= 1
                        if job.remaining <= 0:
                            self._jobs.remove(job)
                else:
                    self._jobs.remove(job)
                job.runs += 1
                job.in_flight = True
                due.append((job, session))
        for job, session in due:
            try:
                deliver = getattr(session, "deliver_scheduled", None)
                if callable(deliver):
                    deliver(job.line())
                else:
                    job.in_flight = False
            except Exception:
                job.in_flight = False
        return len(due)


SCHEDULER = Scheduler()


def plan(
    now_ts: float, *, at: object = None, delay: object = None, every: object = None
) -> Tuple[Optional[float], Optional[float], str]:
    """Turn ``at`` / ``in`` / ``every`` into ``(first_run, interval, error)``.

    ``every`` alone first runs one interval from now; with ``at`` or ``in`` it first runs then.
    """
    given = lambda v: v is not None and str(v).strip() != ""  # noqa: E731
    if given(at) and given(delay):
        return None, None, "give at or in, not both"
    if not (given(at) or given(delay) or given(every)):
        return None, None, "say when: at (a time), in (a delay) or every (an interval)"
    interval: Optional[float] = None
    if given(every):
        interval, err = parse_duration(every)
        if interval is None:
            return None, None, err
        if interval < MIN_INTERVAL_S:
            return None, None, f"the shortest interval is {MIN_INTERVAL_S} seconds"
    first: Optional[float] = None
    if given(at):
        when, err = parse_at(at, _dt.datetime.fromtimestamp(now_ts))
        if when is None:
            return None, None, err
        first = when.timestamp()
    elif given(delay):
        secs, err = parse_duration(delay)
        if secs is None:
            return None, None, err
        first = now_ts + secs
    else:
        first = now_ts + (interval or 0)
    return first, interval, ""


def describe_new(job: Job, now_ts: float) -> str:
    """One sentence confirming a new job, with the time worked out so a mistake is visible."""
    when = describe_when(job.next_run, now_ts)
    if job.repeating:
        limit = f", {job.remaining} times" if job.remaining is not None else ""
        return f'Scheduled "{job.name}": runs every {describe_duration(job.interval or 0)}{limit}, first at {when}.'
    return f'Scheduled "{job.name}": runs once at {when}.'
