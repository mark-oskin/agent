"""The scheduler: ``agentlib/scheduler.py``, the ``schedule_*`` tools and ``/schedule``."""

from __future__ import annotations

import asyncio
import datetime as dt
import threading
import time
from pathlib import Path

import pytest

import agentlib.tools.plugins as plugins
from agentlib import scheduler as S
from agentlib.session_context import session_scope
from tools import schedule as tools

NOON = dt.datetime(2026, 12, 7, 12, 0, 0)


class Sess:
    """Stands in for a session: collects the lines delivered to it."""

    def __init__(self):
        self.got = []

    def deliver_scheduled(self, line):
        self.got.append(line)


class Clock:
    def __init__(self, start=NOON.timestamp()):
        self.t = start

    def __call__(self):
        return self.t


@pytest.fixture
def sched(monkeypatch):
    clock = Clock()
    s = S.Scheduler(clock, threaded=False)
    monkeypatch.setattr(S, "SCHEDULER", s)
    s.clock = clock
    return s


# --- Reading times -------------------------------------------------------------------------


def test_lengths_of_time():
    for text, secs in [("90", 90), (45, 45), ("30s", 30), ("5m", 300), ("2h", 7200), ("1d", 86400), ("1h30m", 5400),
                       ("5 minutes", 300), ("2 hours", 7200), ("1 hour 30 minutes", 5400), ("every 10 min", 600),
                       ("hourly", 3600), ("daily", 86400), ("1.5h", 5400)]:  # fmt: skip
        assert S.parse_duration(text) == (secs, ""), text
    for bad in ("", "soon", "5 parsecs", "m5", "0", "-5m", "5m later"):
        secs, why = S.parse_duration(bad)
        assert secs is None and why, bad


def test_times_of_day_and_dates():
    def at(text):
        return S.parse_at(text, NOON)[0]

    assert at("15:30") == dt.datetime(2026, 12, 7, 15, 30)
    assert at("3pm") == dt.datetime(2026, 12, 7, 15, 0)
    assert at("3:05 PM") == dt.datetime(2026, 12, 7, 15, 5)
    assert at("12am") == dt.datetime(2026, 12, 8, 0, 0)
    assert at("09:00") == dt.datetime(2026, 12, 8, 9, 0)  # already past today: tomorrow
    assert at("tomorrow 09:00") == at("tomorrow at 9am") == dt.datetime(2026, 12, 8, 9, 0)
    assert at("2026-12-25 08:15") == at("2026-12-25T08:15:00") == dt.datetime(2026, 12, 25, 8, 15)
    assert at("2026-12-25") == dt.datetime(2026, 12, 25, 0, 0)
    when, why = S.parse_at("2026-12-01 08:00", NOON)
    assert when is None and "already past" in why
    for bad in ("", "later", "25:00", "13pm", "tomorrow-ish", "9:99"):
        assert S.parse_at(bad, NOON)[0] is None, bad


def test_plan_combines_at_in_and_every():
    now = NOON.timestamp()
    assert S.plan(now, delay="10m") == (now + 600, None, "")
    assert S.plan(now, at="15:30") == (dt.datetime(2026, 12, 7, 15, 30).timestamp(), None, "")
    assert S.plan(now, every="5m") == (now + 300, 300, "")  # first run one interval from now
    assert S.plan(now, every="1d", at="09:00") == (dt.datetime(2026, 12, 8, 9, 0).timestamp(), 86400, "")
    assert S.plan(now, every="1h", delay="30s") == (now + 30, 3600, "")
    assert "say when" in S.plan(now)[2]
    assert "not both" in S.plan(now, at="15:30", delay="5m")[2]
    assert "shortest interval" in S.plan(now, every="2s")[2]
    assert S.describe_duration(5400) == "1 hour 30 minutes" and S.describe_duration(1) == "1 second"


# --- The scheduler -------------------------------------------------------------------------


def test_a_job_runs_once_when_it_is_due(sched):
    sess = Sess()
    job, err = sched.add(sess, "check the build", first_run=sched.now() + 600)
    assert err == "" and job.name == "job1" and not job.repeating
    assert sched.tick() == 0 and sess.got == []
    sched.clock.t += 601
    assert sched.tick() == 1 and sess.got == ["[Scheduled: job1] check the build"]
    assert sched.jobs(sess) == [] and sched.tick() == 0


def test_slash_commands_and_shell_lines_are_delivered_as_they_are(sched):
    sess = Sess()
    sched.add(sess, "/show model", first_run=sched.now())
    sched.add(sess, "! date", first_run=sched.now())
    sched.tick()
    assert sorted(sess.got) == ["! date", "/show model"]


def test_a_repeating_job_waits_for_its_last_run_and_stops_after_its_count(sched):
    sess = Sess()
    job, _ = sched.add(sess, "poll", first_run=sched.now() + 60, interval=60, times=3, name="poll")
    sched.clock.t += 60
    assert sched.tick() == 1 and job.in_flight
    sched.clock.t += 60
    assert sched.tick() == 0 and job.skipped == 1  # the last run has not finished: no pile-up
    sched.line_finished(sess, "[Scheduled: poll] poll")
    sched.clock.t += 60
    assert sched.tick() == 1
    sched.line_finished(sess, job.line())
    # A long gap (the machine slept) gives one run, not one per missed slot.
    sched.clock.t += 60 * 50
    assert sched.tick() == 1 and len(sess.got) == 3
    assert sched.jobs(sess) == []  # three runs were asked for


def test_names_limits_cancel_and_sessions_that_went_away(sched, monkeypatch):
    a, b = Sess(), Sess()
    sched.add(a, "x", first_run=sched.now() + 5, name="nightly build!")
    assert [j.name for j in sched.jobs(a)] == ["nightly-build"]
    assert "already scheduled" in sched.add(a, "y", first_run=sched.now() + 5, name="Nightly-Build")[1]
    assert "shortest interval" in sched.add(a, "y", first_run=sched.now(), interval=1)[1]
    assert "give the command" in sched.add(a, "  ", first_run=sched.now())[1]
    sched.add(b, "other session", first_run=sched.now() + 5)
    assert len(sched.jobs(a)) == 1 and len(sched.jobs(b)) == 1  # each session sees its own
    assert sched.cancel(a, "nope") == [] and [j.name for j in sched.cancel(a, "NIGHTLY-build")] == ["nightly-build"]
    sched.add(a, "one", first_run=sched.now() + 5)
    sched.add(a, "two", first_run=sched.now() + 5)
    assert len(sched.cancel(a, "all")) == 2 and len(sched.jobs(b)) == 1
    monkeypatch.setattr(S, "MAX_JOBS_PER_SESSION", 1)
    assert "limit" in sched.add(b, "more", first_run=sched.now() + 5)[1]
    del b
    sched.clock.t += 10
    assert sched.tick() == 0 and sched._jobs == []  # its session is gone, so is the job


def test_the_timer_thread_delivers_on_time():
    sess, s = Sess(), S.Scheduler()
    s.add(sess, "wake up", first_run=time.time() + 0.3)
    deadline = time.time() + 5
    while not sess.got and time.time() < deadline:
        time.sleep(0.05)
    assert sess.got == ["[Scheduled: job1] wake up"]


# --- The tools -----------------------------------------------------------------------------


def test_toolset_registers(tmp_path):
    import tools as tools_pkg

    plugins.load_plugin_toolsets(tools_dir=None, default_tools_dir=str(Path(tools_pkg.__file__).resolve().parent))
    for tid in ("schedule_add", "schedule_list", "schedule_cancel"):
        assert plugins.PLUGIN_TOOL_TO_TOOLSET.get(tid) == "schedule" and plugins.plugin_tool_is_repeatable(tid)


def test_tools_confirm_with_the_time_worked_out(sched):
    sess = Sess()
    with session_scope(sess):
        out = tools.schedule_add({"command": "check the build", "in": "10m"})
        assert out == (
            'Scheduled "job1": runs once at 12:10:00 (in 10 minutes). '
            "You will be given the command as a new message then."
        )
        out = tools.schedule_add({"command": "poll the queue", "every": "5m", "times": 4, "name": "poll"})
        assert 'Scheduled "poll": runs every 5 minutes, 4 times, first at 12:05:00 (in 5 minutes).' in out
        assert 'schedule_cancel with name "poll" stops it.' in out
        assert "2026-12-08 09:00:00" in tools.schedule_add({"command": "report", "every": "daily", "at": "9am"})
        assert tools.schedule_list({}).splitlines() == [
            "poll: every 5 minutes, 4 more times; next at 12:05:00 (in 5 minutes); command: poll the queue",
            "job1: once; next at 12:10:00 (in 10 minutes); command: check the build",
            "job2: every 1 day; next at 2026-12-08 09:00:00 (in 21 hours); command: report",
        ]
        assert "say when" in tools.schedule_add({"command": "x"})
        assert "could not read 'soonish'" in tools.schedule_add({"command": "x", "in": "soonish"})
        assert "give the command" in tools.schedule_add({"in": "5m"})
        out = tools.schedule_cancel({"name": "nope"})
        assert 'nothing named "nope" is scheduled. Scheduled now: poll, job1, job2.' in out
        assert tools.schedule_cancel({"name": "poll"}) == 'Cancelled "poll".'
        assert tools.schedule_cancel({"name": "all"}) == 'Cancelled "job1", "job2".'
        assert tools.schedule_list({}) == "Nothing is scheduled."
    assert "no session" in tools.schedule_list({})


# --- Through a session ---------------------------------------------------------------------


def _line(sess, line):
    return str(sess.execute_line(line).get("output") or "")


def test_schedule_command(sched):
    from agentlib.embedding import build_embedded_session

    _app, sess = build_embedded_session(verbose=0)
    assert "Nothing is scheduled" in _line(sess, "/schedule")
    assert 'Scheduled "job1": runs once at 12:10:00' in _line(sess, "/schedule in 10m check the build")
    assert "runs once at 15:30:00" in _line(sess, "/schedule at 15:30 /show model")
    assert "2026-12-08 09:00:00" in _line(sess, "/schedule at tomorrow 9am say good morning")
    out = _line(sess, "/schedule every 5m x2 poll the queue")
    assert "runs every 5 minutes, 2 times" in out and "/schedule cancel job4" in out
    assert "first at 2026-12-08 09:00:00" in _line(sess, "/schedule every 1d at 09:00 daily summary")
    commands = [j.command for j in sched.jobs(sess)]
    assert commands == ["poll the queue", "check the build", "/show model", "say good morning", "daily summary"]
    assert "job1: once; next at 12:10:00" in _line(sess, "/schedule list")
    assert "Usage" in _line(sess, "/schedule in 10m") and "Usage" in _line(sess, "/schedule at banana do it")
    assert "unknown subcommand" in _line(sess, "/schedule whenever x")
    assert "Cancelled job1." in _line(sess, "/schedule cancel job1")
    assert "Cancelled" in _line(sess, "/schedule cancel all") and sched.jobs(sess) == []
    assert "/schedule every 5m LINE" in _line(sess, "/schedule help")


def test_a_due_line_runs_in_the_session_and_frees_the_job_for_its_next_run(sched, monkeypatch, capsys):
    from agentlib.embedding import build_embedded_session
    from agentlib.session import AgentSession

    ran = []

    def fake(self, line, *, emit=None):
        ran.append((line, threading.current_thread().name))
        return {"type": "turn", "quit": False, "answer": "all quiet"}

    monkeypatch.setattr(AgentSession, "_execute_line", fake)
    _app, sess = build_embedded_session(verbose=0)
    job, _ = sched.add(sess, "poll", first_run=sched.now() + 60, interval=60, name="poll")
    sched.clock.t += 60
    assert sched.tick() == 1
    for _ in range(100):
        if ran and not job.in_flight:
            break
        time.sleep(0.02)
    assert ran == [("[Scheduled: poll] poll", "agent-scheduled-line")] and not job.in_flight
    out = capsys.readouterr().out
    assert "[scheduled] [Scheduled: poll] poll" in out and "all quiet" in out


def test_a_scheduled_line_waits_for_the_line_being_run(monkeypatch):
    from agentlib.embedding import build_embedded_session
    from agentlib.session import AgentSession

    order = []

    def fake(self, line, *, emit=None):
        order.append(f"start {line}")
        time.sleep(0.3 if line == "user" else 0)
        order.append(f"end {line}")
        return {"type": "command", "quit": False, "output": ""}

    monkeypatch.setattr(AgentSession, "_execute_line", fake)
    _app, sess = build_embedded_session(verbose=0)
    t = threading.Thread(target=lambda: sess.execute_line("user"))
    t.start()
    time.sleep(0.1)
    sess.deliver_scheduled("scheduled")
    t.join()
    for _ in range(100):
        if len(order) == 4:
            break
        time.sleep(0.02)
    assert order == ["start user", "end user", "start scheduled", "end scheduled"]


def test_tui_runs_a_due_line_in_the_agents_pane_and_drops_jobs_of_closed_agents(sched, monkeypatch, tmp_path):
    pytest.importorskip("textual")
    monkeypatch.setenv("HOME", str(tmp_path))
    import agent_tui
    from agentlib.session import AgentSession

    ran = []

    def fake(self, line, *, emit=None):
        ran.append(line)
        return {"type": "turn", "quit": False, "answer": "ok"}

    monkeypatch.setattr(AgentSession, "_execute_line", fake)

    async def run():
        app = agent_tui.AgentTuiApp(agent_specs=["main", "other"])
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            main, other = app._sessions
            sched.add(main, "check the build", first_run=sched.now() + 5, name="b")
            sched.add(other, "never runs", first_run=sched.now() + 500)
            # Busy: the line waits its turn in the lane's queue.
            app._set_lane_busy(0, True)
            sched.clock.t += 6
            threading.Thread(target=sched.tick, daemon=True).start()
            for _ in range(100):
                await pilot.pause(0.02)
                if app._lane_turn_queues.get(0):
                    break
            assert app._lane_turn_queues.get(0) == ["[Scheduled: b] check the build"] and ran == []
            app._set_lane_busy(0, False)
            app._drain_lane_queue(0)
            for _ in range(100):
                await pilot.pause(0.02)
                if ran:
                    break
            assert ran == ["[Scheduled: b] check the build"]
            app._kill_lane_at(1)
            assert sched.jobs(other) == []

    asyncio.run(run())
