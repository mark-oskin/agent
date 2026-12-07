---
title: Scheduler
description: An agent can ask to be given a command later, once at a set time or again and again at an interval.
---

# Scheduler

An agent can ask to be given a command later: once at a set time, once after a delay, or again and again at an interval. When the time comes, the command arrives in the same conversation as a new message and the agent acts on it.

```text
/tools enable schedule
```

```text
> The build status is in status.txt. Check it every 5 minutes, and when it says DONE tell me and stop checking.
```

You can schedule things yourself with `/schedule`, which needs no toolset.

---

## The tools

| Tool | What it does |
|---|---|
| `schedule_add` | Schedule a `command` with `at` (a time), `in` (a delay) or `every` (an interval). Optional `times` limits a repeating one, and `name` gives it a name to cancel it by. |
| `schedule_list` | What is scheduled for this conversation, with the next run time of each. |
| `schedule_cancel` | Cancel one by name, or everything with `all`. |

The confirmation states the time that was worked out, for example `runs once at 15:30:00 (in 12 minutes)`, so a misread time shows at once.

### Times

| Parameter | Examples |
|---|---|
| `in` | `30s`, `10m`, `2h`, `1h30m`, `2 hours`. A bare number is seconds. |
| `at` | `15:30`, `3pm`, `tomorrow 09:00`, `2026-12-08 09:00`. A clock time already past today means tomorrow. |
| `every` | `5m`, `1h`, `1d`, `daily`. The shortest interval is 10 seconds. |

`every` alone first runs one interval from now. With `at` or `in`, the first run is then: `every: 1d` with `at: 09:00` is every day at nine. Times are local time.

### What the agent receives

A request in words arrives marked with where it came from:

```text
[Scheduled: build-check] check whether status.txt says DONE
```

A slash command (`/show model`) or shell line (`! date`) is run as it is.

---

## `/schedule`

| Command | What it does |
|---|---|
| `/schedule` | List what is scheduled. |
| `/schedule in 10m LINE` | Run LINE once, ten minutes from now. |
| `/schedule at 15:30 LINE` | Run LINE once at that time. |
| `/schedule every 5m LINE` | Run LINE every five minutes. `x3` after the interval limits it to three runs. |
| `/schedule every 1d at 09:00 LINE` | Every day, first at 09:00. |
| `/schedule cancel NAME` | Cancel one; `all` cancels everything. |

---

## How it behaves

- **A due command waits its turn.** If the agent is in the middle of a reply, the command runs when that reply is finished. In `agent_tui` it appears in that agent's pane; in the plain REPL it is printed with a `[scheduled]` line above it, between your own lines.
- **Runs do not pile up.** If a repeating command is due while its previous run is still going, that run is skipped. After a long gap (the computer slept), it runs once, not once per missed slot.
- **Each conversation has its own schedule.** In `agent_tui`, each agent sees and cancels only its own, and closing an agent cancels what it scheduled. A fork does not inherit the schedule.
- **Nothing is saved.** The schedule is kept in memory and ends when the agent exits. A one-shot run (`agent "prompt"`) exits before anything scheduled comes due.
- **Each run costs a model turn.** A short interval on a slow model keeps the agent busy; use `times` or have the command cancel itself when its job is done.
- At most 50 commands can be scheduled per conversation.

## See also

- [Helper agents](agents.md)
- [Plugin toolsets](plugin-toolsets.md)
- [`/while`](while-repl.md), for repeating until a condition holds
