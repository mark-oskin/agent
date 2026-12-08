---
title: Saving and restoring a session
description: /session save writes every open agent, the schedule and the settings to a file, and /session load brings them back.
---

# Saving and restoring a session

`/session save` writes everything that is open to one file. `/session load` brings it back, in this run or a later one.

```text
/session save project-x
... quit, come back tomorrow ...
/session load project-x
```

| Command | What it does |
| --- | --- |
| `/session save [NAME]` | Save the settings and every open agent |
| `/session load [NAME]` | Replace what is open with a saved session |
| `/session list` | The saved sessions, newest first |

`NAME` defaults to the last one used in this run, then to `default`. Files are kept in `~/.agent_sessions/NAME.json`. A `NAME` that contains a slash or ends in `.json` is used as a path.

To save or load one agent's conversation only, use `/context save FILE` and `/context load FILE` (see [REPL session](repl-session.md)). `/save` writes the settings to the prefs file, where they become the defaults for every run.

## What is saved

For each agent:

- its name and conversation
- its model, reviewer, enabled tools and toolsets, skill and system prompt
- its working directory
- its loaded extensions (`/load`)
- its shells (see below)
- its scheduled commands, with the time each next runs

For the whole session: every setting, and in `agent_tui` which agent was in view.

Not saved:

- API keys and MCP server definitions. On load, the ones in effect are kept.
- Variables and anything else set inside a shell.
- The page the browser was on.
- A reply that was still being written. The file holds that agent's conversation up to its last finished turn, and `/session save` names the agents this applies to.

The file holds whole conversations and is readable only by you (mode 600).

## Loading

`/session load` closes every open agent and opens the saved ones. In `agent_tui` the lane you type it in becomes the first saved agent, and each pane shows the end of its restored conversation. Work in progress in other agents is cancelled.

The plain REPL has one agent. Loading a file that holds several restores the first and names the rest.

A model can run `/session save` through `session_command`. It cannot run `/session load`, which would replace the agent in the middle of its own reply.

### Shells

- A shell opened with `/shell new NAME` is reopened in its directory.
- A connection opened with `/shell ssh HOST` is reconnected, and moved back to its directory. If the host cannot be reached, the load carries on and says so.
- A connection that came about because the agent, or you with `!`, ran `ssh HOST` in the shell is not reopened. The agent is told in its conversation that the connection is closed and that commands now run on this computer, so it does not carry on as if it were still on the host.

### Schedule

- A repeating command keeps its rhythm: it next runs at its first slot after the load. Runs missed while the session was closed are not made up.
- A one-time command whose time has not come is restored. One whose time passed while the session was closed is dropped and listed.

## In code

- `agentlib/session_file.py`: the file format, and saving and restoring one agent
- `agentlib/session_commands.py`: the `/session` command
- `agent_tui.py`: `_session_save` and `_session_load` for all lanes
