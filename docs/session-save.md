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

`NAME` defaults to the last one used in this run, then to `default`. A session is the file `~/.agent_sessions/NAME.json` and the folder `NAME.data` beside it, which holds the conversations; keep the two together when you move or copy one. A `NAME` that contains a slash or ends in `.json` is used as a path.

To save or load one agent's conversation only, use `/context save FILE` and `/context load FILE` (see [REPL session](repl-session.md)). `/save` writes the settings to the prefs file, where they become the defaults for every run.

## What is saved

For each agent:

- its name
- its **history**: everything said and done, in full, however long
- its **context**: what the model is sent, which is shorter than the history once older messages have been summarised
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

## History and context

Each agent keeps two things. The **history** is the full record: your messages, the replies, the tool calls and their results. The **context** is what the model is sent on the next turn. They are the same until the conversation nears the model's context window; then older messages in the context are replaced by a summary, and the history keeps them.

On load, the context comes back exactly as it was saved, already summarised, so there is nothing to summarise again and no waiting. The pane in `agent_tui` is redrawn from the history, with a line marking where the context was shortened. `/clear` empties both.

### Reading the history

```text
/history                 the last 10 entries, shortened
/history 30              the last 30
/history search WORDS    entries that contain the words, newest first
/history read 12 3       entry 12 in full, and the two after it
/history save talk.md    the whole conversation as Markdown
```

### The model can read it too

A summary keeps the facts it can, but it is shorter than what it replaces and can drop a detail. The first time an agent's context is summarised, the `history` toolset is switched on for it, and the summary says so. From then on the model can call `history_search` to find an exact earlier value, name, path, command or result, and `history_read` to read the entries around a match in full. Tool calls and their results are part of the history, so what a tool returned an hour ago can be found again without running it.

Summaries themselves are sized to the material: a few hundred words for a short exchange, up to about 4,000 for a very long one, written as a list of facts with their values.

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

## Saving automatically

Off by default. Turn it on with:

```text
/set auto_save on
/save
```

With it on, the session is saved after every finished turn and when you quit. Each working directory has its own automatic save (`~/.agent_sessions/autosave-DIRECTORY-….json`), so two projects do not overwrite each other. If two copies of the program run in the same directory, the second one saves under the next name and leaves the first one's file alone. A save after a turn is cheap whatever the length of the conversation: the new history entries are appended to the agent's history file, and one small file of settings and pointers is rewritten. The summarised start of the context is written only when a summary is made. In `agent_tui` that is every agent; in the plain REPL it is the one conversation.

To pick up where you left off:

- `agent_tui --resume` starts from the automatic save.
- `/session load autosave` does the same from inside either program. `autosave` here means the latest automatic save for the directory the program was started in.

The first automatic save of a run keeps what the previous run left as `autosave-previous`, so starting something new does not destroy the last session. `/session load autosave-previous` brings it back.

## In code

- `agentlib/session_file.py`: the file format, and saving and restoring one agent
- `agentlib/session_commands.py`: the `/session` command
- `agent_tui.py`: `_session_save` and `_session_load` for all lanes
