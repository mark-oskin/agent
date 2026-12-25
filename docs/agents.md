---
title: Helper agents
description: In agent_tui a model can start other agents, give them work, read their answers and stop them.
---

# Helper agents

In `agent_tui`, an agent can start other agents and hand work to them: one to search while another edits, or several working on parts of a job at the same time. Each helper gets a pane of its own (Ctrl+S shows the list), so you can watch it work or type to it yourself.

```text
> Start two helpers. Have one summarise README.md and the other list the open TODOs in src/. Give me both.
```

The tools are on in every `agent_tui` session. They do not exist in the plain REPL: there the tools answer that there are no other agents.

---

## The tools

| Tool | What it does |
|---|---|
| `agent_start` | Start a helper with an empty conversation. It knows only what it is told. An optional `task` starts it working at once, in the background. |
| `agent_fork` | Start a helper with a copy of this conversation, for when it needs to know what has been said. |
| `agent_ask` | Send a message and wait for the answer, which comes back as text. |
| `agent_tell` | Send a message without waiting. |
| `agent_read` | Wait until a helper has finished what it is doing and return its latest answer. |
| `agent_list` | Each agent's name, whether it is working or idle, and the start of its last answer. |
| `agent_stop` | Stop another agent and close its pane. Work it was doing is cancelled. |
| `agent_end` | An agent that another agent started closes itself. Its pane goes when the reply it is writing is finished, and its final answer can still be read with `agent_read`. An agent you opened yourself is refused: only you close it. |

Two ways to use them:

- **One at a time:** `agent_start`, then `agent_ask` for each question, then `agent_stop`.
- **Several at once:** `agent_start` each helper with a `task`, then `agent_read` each one, then `agent_stop`.

### What a helper is

- It uses the same model, settings, tools and working directory as the agent that started it.
- With `agent_start` its conversation is empty. With `agent_fork` it has a copy of the starter's conversation up to that point.
- It has its own shell (see [Shell sessions](shell.md)), which is closed when the helper is stopped.
- It can start helpers of its own. At most 1024 agents can be open at a time.

### Limits and safeguards

- **`agent_ask` and `agent_read` wait up to 300 seconds** by default (`timeout`, at most 1800). After that the helper keeps working and `agent_read` picks up the answer later.
- **Two agents cannot wait for each other.** If a helper is waiting for an answer from the agent that now asks it something, the ask is refused with an explanation.
- **An agent can stop any other agent**, including one you opened yourself at startup or with `/fork`, and one that another agent started can close itself with `agent_end`. An agent you opened yourself cannot close itself, and neither can the last agent left.
- **A message may be a slash command**, and it runs in the other agent as if typed there. That includes `/quit`, which closes that agent only; `/quit` typed at the prompt still quits `agent_tui`.

---

## Doing it yourself

The slash commands are unchanged and work on the same agents:

| Command | What it does |
|---|---|
| `/fork NAME` | Start an agent with a copy of this conversation and switch to it. |
| `/fork_background NAME` | The same, without switching. |
| `/list` | List the agents. |
| `/send NAME LINE` | Send a line without waiting. |
| `/turn NAME LINE` | Send a line and wait for the result. |
| `/kill NAME` | Close an agent. If it is working, that work is cancelled. Other agents carry on. |

## See also

- [Plugin toolsets](plugin-toolsets.md)
- [session_command](session-command.md)
- [Shell sessions](shell.md)
