---
title: Plugin toolsets
description: Optional LLM tools from the tools/ directory; enable with /tools enable NAME, routing by triggers, reload after new files.
---

# Plugin toolsets

**Plugin toolsets** add tools from Python modules under a **tools directory**. They are **off** until you enable them.

**Default directory:** the repo’s `tools/` package. **Override:** `tools_dir` in your config JSON (`/set tools_dir …` then `/save`; see [Configuration & environment](environment.md)).

Each module exports a **`TOOLSET`** dict: `name`, `description`, optional `triggers`, and a list of tools (`id`, `description`, `aliases`, `handler`, optional `parameters_schema` or `params`, and `returns`). The model sees the `description` and the parameters; write the description as plain sentences saying what the tool does and when to use it.

---

## Enabling, routing, reload

- **Enable:** `/tools enable NAME` (e.g. `/tools enable queue`).
- **Routing:** With **multiple** toolsets enabled, the agent tries to expose only toolsets whose **triggers** match the current user message (smaller tool list). With **one** toolset enabled, it is always active. If nothing matches, all enabled toolsets are considered (fallback).
- **Reload:** After adding a new `.py` file, `/tools reload` refreshes imports without restarting.
- **Details:** `/tools describe NAME` or `<toolset-name>` for parameters where documented.

**CLI:** `-enable-tool` / `-disable-tool` accept tool ids.

---

## Bundled toolsets (this repo)

| Toolset | Tools / notes |
|---------|----------------|
| `dev` | `run_pytest` — test suite (`uv run pytest` when `uv.lock` exists, else `python3 -m pytest`). |
| `desktop` | `open_url` — macOS `open` in the default browser (`http`/`https` only). |
| `queue` | `list_add`, `list_remove`, `list_peek`, `list_length`, `list_clear`, `list_names` — see [Queue toolset and `/queue`](queue.md). |
| `browser` | Drive web pages: `browser_open`, `browser_click`, `browser_fill`, `browser_select`, `browser_view`, `browser_read`, `browser_press`, `browser_back`, `browser_close`. The model sees a page as text with numbered elements and acts by number. Chromium, WebKit or Brave. See [Browser tools](browser.md). |
| `applescript` | `run_applescript` — runs AppleScript via `osascript` (timeouts, optional script echo, temp file mode for better error locations). **macOS only; side effects.** |
| `schedule` | `schedule_add`, `schedule_list`, `schedule_cancel`: the agent asks to be given a command later, once at a time or at an interval. See [Scheduler](schedule.md). |
| `history` | `history_search`, `history_read`: the agent looks up what was said earlier in its conversation, word for word. Switched on by itself the first time the context is summarised; see [Saving and restoring a session](session-save.md). |
| `memory` | `memory_write`: the agent saves one fact to the memory file for later conversations. Switched on by `/memory start FILE` and off by `/memory stop`; see [Memory extension](memory-extension.md). |
| `pages` | `publish_page`: the agent puts a web page or small app it wrote at a link. Works only in the web chat, which switches it on for every chat; see [Web chat for several people](http.md). |
| `agents` | In **agent_tui**: `agent_start`, `agent_fork`, `agent_ask`, `agent_tell`, `agent_read`, `agent_list`, `agent_stop`. Start helper agents, give them work, read their answers and stop them. On by default there. See [Helper agents](agents.md). |

---

## REPL extensions vs plugin toolsets

| Mechanism | What it adds | How you turn it on |
|-----------|----------------|---------------------|
| **Plugin toolset** | **LLM** `tool_call` handlers | `/tools enable NAME` |
| **`/load` extension** | **Slash** commands (`/queue`, `/code`, …) | `/load path/to/extension.py` |

Some features use **both** (for example **queue**: toolset `queue` + optional `/load queue_control`).

---

## See also

- [Core tools](core-tools.md)
- [REPL extensions](repl-extensions.md)
- [REPL session & context](repl-session.md) (`/cd`, workspace-relative paths)
- [Settings (`/set`, `/show`)](settings-repl.md)
- [Configuration & environment](environment.md)
- [README § Tools](../README.md#tools)
