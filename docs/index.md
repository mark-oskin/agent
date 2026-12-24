---
title: Documentation index
description: User-facing guides for core tools, plugin toolsets, REPL control flow, settings, help, environment, extension prefs, and bundled extensions.
---

# Documentation

These pages complement [README.md](../README.md) with deeper, website-style guides. The REPL’s `/help` lists slash commands; **`/set help`** and per-command **`… help`** cover settings (see [REPL help](help-repl.md)).

| Topic | Description |
|--------|-------------|
| [Recommended local models](recommended-local-models.md) | Ollama tags we recommend as starting points (`qwen3.6`, `gemma4`, …) |
| [omlx and other OpenAI-compatible servers](omlx.md) | Use omlx (MLX on Apple silicon), LM Studio, llama.cpp or a hosted API instead of Ollama: `/set model omlx` |
| [Core tools](core-tools.md) | Every built-in tool id, role, and parameter summary |
| [Plugin toolsets](plugin-toolsets.md) | Bundled optional toolsets (`dev`, `desktop`, `browser`, …) and how to enable them |
| [REPL extensions](repl-extensions.md) | `/load`, `/unload`, `/extensions`, `/tokens`, extension API sketch |
| [REPL session & context](repl-session.md) | `/cd`, `/context`, `/load_context`, `/save_context`, `/source`, JSON bundle format |
| [Queue toolset and `/queue`](queue.md) | Named FIFO lists for the model and optional REPL commands |
| [Code extension (`/code`)](code-extension.md) | `/load code`: make a change, run the tests, fix failures until they pass |
| [`/while` loop](while-repl.md) | Model-judged condition loop, `--max`, comma-separated body prompts |
| [Extension settings](extension-settings.md) | Settings that extensions add (e.g. `code_pipeline.fix_attempts_max`) and how an extension declares them |
| [Scheduler](schedule.md) | An agent asks to be given a command later, once at a time or at an interval; `/schedule` |
| [Saving and restoring a session](session-save.md) | `/session save` and `/session load`: every open agent, the schedule and the settings |
| [Helper agents](agents.md) | In `agent_tui`, a model starts other agents, gives them work, reads their answers and stops them |
| [Shell sessions](shell.md) | Commands run in a shell that stays open: `cd` and variables last between turns; ssh to another computer; `/shell` |
| [Web chat for several people](http.md) | `agent_http`: a chat page served from your computer, with a login, separate chats, files and memory for each person, pictures, and pages and small apps the model builds and hosts |
| [Sandbox](sandbox.md) | `--sandbox` on macOS: the agent and everything it runs can change files only in the project directory; the network stays open |
| [Browser tools](browser.md) | The model drives web pages: forms, buttons, dropdowns, logins; Chromium, WebKit or Brave |
| [Settings (`/set`, `/show`)](settings-repl.md) | The settings commands: `/set`, `/show`, `/reset`, `/save`, `/lock`, `/tools`, `/prompt` |
| [Skills (`/skill`)](skills.md) | Named instructions for a kind of work: use one for a session or a single request, and write your own |
| [session_command](session-command.md) | Native tool: model runs REPL slash commands and reads captured output |
| [REPL help (`/help`)](help-repl.md) | Built-in listing, extension lines, `<command> help` pattern, Tab completion |
| [MCP (Model Context Protocol)](mcp.md) | External tools via **`/mcp`**; stdio vs HTTP; **`--framing ndjson`** for Python SDK servers |
| [Configuration & environment](environment.md) | Prefs JSON vs env; context manager keys; MCP prefs detail |
