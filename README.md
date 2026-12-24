# agent

Local-first **CLI agent** that drives a **tool-using** loop against **Ollama** by default, with optional **hosted OpenAI-compatible** APIs for the primary model or a second opinion.

It can run as:

- **Interactive REPL** (default when you run it with no question)
- **One-shot mode** (pass a question on the command line; works without a TTY for scripting)

## What it does

- Sends your request (plus conversation history) to the model using **native Ollama tool calling** by default (`tool_call_mode: native`), with a **`json`** fallback that parses structured **`tool_call` / `answer`** objects from assistant text when needed.
- **Core tools** cover web (DuckDuckGo search, fetch HTML), the filesystem, `git`, shell commands, and in-process Python.
- **Web verification is opt-in.** By default the model decides when to search. `/set web_verification on` adds a router check on every request and holds answers until a page has been fetched — better grounding for current events, at 2–3 extra model calls per turn.
- **Plugin toolsets** add optional tools from a `tools/` directory, gated by your settings and per-request routing.
- **Skills** (JSON in `skills/`) are named instructions for a kind of work. Keep one on for a session (`/skill use concise`) or apply one to a single request (`/skill run git …`), where it can also plan and run a **multi-step workflow**.
- A **context window** helper can summarize older turns when the transcript grows; settings live in `~/.agent.json` and the REPL.
- **`agent_knowledge.txt`** (repo root) is optional reading for **LLMs** writing Python that **drives this agent** from `/call_python` (`ai()`, `session`, batching and bridge patterns like `foreach_line.py` / `telegram_channel_ai.py`).

## Documentation

Longer user guides (core tools, plugin toolsets, `/load` extensions, cwd/context/`/source`, `/while`, settings, extension settings, **`/help`**, environment/prefs, queue, code pipeline) live under **[docs/](docs/index.md)**. The marketing site also lists **[recommended local Ollama models](https://openchainsaw.com/docs/recommended-local-models/)**.

## Install

The project uses [`uv`](https://github.com/astral-sh/uv).

### Develop / run from a clone

```bash
brew install uv   # or install uv by another method
uv sync
```

Use `./agent.py` or `uv run python agent.py` (see **Run** below).

### Put `agent` and `agent_tui` on your `PATH` (`uv tool install`)

From the repository root, install an isolated tool environment with the console scripts:

```bash
# CLI only
uv tool install .

# CLI + Textual TUI (agent_tui needs the tui extra)
uv tool install ".[tui]"
```

Then use **`agent`** and **`agent_tui`** from any directory (same flags as `./agent.py` / `./agent_tui.py`). **`uv`** prints where executables are linked (often `~/.local/bin`; ensure that directory is on your `PATH`).

Updates after pulling git changes:

```bash
uv tool install --reinstall ".[tui]"
```

Remove the tools:

```bash
uv tool uninstall agent
```

When this package is published to an index, you will also be able to run `uv tool install agent` (the PyPI/name story may evolve; installing from a path remains the reliable option for this repo).

**Other ways to run (no global install):**

| Goal | Command |
|------|---------|
| From any cwd, no install | `/path/to/ollama-test/agent.py …` or `agent_tui.py` (auto-reexec via project `.venv` / `uv run --project`) |
| From repo clone | `./agent.py` · `uv run python agent.py` |
| TUI from clone | `uv run --extra tui python agent_tui.py` |

## Run

| Mode | Command |
|------|---------|
| Interactive REPL | `./agent.py` · `uv run python agent.py` · or **`agent`** after `uv tool install .` |
| One-shot | `./agent.py "…"` · or **`agent` "…"` |
| Help | `./agent.py --help` · or **`agent --help`** |
| List tools and on/off state | `./agent.py --list-tools` · or **`agent --list-tools`** |
| Multi-agent TUI | **`agent_tui`** after `uv tool install ".[tui]"` · or `uv run --extra tui python agent_tui.py` (see **Multi-agent Textual UI** below) |
| Web chat for several people | `./agent_http.py DIR` · or **`agent_http DIR`** after `uv tool install .` (see [docs/http.md](docs/http.md)) |

## CLI options (summary)

| Option | Purpose |
|--------|---------|
| `--config <file>` | Use this JSON file instead of `~/.agent.json` |
| `--model` / `--model=<name>` | Set primary model for this process (`OLLAMA_MODEL` for Ollama, or hosted model id if primary is hosted) |
| `--list-tools` | Print **core** tools, ids, and on/off for this session, then exit (for plugin toolsets, use `/tools` in the REPL) |
| `--enable-tool <id>` / `--disable-tool <id>` | Toggle tools for this run (repeatable) |
| `--verbose` [0\|1\|2\|3] | `0` default; `1` logs tool use; `2` also streams raw model JSON (local Ollama); `3` also prints the full prompts sent to the model. Bare `--verbose` means `2` |
| `--debug_log <file>` | Append full LLM request payloads to a file instead of the console |
| `--skill <name>` | Start with this skill in use (`off` for none) |
| `--load-context <file>` | Load session JSON; **requires** a question on the same command line |
| `--save-context <file>` | After the run, write the context bundle to this file |
| `--second-opinion` | Honor second-opinion when the model asks (see prefs) |
| `--cloud-ai` | Allow hosted / cloud-style backends per preferences |

Run `./agent.py --help` for the full text.

## Multi-agent Textual UI (`agent_tui.py`)

Multiple agent **lanes** in one terminal: borderless layout, input at the bottom, expandable **thinking** panel, and a **Ctrl+S** sidebar (hidden by default) to switch lanes. The header shows **idle/busy** status and live **tok/s** while generating. It also shows how full the current agent's context window is, e.g. `context 12.4k / 32.8k (38%)`: tokens used as the model last reported them, then the window size. A `~` marks an estimate (before the first reply, or after `/clear` or `/compact`).

**Requires** the Textual stack (not installed by default):

```bash
uv sync --extra tui
uv run --extra tui python agent_tui.py
uv run --extra tui python agent_tui.py --agent Planner:llama3.2:latest --agent Coder:qwen2.5-coder:latest
```

**`--config PATH`** uses PATH as the settings file instead of `~/.agent.json`, as it does for `agent`. **`--resume`** starts from the session the `auto_save` setting last saved (see **[docs/session-save.md](docs/session-save.md)**).

**`--sandbox`** (macOS, both programs) limits what the agent can change to the directory it was started in and its subdirectories: see **[docs/sandbox.md](docs/sandbox.md)**.

Repeat **`--agent LABEL` or `--agent LABEL:MODEL`** for more lanes. Omit **`:MODEL`** to use your default primary model from prefs.

The TUI takes its colours from your terminal's colour scheme (it asks the terminal at startup). Use **`--theme NAME`** for a fixed Textual theme instead, for example **`--theme textual-dark`** or **`--theme nord`**.

**Keyboard (prompt):** **Enter** send · **Shift+Enter** / **Ctrl+J** newline · **Tab** complete slash commands (lists ambiguous choices in the transcript) · **↑/↓** history on first/last line · **Ctrl+↑/↓** always recall · **Ctrl+C** clear typed input (or copy selection when empty; during a turn, **Ctrl+C** twice cancels) · **Ctrl+Q** quit · **Ctrl+S** toggle agent sidebar · **Ctrl+T** show or hide the thinking panel (sets `thinking_panel` and `show_thinking` together).

| Command | Purpose |
|---------|---------|
| **`/list`** · **`/switch NAME`** | Inspect agents and focus another lane |
| **`/fork NAME ["cmd1,cmd2,…"]`** | New lane; optional quoted list runs initial commands (commas split; use `'…'` or **`\,`** inside the quotes for a literal comma—the same rules as **`/fork help`**) |
| **`/fork_background …`** | Same as **`/fork`** but keep the current lane focused |
| **`/kill NAME`** | Remove a lane by display name (**one** lane must stay) |
| **`/send AGENT WORDS…`** | Async: run on another lane (or **`self`**) without blocking; queues during an in-flight turn |
| **`/turn AGENT WORDS…`** | Blocking: run on **`self`** or another lane and get output (e.g. **`/turn self What is 2+2?`**) |
| **`/send AGENT "a,b"`** | Run **several** lines on another lane (`a` then `b`); inner quoting matches **`/fork`** (single-quoted fragments, **`\,`** for literal commas) |
| **`/clipboard`** | **`copy`** last assistant reply · **`copy all`** session JSON · **`paste`** loads the OS clipboard into the **prompt for editing** (nothing runs until you press Enter) |

In the TUI, normal slash-command help and confirmations appear in the **main transcript** (with your **You/**assistant messages), so they stay visually separate from the tool/thinking strip.

## Configuration

- **Default file:** `~/.agent.json` (a setting name the agent does not know is reported at startup and ignored).
- **Override path:** `--config ./path/to/agent.json`
- In the **REPL**, **`/show`** lists the settings you have changed (**`/show all`** lists every one), **`/set NAME VALUE`** changes one, **`/reset NAME`** puts it back, and **`/save`** writes the file.
- Tools, the system prompt and skills have their own commands: **`/tools`**, **`/prompt`**, **`/skill`**. The full list is in **[docs/settings-repl.md](docs/settings-repl.md)**. Prefs vs env vars: **[docs/environment.md](docs/environment.md)**.

## Interactive REPL (important commands)

| Command | Purpose |
|---------|---------|
| `/help` | Command list (many topics use **`<topic> help`**, e.g. **`/set help`**, **`/while help`**) — see **[docs/help-repl.md](docs/help-repl.md)** |
| `/load` · `/unload` · `/extensions` | Load optional REPL extensions from a `.py` file (`register_repl`), list loaded paths, or unload all — see **[docs/repl-extensions.md](docs/repl-extensions.md)** |
| `/cd` · `/chdir` | Set the session working directory (tools, `run_command`, `!`) — see **[docs/repl-session.md](docs/repl-session.md)** |
| `/schedule` | Run a line later: `in 10m LINE`, `at 15:30 LINE`, `every 5m LINE`, `cancel NAME` — see **[docs/schedule.md](docs/schedule.md)** |
| `/history` | The full conversation, including what was summarised out of the model's context: `/history [N]`, `search WORDS`, `read N [COUNT]`, `save FILE` — see **[docs/session-save.md](docs/session-save.md)** |
| `/session` | Save and restore everything that is open: `save [NAME]`, `load [NAME]`, `list` — see **[docs/session-save.md](docs/session-save.md)** |
| `/shell` | The shells the session keeps open: list, `ssh HOST`, `new`, `use`, `close`, `restart` — see **[docs/shell.md](docs/shell.md)** |
| `/context …` · `/load_context` · `/save_context` | Load/save transcript JSON; **`/context start_log`** enables per-turn auto-save to a file — see **[docs/repl-session.md](docs/repl-session.md)** |
| `/source FILE` | Run each non-empty line of a UTF-8 file as a REPL line (batch setup) — **[docs/repl-session.md](docs/repl-session.md)** |
| `/quit` | Exit |
| `/clear` | Clear in-memory messages |
| `/compact` | Optional target **N%** (e.g. `25%`) or **word count** (e.g. `400`); default **10%** of current estimated tokens. Asks the primary LLM to compress the transcript, then replaces all messages with that summary (same scratch reset as `/clear`). |
| `/show models` | List local Ollama models (`/api/tags`) |
| `/usage` · `/tokens` | Show last Ollama prompt/completion usage from `/api/chat` (same command; **`/tokens`** is an alias) |
| `/show model` | The model that answers (Ollama or hosted) |
| `/show reviewer` | The **second-opinion** model, or `off` |
| `/while [--max N] 'condition' do 'prompt' [, 'prompt' …]` | Same idea as **`while (condition) { … }`**: judge **1** = condition **true** (stay in loop), **0** = **false** (exit). After each **true** check, runs every **comma-separated** body prompt as its own REPL turn (step 1/N …), then re-checks. Capped by **--max** (default 50). See **`/while help`** and **[docs/while-repl.md](docs/while-repl.md)**. |
| `/skill list` · `/skill show [NAME]` | The skills, marking the one in use · one skill in full |
| `/skill use NAME` · `/skill off` | Use a skill for the rest of the session · use none |
| `/skill run NAME REQUEST` · `/skill auto REQUEST` | Answer one request with a skill (the model picks it with `auto`), running its workflow |
| `/set NAME VALUE` · `/show [NAME\|all]` · `/reset NAME` | Change, print or reset a setting (model, thinking, streaming, limits, …) |
| `/save` · `/lock` | Write settings to the prefs file · freeze settings for this session |
| `/tools` · `/prompt` | Tools and toolsets · system prompt |
| `/clipboard copy` · `/clipboard copy all` · `/clipboard paste` | Clipboard: last answer, full session JSON, or load clipboard **into your next input** without auto-running (**paste** echoes in the stdin REPL; **`agent_tui`** puts text in the prompt box) |

**Tab completion:** In the CLI REPL and TUI prompt, **Tab** completes slash commands and common subcommands from one registry. **`/set model`** and **`/show model`** complete against local Ollama model names probed at startup. When several choices match and the prefix cannot extend, the CLI (readline) or TUI (transcript) lists the options.

**Multi-agent hooks** (**`/send`** and related) need a UI that wires enqueue/delegate (e.g. **`agent_tui.py`**); in a plain stdin REPL they print a setup hint instead of forwarding.

At `verbose=0`, startup is minimal (`Interactive mode. Type /help for commands.`). Use `/set verbose 1` or `2` for a richer startup banner and tool logging.

## Embedding / Python API

Drive the same **`AgentSession`** as the CLI from Python:

```python
from agentlib import build_embedded_session

app, session = build_embedded_session(verbose=0)
result = session.execute_line("What is 2+2?")
```

Pass **`emit=...`** to **`execute_line`** for streaming events (thinking, tool progress, partial answers). See **`agent_embedded.py`** for a runnable demo and the website **[Embedding tutorial](https://openchainsaw.com/docs/embedding-tutorial/)** for a full walkthrough. **`agent_tui.py`** builds one shared **`AgentApp`** and one session per lane the same way.

## Core behavior

### Primary and reviewer LLMs

- **Primary** defaults to local **Ollama**. **`/set model omlx`** switches to an omlx server on this computer (Apple silicon, MLX), with the same tool calling, streaming and context tracking: see **[docs/omlx.md](docs/omlx.md)**. Any other OpenAI-compatible server or hosted API: `/set model hosted URL MODEL [API_KEY]`. A bare `/set model NAME` picks another model on the server in use; `/set model ollama [NAME]` goes back to Ollama.
- A **second-opinion** path can use another Ollama model or a separate hosted profile (`/set reviewer NAME` or `/set reviewer hosted URL MODEL [API_KEY]`). `/set reviewer off` turns it off again.
- **Tool transport:** default **`tool_call_mode`** is **`native`** (Ollama **`tools`** on `/api/chat`). Use **`/set tool_call_mode json`** to revert to JSON-in-content tool calls; **`/show tool_call_mode`** prints the current mode.

### Context window

The agent can **compact** older transcript turns when a heuristic size threshold is hit. Compaction shortens only the **context** sent to the model; each agent also keeps a full **history**, which `/session save` stores (see **[docs/session-save.md](docs/session-save.md)**). The size counts the system prompt, the tool definitions and the arguments of earlier tool calls as well as the text; very large messages are shortened when there is nothing older to summarise. If a reply is still cut off in the middle of a tool call (Ollama answers 500 "invalid tool call arguments"), the agent summarises and asks once more. Configure it with the `context_tokens`, `context_trigger`, `context_target` and `context_keep_tail` settings, turn it off with `/set context_manager off`, and keep the change with `/save`. Details: **[docs/environment.md](docs/environment.md)**.

### Web search

Web search result count is capped; configure via `~/.agent.json` / `/settings agent` where exposed. **Backend:** set **`search_web_backend`** to **`ddg`** (default, DuckDuckGo HTML + instant answer), **`searxng`** (needs **`searxng_url`**), or **`brave`** (Brave Search API — set **`brave_search_api_key`**). See **[docs/environment.md](docs/environment.md)**.

### MCP (Model Context Protocol) tools

Optional **external tools** via MCP servers:

- Use **`/mcp help`** in the REPL for **`list`**, **`status`**, **`add`**, **`remove`**, **`enable`** / **`disable`**, and **`reload`** (prefs keys **`mcp_enabled`** and **`mcp_servers`**). Full behavior, **stdio framing** (**`content-length`** vs **`ndjson`**), and examples: **[docs/environment.md](docs/environment.md#mcp-model-context-protocol)**.
- **stdio:** subprocess + JSON-RPC. Default wire format is **Content-Length** framing (typical for **`npx`** / Node servers). Python MCP SDK / **FastMCP** servers need **`--framing ndjson`** (stored as **`stdio_framing`** in prefs).
- **HTTP:** JSON-RPC POST to a URL (simple request/response).
- Each MCP tool appears as **`mcp_<server>_<tool>`** when it is in **this session's** **`enabled_tools`** (shared servers via **`/mcp enable`**, per-session via **`/mcp session on`**; **`/fork`** copies the parent's set).
- After MCP-related prefs change in the REPL, resync runs **in the background** when MCP is enabled; use **`/mcp status`** or **`/tools reload`** as documented in **environment.md**.

## Tools

### Built-in (core) tools

These are always defined by the agent; you can **disable** ones you do not want the model to call (blocked calls return an error string to the model so it can recover).

| ID | Role |
|----|------|
| `search_web` | Web search (DuckDuckGo HTML); can also fetch excerpts from the top result pages |
| `fetch_page` | Fetch a URL and return its text; long pages are cut to the parts that match what you are looking for |
| `run_command` | Run a shell command (reports the exit code). The shell stays open, so `cd` and variables last between commands, locally or over ssh: **[docs/shell.md](docs/shell.md)** |
| `use_git` | Vetted `git` operations |
| `write_file` | Create or overwrite a file |
| `read_file` | Read a file, in parts when it is long |
| `edit_file` | Replace an exact piece of text in a file |
| `grep` | Regex search in a file or directory (ripgrep-like, Python `re`) |
| `find_files` | Find files by name or glob |
| `list_directory` | List a directory |
| `download_file` | Download a URL to a path |
| `replace_text` | Regex search-and-replace in a file |
| `call_python` | Run Python in-process |
| `task_list` | Checklist the model keeps for multi-step work |
| `ask_user` | Ask you a question mid-task (interactive REPL and TUI only) |
| `session_command` | Run one REPL slash command (e.g. `/show thinking`, `/show models`) and return its output to the model — **[docs/session-command.md](docs/session-command.md)** |

Aliases exist for natural phrasing (e.g. “web search” → `search_web`); the REPL suggests names if you mistype one. Full table and parameter lines: **[docs/core-tools.md](docs/core-tools.md)**.

**REPL:** `/tools` lists core tools and **plugin** toolsets. `/tools enable NAME` and `/tools disable NAME` switch them.

**CLI:** `--enable-tool` / `--disable-tool` (same ids).

### Plugin toolsets (optional)

Extra tools ship as **Python modules** in a **tools directory**:

- **Default directory:** the repo’s `tools/` package (bundled `dev`, `desktop`, etc.).
- **Override:** the **`tools_dir`** field in `~/.agent.json` (set via `/set tools_dir …` and `/save`; see **[docs/environment.md](docs/environment.md)**).

Each plugin file defines a **`TOOLSET`** dict: `name`, `description`, optional `triggers` (keywords or `regex:…` patterns), and a list of tools (`id`, `description`, `aliases`, `handler`).

- **Enabling:** `/tools enable NAME` turns on a toolset and its tools. Toolsets are **off** until you enable them.
- **Routing:** If **multiple** toolsets are enabled, the agent tries to **expose only** toolsets whose triggers match the current user request (keeps the tool list smaller). If only **one** toolset is enabled, it is always considered active for that request. If nothing matches, enabled toolsets are all considered (fallback).
- **Reload:** after adding a new `.py` file, run `/tools reload` so imports refresh without restarting.
- **Details:** `/tools describe NAME` or `<toolset-name>` for parameters and return shape (where documented).

### Example bundled toolsets

| Toolset | Notes |
|---------|--------|
| `dev` | e.g. `run_pytest` — runs the project test suite (`uv run pytest` when `uv.lock` exists) |
| `desktop` | e.g. `open_url` — macOS `open` in the default browser |
| `browser` | Drive web pages: fill in forms, click, choose from dropdowns, log in. Works with Chromium, WebKit or Brave. Install **`uv sync --extra browser`**; see **[docs/browser.md](docs/browser.md)** |
| `applescript` | `run_applescript` (macOS `osascript`) — see **[docs/plugin-toolsets.md](docs/plugin-toolsets.md)** |
| `schedule` | Have a command run later, once at a time or at an interval (`schedule_add`, `schedule_list`, `schedule_cancel`) — see **[docs/schedule.md](docs/schedule.md)** |
| `history` | Look up what was said earlier, word for word (`history_search`, `history_read`). Switched on by itself the first time a conversation's context is summarised — see **[docs/session-save.md](docs/session-save.md)** |
| `agents` | In **agent_tui**, start helper agents, give them work, read their answers and stop them (`agent_start`, `agent_ask`, …) — see **[docs/agents.md](docs/agents.md)** |
| `queue` | Named in-memory FIFO lists for the model (`list_add`, …) — see **[docs/queue.md](docs/queue.md)** and optional **`/queue`** REPL extension |

## Skills

A skill is a named set of instructions for one kind of work, kept as a small JSON file with a `description` and a `prompt`. 27 are shipped, from ways of working (`coding`, `concise`, `code_review`, `debugging`) to subject areas (`python`, `git`, `docker`, `rust`).

- **For a session:** `/skill use NAME` adds the skill's prompt to every request; `/skill off` stops. New sessions start with the skill named by the `skill` setting (default `coding`; `/set skill off` for none, `--skill NAME` for one run).
- **For one request:** `/skill run NAME REQUEST`, or `/skill auto REQUEST` to let the model choose. A skill with a `workflow` first plans steps and then runs them one at a time.
- **Your own:** put JSON files in a directory, `/set skills_dir PATH`, `/save`, `/skill reload`. They are added to the shipped skills.
- **Trigger matching** (off by default): `/set skill_auto_match_triggers on` applies a skill to an ordinary message that contains one of its trigger phrases.

Skills replace the earlier prompt templates. Full guide: **[docs/skills.md](docs/skills.md)**.

## Ollama “thinking” (optional)

For models that support it, the agent can send a **`think`** field. The reasoning is shown while it arrives (on stderr in the terminal, in the thinking panel in the TUI):

- `/set thinking off|on|low|medium|high`
- `/set show_thinking off` hides the reasoning (the model still thinks); `on` shows it again
- `/set thinking_panel always` keeps `agent_tui`'s reasoning panel open, with the last reasoning in it, instead of only while the model reasons; `auto` is the default

Some model families (e.g. `gpt-oss:*`) expect a **level**; for them `/set thinking on` means `medium`.

### How replies are displayed

Reply text appears while the model writes it. When the model says something, calls a tool, and then says more, each piece is its own block, in order, with the tool line between them. The answer is not printed a second time at the end.

Two display options, both on by default (`/save` to persist a change):

- **`/set streaming off`**: show only the finished answer, not the text as it is generated.
- **`/set show_thinking off`**: hide the model's reasoning.

`--verbose 1` shows each tool call with its parameters instead of the short progress line.

## Safety and robustness

- **Disabled tools** are not executed; the model gets a clear refusal string.
- **Tool failures** (exceptions, bad subprocess exit, etc.) are turned into a **result string** for the model instead of crashing the process.
- **Ctrl-C** during a long model or tool run cancels the **current** operation; the REPL **stays** running (prints `[Cancelled]`).
- In the **TUI prompt**, **Ctrl+C** clears the current line when it has text; when empty and idle, it copies a selection.
- In the REPL, **line editing** uses **readline** with history in `~/.agent_repl_history` and **Tab** completion for slash commands.

## Tests

```bash
uv run pytest
```

Some tests are marked for optional live Ollama runs; see `pyproject.toml` markers.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE).
