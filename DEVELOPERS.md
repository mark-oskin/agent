# Developer guide

The repo ships a thin **`agent.py`** entrypoint; almost all behavior lives in **`agentlib/`** (CLI in `agentlib/app.py`, REPL loop in `agentlib/repl/loop.py`, session and slash commands in `agentlib/session.py`, the settings commands in `agentlib/settings_commands.py`). Data directories include `skills/` and optional plugin tools under `tools/`.

If you change behavior, update **`README.md`**, relevant **`docs/*.md`**, and this file when programmers need new facts.

**`agent_knowledge.txt`** (repository root) is a short, human/LLM-facing note on writing Python that runs **inside** `/call_python` and uses injected **`ai` / `session`** (same idea as `foreach_line.py`, `telegram_channel_ai.py`). It is listed in **`MANIFEST.in`** so source distributions include it. Update it when `/call_python` globals or return shapes change.

## Architecture overview

At a high level the agent runs a loop:

1. Build a **system message** (built-in prompt for the tool-call mode + the skill in use + the skill of a `/skill run` request + environment facts). See [Prompts](#prompts).
2. Send chat messages to the model (Ollama `/api/chat` by default, or hosted equivalents). With the default `tool_call_mode: native`, tool schemas go in the request's `tools` field; in `json` mode (and as an automatic fallback when a native reply is unusable) the request uses `format: json`.
3. Normalize the reply — native `tool_calls` or JSON-in-content — into one **agent dict** with `action: "tool_call" | "answer" | "error"` (`agentlib/agent_json.py`).
4. If a tool is requested, run it, append the tool result back into the message list, and continue. Answers pass through several gates (refusal-despite-tools, deliverable read-back, and — only with `web_verification` on — the web-verification gates) that can push the model back into the loop.

The main pieces:

- **`agentlib/runtime/turn.py`** — `run_agent_conversation_turn(...)` (orchestrates steps, tool execution, budgets, answer gates).
- **`agentlib/runtime/deps.py`** — `ConversationTurnDeps`, the bundle of callables the loop needs.
- **`agentlib/app.py`** — `AgentApp`, the composition root: settings/prefs, tool registry, MCP, `conversation_turn_deps()`, and `build_session()`.
- **`agentlib/llm/calls.py`** — `call_ollama_chat(...)` and related HTTP for Ollama / hosted profiles.
- **`agentlib/sink.py`** — all user-visible output goes through `sink_emit` / `sink_print_compat` (typed `emit` events for the TUI/embedders, stdout/stderr otherwise). Do not `print()` from library code.

### Entry points and session wiring

There is **one** CLI path and **one** place that wires a session:

- **`agentlib.app.main(argv, app=...)`** is the CLI (`agent.py` and the `agent` console script). `AgentApp.run(argv)` just delegates to it. With a question it runs a one-shot turn; without one it calls `AgentApp.run_interactive`.
- **`AgentApp.build_session(...)`** constructs every `AgentSession` — for the stdin REPL (`run_interactive`), for embedding and TUI lanes (`agentlib.embedding.build_embedded_session`), and for tests (`tests/harness.py::build_test_session`). Callers pass session *state* (tools, profiles, skills, dirs); extra keyword arguments override individual `AgentSession` wiring arguments (host hooks such as `python_fork_agent`, or stubs in tests). When `AgentSession.__init__` gains a dependency, add it there only.
- **`AgentApp.load_session_defaults()`** loads prefs, reloads plugin toolsets (so a `tools_dir` override applies) and calls `ensure_mcp()`.
- **`AgentSession.system_prompt_for_turn()`** is the session's system prompt override with the skill in use added (`prompts.system_prompt_with_skill`). `skill_in_use()` is the session's own choice (`/skill use`, `--skill`), else the `skill` setting, so every front end starts on the same prompt.
- Shared helpers that used to be copied per caller are `AgentApp` methods: `hosted_review_ready`, `build_agent_system_message`, `prepare_agent_turn_messages`, `while_condition_judge`, `describe_llm_profile_short`, `format_session_*_line`.

### MCP lifecycle

One `McpCluster` (live connections) per `AgentApp`; discovered tool ids are published process-wide in `agentlib/tools/mcp_registry.py`. All connects go through `AgentApp._mcp_apply`, which builds the new cluster, swaps it in, then closes the old one, under a module-level lock. Entry points:

- `ensure_mcp()` — blocking; a no-op when `mcp_enabled` / `mcp_servers` are unchanged since the last sync. Called for every new session (startup, TUI lanes, `/fork`), so creating a session never restarts running servers.
- `sync_mcp()` — blocking; always reconnects.
- `schedule_mcp_resync()` — background thread; always reconnects (used by `/mcp …` and `/tools reload`). Rapid calls coalesce via a ticket: only the latest applies.
- `shutdown_mcp()` — closes everything; registered with `atexit` once a cluster exists so stdio subprocesses do not outlive the agent.

After each swap the app reconciles every live session it built (`AgentSession.mcp_reconcile_tools`): vanished `mcp_*` ids are removed, newly discovered ones enabled unless the session opted out or is locked. Status lines go through `AgentApp._mcp_report` — stderr by default, or a host callback installed with `set_mcp_notifier` (`build_embedded_session(mcp_notify=...)`; `agent_tui` writes them to the focused lane's transcript). Never `print` from MCP code paths.

`agent --help` does not start MCP servers. Tests: `tests/test_mcp_lifecycle.py`.

### Concurrency

`agent_tui.py` runs each lane's turn on its own thread against one shared `AgentApp`. Per-turn scratch state must therefore be a **`ContextVar`** (a new thread starts with a fresh context), never a module global: see the emit sink and terminal reply state in `agentlib/sink.py`, the "answer streamed" flag in `agentlib/llm/streaming.py`, the last raw Ollama message in `agentlib/llm/calls.py`, and the parse note / tool transport in `agentlib/agent_json.py` (`tests/test_turn_state_isolation.py`). Deliberately process-wide: settings, the tool and MCP registries, the Playwright browser in `tools/web.py`, the `--debug_log` path, and `AgentApp._last_ollama_usage` (so `/usage` reports the most recent call from any lane).

## Data directories

### Skills

Skills are JSON files: the shipped ones in `skills/`, plus the user's own from the `skills_dir` setting (`AgentApp.load_skills`; a same-named file of the user's wins). User guide: [docs/skills.md](docs/skills.md).

Each skill can define:

- `description`: one line, shown by `/skill list` and given to the model by `/skill auto`
- `prompt`: the instructions. Keep it short and concrete: a heading line and plain bullets, one instruction each
- `triggers`: phrases for matching a request (only with `skill_auto_match_triggers`; a skill without triggers is never matched)
- `tools`: optional tool allowlist for a `/skill run` request (omit to keep the session's tools; the shipped skills omit it so they cannot go stale when tools change)
- `workflow`: optional multi-step plan execution (`max_steps`, planner prompt, step prompt), used by `/skill run` and `/skill auto` only

A skill reaches the model in one of two places. The skill **in use** for the session is appended to the system prompt as plain text. The skill of a `/skill run` request or a trigger match is appended under an `--- Active skill ---` banner (`skill_suffix`), and is left out when it is the skill already in use.

Code lives in **`agentlib/skills/`**: `loader.load_skills`, `selection.match_skill_detail` (trigger match) and `selection.ml_select_skill_id` (`/skill auto`), `planner.skill_plan_steps` (workflow planning). The command is `agentlib/skill_commands.py`; the session runs a request in `AgentSession._run_with_selected_skill`.

### Scheduler

`agentlib/scheduler.py` (user guide: [docs/schedule.md](docs/schedule.md)). One process-wide `SCHEDULER` holds the jobs of every session (by weak reference) and fires them from one timer thread. A due job is handed to `session.deliver_scheduled(line)`: the default runs the line on a thread and prints it like the REPL does; `agent_tui` replaces it to run the line in the agent's lane. `AgentSession.execute_line` holds a re-entrant per-session lock, so a scheduled line and a typed line never run at once, and on the way out it calls `SCHEDULER.line_finished`, which is how a repeating job knows its last run is over. Tests drive a `Scheduler(clock, threaded=False)` with `tick()`.

### Helper agents

`tools/agents.py` (user guide: [docs/agents.md](docs/agents.md)) holds the eight `agent_*` tools: argument checking and wording only. The work is done by the host installed with `set_agents_host`, which is `AgentTuiApp` (`agents_start`, `agents_ask`, `agents_tell`, `agents_wait`, `agents_list`, `agents_stop`, `agents_end`). A tool handler learns which session called it from `agentlib/session_context.py` (`current_session()`, set by `AgentSession.execute_line`). `agent_stop` does not remove a lane directly: `_kill_lane_at` moves the last lane into the freed slot, and a turn running in that last lane holds its old index, so the stopped agent is hidden at once and `_reap_stopped` removes it when both lanes are idle.

### Shells

`agentlib/shells.py` (user guide: [docs/shell.md](docs/shell.md)). Each session owns a `ShellSet`; `run_command` and `!` run in its current `Shell`, a `bash` (or `ssh -T host`) driven over pipes. A command is sent as one `eval '<quoted>' </dev/null` followed by a marker line on stdout and stderr; the stdout marker carries the exit code and `$PWD`. The `eval` is what keeps a syntax error or an unclosed quote from swallowing the marker. A local shell runs in its own process group so a timeout can send it SIGINT and keep it. The session's directory follows the current local shell (`AgentSession._set_session_cwd`), and because that can happen in the middle of a turn, tool code reads the directory through `turn_support.deps_session_cwd(deps)`, never `deps.session_cwd` directly. The session falls back to the plain one-shot runner when `shell_persistent` is off or when a host or test has replaced `run_command`.

### Browser toolset

`tools/web.py` (user guide: [docs/browser.md](docs/browser.md)). A script run inside the page (`_WALK_JS`) turns it into a list of text runs and numbered elements; the numbers are written onto the elements as a `data-agent-ref` attribute and never reused. Rendering, paging, `find` and the after-action diff are pure functions over that list (`render_view`, `diff_items`) and are tested without a browser. All Playwright calls run on one worker thread (`_on_browser_thread`), because Playwright's sync API is bound to the thread that started it and each TUI lane runs turns on its own. Settings reach the plugin through `agentlib/tools/browser_config.py`. A plugin tool marked `"repeatable": True` is exempt from the turn loop's duplicate-call guard. The test site is `evals/browser_site.py`.

## Prompts

Everything the model is told is built in `agentlib/prompts.py` (system message), `agentlib/llm/tool_schemas.py` (tool definitions and the recovery nudges) and `agentlib/tools/turn_support.py::tool_result_user_message` (tool results). The target includes ~1B local models, which shapes the rules:

- **Two built-in prompts, one per transport.** `NATIVE_SYSTEM_INSTRUCTIONS` (default) and `JSON_SYSTEM_INSTRUCTIONS` share the same behaviour rules; only the JSON one explains the `{"action": ...}` protocol. Native-mode text — prompt, nudges, follow-ups — must never show the JSON tool-call shape: small models copy any format they are shown. Tests enforce this.
- **Tools are described once.** Native mode sends schemas and the system prompt names no tools. JSON mode (and hosted backends) renders the same description + schema into a `Tools:` list. Only enabled tools appear; disabled tools are never mentioned.
- **Tool-specific guidance goes in that tool's description**, not the base prompt, so it is present only when the tool is.
- **Skill in use.** `system_prompt_with_skill` returns `{{default_prompt}}` + the skill's text; the placeholder is expanded per request, so one skill works in both modes. `/prompt` text is used as written (JSON mode appends the tool list), with the skill after it.
- **System message order:** prompt, tool list (JSON mode), skill in use, active skill, `Environment:` (date, OS, working directory, model), and in JSON mode a final "Respond with JSON only" line.
- **User turns are stored exactly as typed.** `normalize_transcript_messages` strips the `User request:` wrapper from transcripts saved by older versions.
- **Tool results are sent once.** A native tool call gets a `tool` role message holding only the output. A tool call written as JSON text gets a user message `Result of <tool>: …` plus one line on what to do next.
- **Harness nudges** (invalid reply, truncated JSON, …) are short, say what was wrong and what to do, and have native and JSON wordings.

### Context window and tool output

`AgentApp.context_window(profile)` is the one answer to "how big is the model's window": explicit settings first, then for local Ollama the Modelfile's `num_ctx`, then the model's own limit from `/api/show` capped at `AUTO_CONTEXT_TOKENS_CAP` (32,768). Its second value is the `num_ctx` sent on every Ollama call for that model — all three call paths send the same value, because a different `num_ctx` makes Ollama reload the model. Compaction and `tool_output_budget` (about a quarter of the window, in characters) both derive from it; `read_file` pages inside that budget. Tests stub `detect_ollama_model_context` so no test talks to a real Ollama.

### Tools that need a host: `ask_user`

`ask_user` blocks the turn until the user replies, so it needs a host that can ask. A host calls `session.set_ask_user(fn)` with `fn(question) -> reply`; while no hook is set the turn loop removes the tool from the enabled set, so the model is never offered it (one-shot CLI, piped stdin, plain embedding). The stdin REPL sets it when stdin is a terminal. The TUI sets it per lane: the worker thread posts the question to the lane's chat, the prompt is unlocked for that lane even though it is busy, and the next submitted line is delivered as the reply (`AgentTuiApp._ask_user_bridge`). `max_ask_user` caps questions per turn (0 = unlimited).

`task_list` is stateless: it validates and renders the list the model sends and returns it with the next step, so the checklist lives in the transcript.

### Web verification (opt-in)

`web_verification` (default `false`) turns on the router and its gates: a pre-turn router call (`agentlib/routing.py`), a review of a tool-free first answer (`routing_followups.py`), and holding answers until a search and page fetch succeed. It costs 2–3 extra model calls per turn. With it off, no router calls are made and a tool-free first answer is final; the system prompt alone tells the model to look up changing facts. In tests, `run_main(..., route_web=…)` or `web_verification=True` turns it on.

## Tools

### Core tools

- **Catalog:** `agentlib/tools/routing.py` — `CORE_TOOL_ENTRIES` (ids, labels, aliases) and `CORE_TOOL_DESCRIPTIONS` (what each tool does; no parameter syntax). Parameters live in the schemas in `agentlib/llm/tool_schemas.py`. A new core tool needs an entry in all three.
- **Implementation:** primarily `agentlib/tools/builtins.py` and related modules (e.g. web search helpers), dispatched through the tool execution path used from `run_agent_conversation_turn`.

The model can only call tools in the **effective tool allowlist** for that turn (core tools minus user-disabled tools plus routed plugin tools).

### `session_command`

- **Tool id:** `session_command` (Phase 1 native tool; schema in `agentlib/llm/tool_schemas.py`).
- **Validation / blocklist:** `agentlib/tools/session_control.py` (`validate_session_command`, `session_command_blocked_reason`).
- **Execution:** `AgentSession._execute_slash_command_line_for_tool` wraps `execute_line` in `sink_capture_scope` so REPL `sink_print_compat` text is merged into the tool transcript (`merge_command_transcript_output`).
- **Docs:** [docs/session-command.md](docs/session-command.md). User-facing automation notes: **`agent_knowledge.txt`**.

### Plugin toolsets

Plugin toolsets live in `tools/*.py` by default (or prefs `tools_dir` / legacy top-level `tools_dir`; see [Configuration & environment](docs/environment.md)).

Each plugin module exports:

```python
TOOLSET = {
  "name": "dev",
  "description": "...",
  "triggers": ["keyword", "regex:..."],   # optional
  "tools": [
    {
      "id": "run_pytest",
      "description": "...",
      "aliases": ("pytest", "run tests"),
      "handler": callable,
      # optional: "parameters_schema": {...}, "params": {...}, "returns": "...", "prompt_doc": "..."
      # "description": what the tool does and when to use it, in plain sentences.
      # "parameters_schema": a JSON Schema with real types and "required". Prefer it: both
      #   tool-call modes are generated from description + schema, as for core tools.
      # "params" ({name: text}) is the short form: every parameter becomes a string.
      # "prompt_doc" replaces the generated line in JSON mode only; the bundled toolsets
      #   no longer use it. Never put a JSON tool-call example in a description.
    }
  ],
}
```

Loading and routing:

- **`agentlib/tools/plugins.py`** — `load_plugin_toolsets(...)` imports modules from the tools directory and registers handlers.
- **`agentlib/tools/registry.py`** — `ToolRegistry` exposes `load_plugin_toolsets`, `plugin_toolsets`, and `effective_enabled_tools_for_turn`.
- **`agentlib/tools/routing.py`** — `route_active_toolsets_for_request(...)`, `effective_enabled_tools_for_turn(...)` (trigger-based subset vs fallback).

## REPL commands

The interactive loop is **`agentlib.repl.loop.run_interactive_repl_loop`**, which drives **`agentlib.session.AgentSession`** (`execute_line`, slash dispatch, context save/load hooks).

When adding or modifying commands:

- Register the command in **`agentlib/repl/command_registry.py`** (`ReplCommandSpec`) so **`/help`**, dispatch, and **Tab completion** stay in sync.
- Ensure they remain discoverable via `/help`
- Add or update tests (e.g. `tests/test_to_100.py`, `tests/test_repl_extensions.py`, `tests/test_repl_complete.py`, topic-specific files under `tests/`)
- For user-visible slash behavior, add or extend **`docs/`** (e.g. [while-repl.md](docs/while-repl.md), [extension-settings.md](docs/extension-settings.md), [settings-repl.md](docs/settings-repl.md), [help-repl.md](docs/help-repl.md), [environment.md](docs/environment.md))

### Multi-agent TUI (`agent_tui.py`)

- **Layout:** borderless lanes, bottom prompt, divider lines, **Ctrl+S** toggles the agent sidebar (hidden by default), header **idle/busy** dot + **tok/s** while generating (no footer).
- **Shortcuts** (`/send`, `/fork`, `/fork_background`, `/kill`) bypass the normal REPL runner and schedule host actions; transient feedback goes to **`_chat_logs`** (same transcript band as streamed slash output), not the thinking panel.
- **Tab completion** uses the same engine as the CLI (`repl_tab_complete_prompt` → `agentlib/repl/complete.py`); ambiguous matches list in the transcript.
- **Ctrl+C** on a non-empty prompt clears input; during a busy turn, **Ctrl+C** opens an interrupt modal (second **Ctrl+C** confirms cancel).
- **Parsing** shares **`agentlib/tui_parse`** with the CLI: **`parse_fork_command`**, **`parse_send_command`** (comma-split inside optional `"..."`, with **`'…'`** and **`\,`** escapes), **`format_fork_command_line`**, **`format_send_command_line`**.
- **`/clipboard paste`** returns **`prefill_prompt`** on **`SessionLineResult`**; **`agent_tui`** injects into **`#prompt`**, **`repl/loop`** prints the snippet once for stdin users.

### REPL tab completion

- **`agentlib/repl/command_registry.py`** — command specs, dispatch, `/help` text, and per-command **`complete`** callbacks.
- **`agentlib/repl/complete.py`** — shared candidate resolution and apply logic (CLI readline + TUI **`TextArea`**).
- **`agentlib/repl/ollama_models.py`** — startup probe of **`GET /api/tags`** for **`/set model`** / **`/show model`** completion (`AgentApp.repl_completion_ollama_models()`).

### Context I/O

Transcript load/save JSON helpers: **`agentlib/context/io.py`** (`load_context_messages`, `save_context_bundle`). Session methods delegate to these for `/context`, `/load_context`, `/save_context`, and post-turn auto-save when `session_save_path` is set.

### Embedding API (`agentlib.embedding`)

**`build_embedded_session()`** and **`fork_embedded_session()`** are exported from **`agentlib`**. Each lane in **`agent_tui.py`** and the shipped demo **`agent_embedded.py`** use this path. Pass **`emit=...`** to **`AgentSession.execute_line`** for streaming UI events. The thin **`agent.py`** CLI shim does not re-export embedding helpers — import **`agentlib`** directly.

## Evals (`python -m evals`)

`tests/` checks the code with the model mocked out. `evals/` checks what a real model does with the product: each case is a short task (a prompt or a few turns, some starting files, sometimes a fake offline web) and checks on the outcome (the answer, the files left behind, which tools were called).

```bash
uv run python -m evals                          # every case, model from ~/.agent.json
uv run python -m evals --model gemma4:12b-mlx   # another model (repeatable)
uv run python -m evals --case 'web_*' -n 3      # some cases, three runs each
uv run python -m evals --mode both              # native and JSON tool calls
uv run python -m evals --baseline evals/results/<file>.json   # what got worse since then
uv run python -m evals --list
```

- **Run it before and after** a change to prompts, tool descriptions, tool output, the turn loop or stream handling, on a large and a small model. Small models are not deterministic, so use `-n 3` or more and compare pass counts, not single runs.
- Each run is a fresh process with its own work directory and prefs, killed at the case's time limit. Results go to `evals/results/` (not committed).
- **Adding a case** (`evals/cases.py`): keep it under a minute, and make the right answer something the model cannot know from memory (an invented fact in a file, an invented event on the fake web). When a real failure is found and fixed, add the case that would have caught it, and confirm it fails on the old code.
- Web cases use `FakeWeb` (search results and pages defined in the case); no request leaves the machine.
- Every case also fails on an unanswered turn, a leaked chat-template token, or a raw tool call shown as the answer.

## Packaging / install

The project defines console script entry points in `pyproject.toml`:

- `agent = "agent:main"`
- `agent_tui = "agent_tui:main"` (needs the `tui` extra)

`agent.py` / `agent_tui.py` call `_bootstrap.ensure_runtime` first so they re-exec under the project venv when run from another directory; `_bootstrap` must not import `agentlib`.

So users can do:

```bash
uv tool install .
agent --help
```

## Making changes safely (checklist)

- Update or add tests
- Run `uv run pytest` (some TUI tests need `uv sync --extra tui`)
- Tests must not touch the real machine: `tests/conftest.py` replaces the OS clipboard backends with an in-memory fake, and `tests/harness.py::build_test_app` ignores `~/.agent.json`. Never delete `agentlib` modules from `sys.modules` inside a test (use a subprocess) — later tests would import second copies and monkeypatches would silently miss.
- Update docs:
  - `README.md` (user-facing)
  - `docs/` pages when behavior is user-visible (see `docs/index.md`)
  - `DEVELOPERS.md` (programmer-facing)
