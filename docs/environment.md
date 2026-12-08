---
title: Configuration and environment
description: Prefs JSON vs process environment; known AGENT_* variables read by this repo.
---

# Configuration and environment

Most behavior is controlled by **`~/.agent.json`** (or **`--config path.json`**), loaded into **`AgentSettings`** (`ollama`, `openai`, `agent`, `extensions` groups). See [Settings (`/set`)](settings-repl.md) for changing values in the REPL.

A setting in the `agent` group goes by its bare name in the REPL (`streaming`); the others carry their group (`ollama.host`). A name in the file that this version does not have is reported at startup and ignored.

---

## Environment variables used by core code

The main CLI does **not** read **`AGENT_BROWSER_ENGINE`** or **`BRAVE_SEARCH_API_KEY`** from the process environment. Configure the browser tools with the settings **`browser_engine`**, **`browser_headless`**, **`browser_executable`** and **`browser_profile_dir`** (see [Browser tools](browser.md)), and the Brave Search API key with **`brave_search_api_key`** when **`search_web_backend`** is **`brave`**.

No other **`AGENT_*`** names are read via `os.environ` in **`agentlib/`** for the main CLI today. The tools directory and your own skills directory are the settings **`tools_dir`** and **`skills_dir`**, not separate `AGENT_TOOLS_DIR` / `AGENT_SKILLS_DIR` env vars.

---

## MCP (Model Context Protocol)

Configure optional MCP servers **from the REPL** with **`/mcp`** (`help`, `list`, `status`, `add`, `remove`, `enable` / `disable`, `reload`). That updates in-memory prefs (**`mcp_enabled`**, **`mcp_servers`**); use **`/save`** to persist **`~/.agent.json`**.

MCP must be enabled (**`/mcp enable`**) before subprocesses start and tools are discovered. Adding a server only updates prefs; it does not enable MCP by itself.

**Per session:** when servers are connected, discovered MCP tools are **on by default** in each session (**`/mcp session off`** to opt out). Individual **`mcp_*`** ids can still be toggled with **`/tools`**. **`/fork`** copies the parent's allowlist and opt-out flag. See **[MCP (Model Context Protocol)](mcp.md)**.

You can also edit the `mcp_servers` list in the prefs file by hand.

### REPL resync behavior

After **`/mcp`** changes or **`/tools reload`**, MCP reconnect is **scheduled in the background** when MCP is enabled so the **`>`** prompt returns immediately. Watch for **`[mcp] Background reconnect complete…`** lines (**`stderr`** in the CLI, the transcript in **`agent_tui`**), or run **`/mcp status`** for tool counts and last connection errors.

Server entry shape (what **`/mcp add`** writes, plus optional fields you can add in JSON):

| Field | Meaning |
|-------|---------|
| **`name`** | Short id (`a-z`, digits, underscore). |
| **`transport`** | **`stdio`** or **`http`**. |
| **stdio:** **`command`**, **`args`**, optional **`cwd`**, **`env`**, optional **`stdio_framing`** (or alias **`framing`**). |
| **http:** **`url`**, optional **`headers`**. |

### stdio JSON-RPC framing

Two wire formats are supported for **stdio** transports:

| **`stdio_framing` value** | Use when |
|---------------------------|----------|
| **`content-length`** (default) | **`Content-Length:`** header + JSON body (common for **Node / `npx`** MCP servers and many TypeScript clients). |
| **`ndjson`** | One UTF-8 **JSON object per line** (newline-terminated). Required for servers built on the **Python MCP SDK** / **FastMCP** stdio transport. |

In the REPL, pass **`--framing ndjson`** on **`/mcp add stdio …`** to store **`stdio_framing`** in that server entry. If framing is wrong, the server may log JSON parse errors on **`Content-Length:`** lines and the client may time out on **`initialize`** until you fix it.

### Python subprocess tips

- Use the **project venv interpreter** in **`command`** (e.g. **`./.venv/bin/python3 -m mypackage.server`**) so imports such as **`mcp`** resolve; bare **`python`** on **`PATH`** is often system Python without those packages.
- The agent sets **`PYTHONUNBUFFERED=1`** for stdio children unless **`env`** in the server entry explicitly sets **`PYTHONUNBUFFERED`**, and inserts **`-u`** after **`python` / `python3` / `python3.x`** launchers when **`-u`** is not already present.

Examples:

```text
/mcp add stdio fs --cwd /tmp npx -y @modelcontextprotocol/server-filesystem /tmp
/mcp add stdio pyapi --cwd /path/to/proj --framing ndjson ./.venv/bin/python3 -m mymcp.server
/mcp add stdio desk --cwd /path/to/proj --framing ndjson /path/to/proj/.venv/bin/my-mcp-entrypoint
/mcp add http api https://example.com/mcp --header "Authorization=Bearer TOKEN"
/mcp enable
/mcp status
```

**`/tools reload`** also schedules MCP refresh together with plugin toolsets.

**HTTP** mode expects **JSON-RPC POST** request/response; streaming-only gateways may not work.

---

## Context manager

Automatic summarising of older messages is controlled by five settings:

| Setting | Default | Meaning |
|---|---|---|
| `auto_save` | off | Save the whole session after every turn and on quit; see [Saving and restoring a session](session-save.md). |
| `sandbox` | off | Start inside the macOS sandbox, as `--sandbox` does; takes effect at the next start. See [Sandbox](sandbox.md). |
| `sandbox_write_paths` | `[]` | Extra directories the sandbox lets the agent change |
| `context_manager` | on | Summarise older messages when the conversation nears the context window. |
| `context_tokens` | 0 | Context window size in tokens; 0 detects it from the model. |
| `context_trigger` | 0.75 | Fraction of the window at which summarising starts. |
| `context_target` | 0.55 | Fraction of the window to shrink to. |
| `context_keep_tail` | 12 | Recent messages never summarised. |

Change them with **`/set NAME VALUE`** and read them with **`/show NAME`**. Unless `context_tokens` is set, the window is detected per model: see [Result size and the context window](core-tools.md#result-size-and-the-context-window).

The agent does not read these from environment variables.

---

## CLI vs REPL

- **`--config`**, **`-enable-tool` / `-disable-tool`**, **`--model`**, **`--cloud-ai`**, etc. apply at process start; see `./agent.py --help`.
- REPL **`/save`** writes the prefs file for future runs (minimal vs full snapshot — [Extension settings](extension-settings.md)).

---

## See also

- [REPL help (`/help`)](help-repl.md)
- [README — Configuration](../README.md#configuration)
- [README — CLI options](../README.md#cli-options-summary)
