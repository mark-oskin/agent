---
title: Settings in the REPL (/set, /show, /reset)
description: One grammar for every setting, plus /save, /lock, /tools and /prompt.
---

# Settings

Three rules cover every settings command.

1. **A setting is a name with a value.** `/set NAME VALUE` changes it, `/show NAME` prints it, `/reset NAME` puts it back to its default.
2. **A collection of named things is a noun command with the verb second:** `/tools enable web`, `/skill use concise`, `/mcp add …`.
3. **An action is its own command:** `/save`, `/lock`.

Every setting has one name and every command one spelling. Changes last for the current run of the agent until you **`/save`** them to the prefs file (`~/.agent.json`, or the file given with `--config`).

The model can run these commands itself through the **`session_command`** tool: see [session_command](session-command.md).

---

## `/set`, `/show`, `/reset`

| Command | What it does |
|---|---|
| **`/set NAME VALUE`** | Change a setting. Switches take **`on`** or **`off`**. |
| **`/show`** | The settings that differ from their defaults. |
| **`/show all`** | Every setting with its value and a one-line description. |
| **`/show NAME`** | One setting, or a whole group (`/show ollama`, `/show options`, `/show code_pipeline`). |
| **`/reset NAME`** | Put a setting back to its default. |
| **`/set help`** | This summary, in the REPL. |

**Tab** completes setting names, and the values of switches and fixed-choice settings.

```text
/set model qwen3:8b
/set streaming off
/set thinking high
/set max_agent_steps 20
/show thinking
/reset max_agent_steps
/save
```

### Names

| Form | Belongs to | Examples |
|---|---|---|
| `name` | The agent itself | `streaming`, `thinking`, `max_agent_steps`, `web_verification` |
| `ollama.name`, `openai.name` | A model backend | `ollama.host`, `openai.api_key` |
| `options.name` | Generation options sent with each request | `options.temperature`, `options.num_ctx` |
| `ID.name` | A loaded extension | `code_pipeline.fix_attempts_max` |

`/show all` is the full list. The ones used most:

| Setting | Values | Meaning |
|---|---|---|
| **`model`** | `NAME`, `omlx [MODEL]`, `ollama [NAME]`, or `hosted URL MODEL [API_KEY]` | The model that answers. A bare `NAME` is a model on the server in use (Ollama at first). `omlx` is the omlx server on this computer; see [omlx](omlx.md). `hosted` is any OpenAI-compatible server or API. |
| **`reviewer`** | `off`, `on`, `NAME`, or `hosted URL MODEL [API_KEY]` | The second-opinion model. |
| **`thinking`** | `off`, `on`, `low`, `medium`, `high` | Ask the model to reason before answering. |
| **`show_thinking`** | `on`, `off` | Show that reasoning. Separate from `thinking`: the model can think without you seeing it. |
| **`thinking_panel`** | `auto`, `always` | In `agent_tui`, when the reasoning panel is open. `auto`: only while the model reasons. `always`: it stays open, keeps the last reasoning after the answer, and is emptied by your next message. **Ctrl+T** in `agent_tui` switches between shown (`thinking_panel always`, `show_thinking on`) and hidden (`auto`, `off`). |
| **`streaming`** | `on`, `off` | Show reply text while the model writes it; off shows only the finished answer. |
| **`verbose`** | `0` to `3` | Diagnostic output level. |
| **`tool_call_mode`** | `native`, `json` | How tools are called: the Ollama tools API, or JSON in the reply. |
| **`hosted_api`** | `chat`, `responses` | How an OpenAI-compatible server is called. `chat`: the whole conversation is sent on every model call. `responses`: the server keeps the conversation and only what is new is sent; see [omlx](omlx.md#keeping-the-conversation-on-the-server). |
| **`return_reasoning`** | `on`, `off` | Send the model its own reasoning from the earlier steps of the request it is working on, so each step after a tool call starts from the plan the model had made and not from nothing. Reasoning from before your last message is never sent. It counts towards the context window while it is sent. Applies to `hosted_api chat` and to Ollama; with `responses` the server keeps the conversation and decides for itself. |
| **`web_verification`** | `on`, `off` | Check before each answer whether it needs the web, and hold it until a page has been read. Costs 2–3 extra model calls per request. |
| **`skill`** | a skill name, `off` | The skill sessions start with: see [Skills](skills.md). |
| **`max_agent_steps`** | number | Most model calls in one request (default 60). At the limit the model is asked for a report of what it did and what is left, and "continue" carries on from there. |
| **`max_ask_user`** | number | Most questions the model may ask you per request (`0`: no limit). To stop questions entirely: `/tools disable ask_user`. |
| **`context_manager`** | `on`, `off` | Summarise older messages when the conversation nears the context window. Tuned by `context_tokens`, `context_trigger`, `context_target`, `context_keep_tail`. |
| **`search_web_backend`** | `ddg`, `searxng`, `brave` | The web search engine. |
| **`options.NAME`** | number, `true`/`false`, text | One generation option, for example `/set options.temperature 0.2`. `/reset options` clears them all. |

**When reasoning goes in circles.** A model can get stuck restating the same few points in its reasoning and never reach an answer; a 35B model was seen doing this for four minutes on a one-page task. The agent watches for it with every model, on hosted servers and on Ollama: when most of the recent sentences of the reasoning have each been written at least twice before, it stops the generation and shows `Stopped the model: its reasoning was going in circles.` It then asks the same step again with reasoning still on, adding a note for that one call that the last attempt went in circles and that it should act on the most direct reading. If that attempt circles too, the step is asked one last time with reasoning off; after that the step fails with an error. The note is not kept in the conversation, and later steps reason as usual.


Some values in the prefs file are owned by another command, so `/set` points you there instead of offering a second way to change them: MCP servers and the MCP switch belong to **`/mcp`**.

---

## `/save` and `/lock`

| Command | What it does |
|---|---|
| **`/save`** | Write the settings that differ from the defaults to the prefs file. |
| **`/save full`** | Write every setting, for diffing or hand editing. |
| **`/lock`** | Freeze settings, tools, prompts and MCP servers for the rest of this session. Read-only commands still work. There is no unlock; start a new session. Forked sessions inherit the lock. |

---

## `/tools`

| Command | What it does |
|---|---|
| **`/tools`** | List the tools and plugin toolsets, with on/off for each. |
| **`/tools enable NAME`** | Turn a tool or toolset on (`/tools enable browser`, `/tools enable web search`). |
| **`/tools disable NAME`** | Turn one off. |
| **`/tools describe NAME`** | What a tool does and the arguments it takes. |
| **`/tools reload`** | Load the plugin toolsets again, after adding or editing a file. |

See [Core tools](core-tools.md) and [Plugin toolsets](plugin-toolsets.md).

---

## `/prompt`

| Command | What it does |
|---|---|
| **`/prompt show`** | The system prompt in effect. |
| **`/prompt set TEXT`** | Replace it with `TEXT`. |
| **`/prompt file PATH`** | Replace it with the contents of a file. |
| **`/prompt save PATH`** | Write the prompt in effect to a file. |
| **`/prompt pin`** | Freeze the prompt in effect as this session's prompt. |
| **`/prompt reset`** | Back to the built-in prompt. |

In your own prompt text, `{{default_prompt}}` expands to the built-in prompt for the tool-call mode in use. The skill in use is added after the prompt: see [Skills](skills.md).

---

## The prefs file

`/save` writes JSON with one object per group:

```json
{
  "version": 4,
  "agent": { "thinking": "high", "max_agent_steps": 20 },
  "ollama": { "host": "http://localhost:11434", "model": "qwen3:8b" },
  "extensions": { "code_pipeline": { "fix_attempts_max": 5 } }
}
```

A bare setting name lives under `agent`; `ollama.host` lives under `ollama`; an extension's settings live under `extensions`, keyed by its id. A name the agent does not have is reported at startup and ignored, so a typo or a renamed setting does not fail silently.

---

## See also

- [REPL help (`/help`)](help-repl.md)
- [Configuration & environment](environment.md)
- [Extension settings](extension-settings.md)
- [Skills](skills.md) (`/skill`)
- [MCP](mcp.md) (`/mcp`)
- [session_command](session-command.md) · [Core tools](core-tools.md) · [Plugin toolsets](plugin-toolsets.md)
- Implementation: `agentlib/settings.py` (the settings and their descriptions) and `agentlib/settings_commands.py` (the commands)
