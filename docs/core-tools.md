---
title: Core tools
description: Built-in tool ids always available to the model; disable per session via settings or CLI flags.
---

# Core tools

**Core** tools are defined in code (not loaded from `tools/`). They can be **disabled** for a session; blocked calls return an error string to the model.

**Discover:** `./agent.py --list-tools` (or `agent --list-tools`) prints ids and on/off state. In the REPL, `/tools` also lists **plugin** toolsets.

**Aliases:** Natural phrases map to ids (for example “web search” → `search_web`). The authoritative alias table lives in `agentlib/tools/routing.py` as `CORE_TOOL_ENTRIES`.

---

## Tool table

| ID | Role |
|----|------|
| `search_web` | Web search (DuckDuckGo HTML); optional `max_results` (1–30). With `fetch_top_n` (1–10) the result also includes the text of the top result pages, cut to the parts that match the query. |
| `fetch_page` | HTTP GET one or more URLs (`url` and/or `urls`) and return the page text. Optional `find` says what you are looking for; when omitted, the user's question is used. Optional `part` reads one long page in order, a part at a time. See [Web page text](#web-page-text). |
| `run_command` | Run a shell command (`command`, optional `timeout` in seconds: default 60, max 600). The result ends with `Exit code: N`. The shell stays open between commands; see [Shell sessions](shell.md). |
| `use_git` | Vetted git operations (`op`, paths, message, remote, branch, …). |
| `write_file` | Write or overwrite a file (`path`, `content`). Parent folders are created; empty content is allowed. |
| `read_file` | Read a text file (`path`, optional `offset`, `limit`). A file that fits is returned exactly as stored. A long file comes back in parts (as much as fits in one result: up to 5000 lines, fewer if the model's context is small) ending with a note such as `[Showing lines 1-2200 of 6500. To read more, call read_file with offset=2201.]`. A negative `offset` counts from the end (`-20` = last 20 lines). |
| `edit_file` | Replace an exact piece of text (`path`, `old_text`, `new_text`, optional `replace_all`). No regular expressions. Refuses, leaving the file unchanged, when `old_text` is missing or matches more than one place. The recommended way for the model to edit code. |
| `grep` | Regex search over a file or directory (`pattern`, optional `path`, `glob_pattern`, `max_matches`, `max_files`, `ignore_case`). |
| `find_files` | Find files by name under a folder (`pattern`, optional `path`, `max_results`). `*.py` matches file names anywhere below; a pattern with a `/` matches the relative path (`src/**/*.md`); a bare word means "name contains". Skips the same folders as `grep` (`.git`, `node_modules`, virtual environments, …). |
| `list_directory` | List a directory (`path`): one entry per line, folders first with a trailing `/`, files with their size. |
| `download_file` | Download a URL to a path (`url`, `path`). |
| `replace_text` | Regex replace in a file (`path`, `pattern`, `replacement`, optional `replace_all`). For pattern-based changes; ordinary edits should use `edit_file`. |
| `call_python` | Run Python in-process (`code`, optional `globals`); output includes prints and a JSON summary of assigned locals. Does **not** define `ai` / `session` — use `session_command` for slash lines. |
| `task_list` | A checklist for multi-step work (`tasks`: list of `{task, status}` with status `pending`, `in_progress` or `done`). The model sends the whole list each time; the rendered checklist is shown to you and returned to the model with the next step. Keeps no state. |
| `ask_user` | Ask you a question mid-task and wait for your reply (`question`). Only offered where someone can answer: the interactive REPL and the TUI. One-shot runs, piped input and embedded sessions never offer it. `max_ask_user` limits questions per request (default `0` = no limit). |
| `session_command` | Run one REPL slash command (`command`); returns captured command output. See **[session-command.md](session-command.md)**. |

---

## Parameter details

What the model is told about each core tool comes from two places: the description in `CORE_TOOL_DESCRIPTIONS` (`agentlib/tools/routing.py`) and the parameter schema in `agentlib/llm/tool_schemas.py`. In native tool-calling mode they are sent as the function definition; in `json` mode the same two are rendered into the tool list in the system prompt. **`/tools describe NAME`** prints both. If behavior differs from a summary here, treat those as the source of truth.

**See also:** [session_command](session-command.md), [Plugin toolsets](plugin-toolsets.md), [REPL session & context](repl-session.md), [Settings (`/set`)](settings-repl.md), [README § Tools](../README.md#tools).

## Result size and the context window

One tool result is capped at about a quarter of the model's context window (and never above `ollama.tool_output_max` characters). `read_file` pages within that budget; other tools are cut with a note saying how much was left out.

For local Ollama models the agent reads the model's context limit from Ollama and sends `num_ctx` on every request, so the window the agent budgets for is the window the model really has. Without a setting (`ollama_context_tokens` at 0) it asks for the model's whole limit. A large window uses more memory and makes long prompts slower; to ask for less set `ollama_context_tokens` (for example `/set ollama_context_tokens 32768`). A `num_ctx` in the Modelfile or in the primary request options is respected as is. A size larger than the model has is held to the model's limit, with a warning, because asking for more gains nothing and makes the agent summarise too late.

## Web page text

`fetch_page` and `search_web` with `fetch_top_n` turn each page into plain text with its structure kept: headings, paragraphs, list items and table rows each get their own line, and menus, footers and scripts are dropped.

- **Size.** The result is sized to the model's context window (the same budget as other tool results, `ollama.tool_output_max` at most). Several pages in one call share it.
- **Long pages.** A page that does not fit is cut to its opening plus the parts that match what is being looked for: `find` for `fetch_page`, the query for `search_web`. Omitted text is marked `[...]`, and the result ends with a note saying how much of the page is shown and how to see other parts. Room left in the result is filled with the text that follows the matching parts.
- **Reading a page in order.** The note on a cut page says how many parts the page has. `fetch_page` with the same `url` and `part` set to 1, 2, 3 and so on returns them one after another, each as large as a result may be. A page is kept for two minutes after it is fetched, and no longer than the request that fetched it, so reading it in parts or with another `find` does not download it again.
- **Sized for the model.** How much of a page one result may hold follows the context window of the model the session is using.
- **Pages with no text.** Some pages draw their content with JavaScript, which these tools do not run. The result then says the page has almost no readable text and that another source is needed.
- Every web result ends with a reminder to state only what the pages say.

