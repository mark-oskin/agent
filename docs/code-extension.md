---
title: Code pipeline extension (/code)
description: Designer → coder → reviewer → tester pipeline loaded from extensions/code.py; TUI multi-lane vs single-lane.
---

# Code pipeline extension (`/code`)

Load with:

```text
/load extensions/code.py
```

Use an **absolute path** if your session cwd is not the repository root. In **agent_tui**, you can pin the pipeline to the **current lane only** with:

```text
/load extensions/code.py --single_lane
```

That skips post-load **`/fork_background`** helper lanes when the host exposes fork/delegate hooks; the pipeline uses `execute_line` on the current session.

---

## What it does

High-level flow (from the module docstring):

1. **Multi-lane (`agent_tui.py`):** When `python_fork_background_agent` and `python_delegate_line` are both set, the extension can fork background lanes (designer, coder, reviewer, tester) and delegate steps — unless **`--single_lane`** was used on `/load`.

2. **Single-lane (plain `agent` REPL or TUI with `--single_lane`):** The whole pipeline runs on the **current** conversation via `execute_line` (no `/fork` for pipeline steps).

3. **Step prompts** are self-contained and short: the role's instructions, the working directory, a git snapshot, the task, and how to finish. They work the same in native and JSON tool-call modes.

4. **Verdict:** every step's reply ends with two lines that the orchestrator reads:

   ```text
   VERDICT: PASS or FAIL
   SUMMARY: a few lines on what was done or found
   ```

   Parsing is forgiving (case, bold markers, a missing `SUMMARY:` label). A reply with no verdict gets one short follow-up asking for it.

5. **Limits:** 3 test cycles (`code_test_max`), 3 review rounds per cycle (`design_review_max`), 2 tries per step (`inner_round_max`). Override with `/set extensions code_pipeline set <key> <value>` then `/set save`.

6. **Git snapshot:** each step gets `git status -sb` and `git diff --stat` from `session_cwd` when it is a git repository. Roles read the diff itself with their tools.

7. **No tests:** when the project has no tests and the tester could not check the change another way, the tester passes with `WARNING: no tests were run`, and the final report says the change is unverified.

---

## `/code` usage

Leading flags (any combination, before the description):

| Flag | Effect |
|------|--------|
| `--skip_design` | Work directly from the request; after a **tester** failure the designer writes a plan from the test output. |
| `--skip_review` | Skip the reviewer step. |
| `--skip_test` | Skip the tester step. |

Example:

```text
/code --skip_design --skip_test implement logging in server.py
```

The request keeps its line breaks, so multi-line descriptions and pasted code reach the roles intact.

Only **one** pipeline run at a time; a second `/code` while busy returns a short “already running” message.

---

## Load documentation in the REPL

This file implements **`describe_repl_load_options()`** for `/load extensions/code.py --help` (or `/load info extensions/code.py`). Summary of load flags:

- **`--single_lane`** — When the host exposes fork/delegate hooks, run the `/code` pipeline on the current session only (no `/fork_background` helper lanes). Ignored if the host is already single-lane.

---

## See also

- [Extension settings (`/set extensions`)](extension-settings.md) — persist `code_pipeline` and other `extensions.*` keys
- [Settings (`/set`, `/settings`)](settings-repl.md) — broader prefs (`save`, `tools`, …)
- [REPL extensions](repl-extensions.md)
- [README — Multi-agent Textual UI](../README.md) (section **Multi-agent Textual UI**)
