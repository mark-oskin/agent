---
title: Code pipeline extension (/code)
description: /code makes a code change with one agent, then runs the project tests and sends failures back until they pass.
---

# Code extension (`/code`)

`/code` asks the agent to make a code change, then **runs the project's tests itself** and sends any failures back to the agent until they pass. One agent does the work in the current conversation; the extension, not the model, decides whether the tests passed.

Load with:

```text
/load extensions/code.py
```

Use an **absolute path** if your session cwd is not the repository root. It works the same in the plain REPL and in each `agent_tui` lane.

---

## What it does

```text
/code <description of the change>
```

1. The agent makes the change with its tools, adding or updating tests.
2. The extension runs the test command in the session working directory (`/cd`).
3. If the tests fail, their output goes back to the agent to fix, and the tests run again: up to `fix_attempts_max` times (default 3).
4. The final report says one of:
   - **`Done: tests pass`**: the test command exited 0.
   - **`WARNING: unverified`**: no test command was found, the tests found nothing to run, or `--no_test` was used.
   - **`FAILED`**: tests still fail after the last fix attempt (the last output is shown).

Two guards for small models, both in git work trees only:

- If the agent replies without changing any file, it is asked once to make the change; if still nothing changes, `/code` stops.
- If the agent deletes an existing test file, that counts as a failure and the agent is told to restore it.

The request keeps its line breaks, so multi-line descriptions and pasted code reach the agent intact.

---

## Flags

Before the description, in any order:

| Flag | Effect |
|------|--------|
| `--plan` | Add a planning turn first (the agent lists steps without changing files), for larger changes. |
| `--test "<command>"` | Use this test command for this run. |
| `--no_test` | Do not run tests; the result is reported as unverified. |

```text
/code --test "pytest -q tests/unit" add retry with backoff to fetch()
```

---

## How the test command is chosen

First match wins:

1. `--test "<command>"`
2. The `test_command` setting
3. Detection from the project files:

   | Found | Command |
   |-------|---------|
   | `test_*.py` or `*_test.py` files | `uv run pytest -q` when `uv.lock` exists, otherwise `python3 -m pytest -q` |
   | `package.json` with a real `test` script | `npm test` |
   | `Cargo.toml` | `cargo test` |
   | `go.mod` | `go test ./...` |
   | `Makefile` with a `test:` target | `make test` |

4. Asking the agent for the command (it may answer `NONE`).

---

## Settings

```text
/set extensions code_pipeline set <key> <value>
/set save
```

| Key | Default | Meaning |
|-----|---------|---------|
| `fix_attempts_max` | 3 | Times test failures are sent back to the agent. |
| `test_command` | (empty) | Test command for every run; empty means detect. |
| `test_timeout` | 300 | Seconds allowed for one test run. |
| `test_output_max` | 4000 | Characters of test output shown to the agent (the end is kept). |
| `user_ask_max_len` | 8000 | Longest request accepted. |

One `/code` runs at a time per session.

---

## See also

- [Extension settings (`/set extensions`)](extension-settings.md) — persist `code_pipeline` and other `extensions.*` keys
- [Settings (`/set`, `/settings`)](settings-repl.md) — broader prefs (`save`, `tools`, …)
- [REPL extensions](repl-extensions.md)
- [README — Multi-agent Textual UI](../README.md) (section **Multi-agent Textual UI**)
