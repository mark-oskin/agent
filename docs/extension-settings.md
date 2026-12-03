---
title: Extension settings
description: Settings that extensions add, used with the same /set, /show and /reset as every other setting.
---

# Extension settings

A loaded extension can add its own settings. They work exactly like the built-in ones; the only difference is the name, which starts with the extension's id:

```text
/show code_pipeline
/set code_pipeline.fix_attempts_max 5
/reset code_pipeline.fix_attempts_max
/save
```

| Command | What it does |
|---|---|
| **`/show ID`** | All of one extension's settings, with descriptions. |
| **`/show ID.NAME`** | One setting. |
| **`/set ID.NAME VALUE`** | Change it. The name and the type of the value are checked against what the extension declared. |
| **`/reset ID.NAME`** | Back to the extension's default. |

`/show all` and Tab completion include the settings of every loaded extension. `/save` stores the ones you changed under `extensions.ID` in the prefs file, and they are read back the next time the extension is loaded.

An extension has to be loaded (**`/load`**) before its settings are checked. For an extension that is not loaded, `/set ID.NAME VALUE` works only if the prefs file already has settings for that id, and the value's type is guessed (`on`/`off`, a number, or text).

---

## Example: code pipeline

`extensions/code.py` declares these under the id **`code_pipeline`**:

| Setting | Default | Meaning |
|---|---|---|
| `code_pipeline.fix_attempts_max` | 3 | Times test failures are sent back to the agent before giving up. |
| `code_pipeline.test_command` | (empty) | Shell command that runs the tests; empty means detect it. |
| `code_pipeline.test_timeout` | 300 | Seconds allowed for one run of the test command. |
| `code_pipeline.test_output_max` | 4000 | Characters of test output shown to the agent. |
| `code_pipeline.user_ask_max_len` | 8000 | Longest request text passed to the agent, in characters. |

Details of the pipeline: [Code pipeline extension](code-extension.md).

---

## Declaring settings in your own extension

In `register_repl`, pass the defaults (each value's type becomes the setting's type) and optional one-line descriptions:

```python
_DEFAULTS = {"retries": 3, "endpoint": "", "strict": False}

def register_repl(session, registry):
    registry.register_command("mine", _cmd_mine)
    registry.register_settings(
        "my_ext",
        _DEFAULTS,
        help={"retries": "Times to retry a failed call."},
    )

def _cmd_mine(session, rest):
    cfg = session.settings.extension_values("my_ext")   # defaults + the user's changes
    ...
```

The id may not be `ollama`, `openai`, `agent`, `options`, `extensions`, `model`, `reviewer` or `verbose`.

An extension's commands share one namespace with the built-in ones: `register_command` refuses a name that a built-in command already has (`/save`, `/tools`, …).

---

## See also

- [Settings (`/set`, `/show`)](settings-repl.md)
- [REPL extensions](repl-extensions.md) (writing and loading extensions)
- [Code pipeline extension](code-extension.md)
- [Configuration & environment](environment.md)
