---
title: Memory extension (/memory)
description: An extension that keeps facts from one conversation to the next in a Markdown file, loads the file into the conversation, and saves new facts to it at chosen moments.
---

# Memory extension (`/memory`)

`/memory` keeps facts from one conversation to the next in a Markdown file that you name. The file is read into the conversation, and while it is started, new facts worth keeping are appended to it.

```text
/load extensions/memory.py
/memory start notes.md
```

## Commands

| Command | What it does |
|---|---|
| `/memory load FILE` | Puts the file's text into the conversation. Nothing is written to it. Any number of files can be loaded. |
| `/memory start FILE` | Loads the file and saves new facts to it from now on. One file is started at a time; starting another stops the first. The file is created when the first fact is saved. |
| `/memory stop` | Looks through what is left for facts, then stops saving. What was loaded stays in the conversation. |
| `/memory save` | Looks for facts to save now. |
| `/memory cleanup FILE [OUT]` | Has the model tidy the file: merge repeats, keep the later of two facts that disagree, drop what is not lasting. Written to `OUT` if given; otherwise in place, with the earlier version kept as `FILE.bak`. |
| `/memory` | Says what is loaded and where facts are being saved. |

## The file

Plain Markdown, one fact to a line, each with the date it was written:

```text
- 2026-12-20: Commit messages are one sentence ending with a period.
- 2026-12-20: Tests are run with `uv run pytest`.
```

You can edit it by hand. Headings and other lines are left alone; new facts go at the end.

## Reading

The model is not asked to look anything up. The file's text is put into the conversation by `load` and `start`, and put back at the front after the context is summarised to fit the window.

`/clear` ends all of it, as if the agent had just been started: what is left is looked through for facts first, and after that no file is loaded, none is started, and `memory_write` is gone. The extension stays loaded; `/memory start FILE` or `/memory load FILE` brings a file back.

A file longer than `memory.load_chars` is cut there, with a note that names the file so the model can read the rest with a file tool.

## Saving

Saving is not left to the model's judgment. While a file is started, the extension asks the model, in a request outside the conversation, which facts from the recent exchange will still be useful later, and appends them itself. Each one is shown as it is saved:

```text
Memory: saved 'Tests are run with `uv run pytest`.'
```

It asks at these moments and not on every turn:

- when the context is about to lose messages: it is being summarised, or you typed `/clear`;
- at `/memory stop` and `/quit`;
- once `memory.after_tool_calls` tool calls have gone by since the last look;
- when your message reads like something to keep ("remember", "from now on", "always", "never", "I prefer").

Only what was said after `/memory start` is looked through, and each stretch of conversation is looked through once. A fact the file already holds word for word is not written again.

The model can also save a fact itself with the `memory_write` tool. The tool exists only while a file is started. When the model has used it for a message, the extension does not ask about that message again.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `memory.after_tool_calls` | 8 | Look for facts once this many tool calls have gone by since the last look. 0: never for that reason. |
| `memory.load_chars` | 12000 | How much of a file is put into the conversation. 0: all of it. |

## Limits

- Each look is one more model call, made while you wait.
- What is saved is the model's choice of facts. Read the `Memory: saved` lines, and correct the file when one is wrong: a wrong fact is taken as true in later conversations.
- Closing the terminal without `/quit` skips the last look.
- `cleanup` is the model rewriting your file. It refuses a reply that holds no facts or more facts than the file had, and keeps a backup when it writes in place, but it can still merge two facts badly.
