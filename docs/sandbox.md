---
title: Sandbox
description: Limit what the agent can change to the project directory, on macOS.
---

# Sandbox

A model can make a bad mistake: `rm -rf *` in the wrong place, a `>` that overwrites a dotfile, a script that "cleans up" your home directory. With the sandbox on, macOS itself refuses those.

```text
cd ~/code/myproject
agent --sandbox
agent_tui.py --sandbox
```

macOS only. It uses `sandbox-exec`, which is part of the system; there is nothing to install.

## What it does

The program starts itself again under rules the kernel enforces on it and on everything it starts: shell commands, `python -c`, scripts, the browser, helper agents.

| | |
| --- | --- |
| Change, create or delete files in the directory you started in, and its subdirectories | allowed |
| The same in temporary directories (`/tmp`, `$TMPDIR`) | allowed |
| The same anywhere else: your home directory, other projects, `~/.ssh`, system files | refused |
| Read files anywhere | allowed |
| Network: `ssh`, `curl`, web search, the browser, Ollama | allowed |
| AppleScript messages to other applications | refused |

When a command is refused it fails with "Operation not permitted", and the agent adds a line telling the model why, so it works inside the project instead of trying again.

The agent's own files stay writable: the settings file, `~/.agent_sessions`, its command history, and `~/.ssh/known_hosts` so ssh can record a new host. So do the caches that tools write to (`~/Library/Caches`, `~/.cache`, `~/.npm`).

## Turning it on

- `--sandbox` for one run.
- `/set sandbox on` to start that way every time. It takes effect at the next start; `--no-sandbox` overrides it for one run.
- `--sandbox-allow DIR` (repeatable), or the `sandbox_write_paths` setting, adds a directory the agent may change.

The REPL says "Sandbox: on" when it starts, and the TUI shows `sandbox` in the top bar.

Starting in your home directory, or above it, is refused: everything you own would be inside the project, and the sandbox would protect nothing.

## What it does not do

- **It does not protect the project itself.** Inside the directory the agent can delete anything. Keep the project in git, or work on a copy.
- **It does not hide anything.** Every file you can read, the agent can read, and the network is open, so this is not a defence against a model that hostile text has steered into sending your files somewhere.
- **It does not reach other computers.** Commands in a shell that is connected over ssh run on that computer, with whatever your account may do there.
- **It is not a wall against deliberate escape.** A program started through the system rather than by the agent (`open -a ...`) runs outside it. The sandbox is for mistakes.
- **Tools that install outside the project fail.** `brew install`, `pip install --user`, and a tool that keeps its files somewhere unusual need `--sandbox-allow` for that directory, or should be run by you.
