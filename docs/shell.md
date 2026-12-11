---
title: Shell sessions
description: Commands run in a shell that stays open, so cd and variables last between turns, on this computer or over ssh.
---

# Shell sessions

Commands run in a shell that stays open for the whole session. A `cd`, an `export`, or an activated virtualenv is still in effect for the next command, whether the next command comes in the same turn or ten turns later.

```text
> open a shell and go to services/billing
> list the files
> run the tests
```

The model does this with the same `run_command` tool as before; there is nothing to enable. Commands you type yourself with `! COMMAND` go to the same shell, so you and the model see the same directory and variables.

---

## What stays, and what follows

- **Directory, variables, functions, an activated virtualenv** stay until the shell ends.
- **File tools follow the shell.** After `cd src`, a relative path in `read_file`, `edit_file` or `grep` is looked up in `src`.
- **`/cd DIR`** still works and moves the shell too. It is the direct way to set the directory without asking the model.
- **Background jobs** (`npm run dev &`) return at once and keep running. Their later output shows up with the next command.

Each result ends with the exit code, as before. When a command changed the directory, the result adds a line such as `Now in /path/to/src`.

### Limits

- **No terminal.** A program that asks for input (a password, an editor, a `[y/N]` question) gets none and fails at once; it does not hang. Pass `-y` or the equivalent.
- **A timeout stops the command, not the shell.** The default is 60 seconds and `timeout` raises it to at most 600. If a command ignores the interrupt, the shell is closed and the result says that the state from before is gone.
- **`exit` ends the shell.** The next command starts a new one in the session's directory.
- The shell is `bash` started without your profile files, with the environment the agent was started in.

---

## Another computer, over ssh

Tell the model to connect, or do it yourself:

```text
> ssh to deploy@staging and check how much disk is free
```

```text
/shell ssh deploy@staging
```

When the model runs a bare `ssh HOST` (no command after the host), a shell is opened on that host and becomes the current one. Commands then run there, with `cd` and variables lasting as they do locally, until `exit`.

- **Keys or a password.** A key in your ssh agent or `~/.ssh/config` needs nothing more. For a password login, give the model the password in your request ("ssh to me@host, password ...") and it passes it along with the login; yourself, use `/shell ssh --password PW me@host`. Either way the connection is made once and stays open. The password is kept in memory for `/shell restart` and is not written to the shell's part of a session file, but what you typed is part of the conversation, so it is in the conversation history and in your input history like anything else you type. A login that asks for more than a password (a second factor) is not supported.
- **A new host is accepted.** A host you have never connected to has its key recorded in `~/.ssh/known_hosts`, as if you had answered yes. A host whose key has changed is still refused.
- **You can see where the shell is.** While it is on another computer, `agent_tui` shows `shell on HOST` in the top bar and the plain REPL prompt becomes `[HOST] > `.
- **File tools stay on this computer.** `read_file`, `edit_file` and the others do not reach the host. While the shell is remote, a file tool that fails says so and points at `run_command`, and one that writes says the change was made on this computer. Every result from a remote shell says so, and the model is told to use shell commands (`cat`, `sed`) for files there.
- **`/cd DIR`** changes the directory on the host while a remote shell is current.
- **A timeout closes the connection.** A command cannot be interrupted over the link, so the shell is dropped and commands run on this computer again. The command may still be running on the host.
- `ssh HOST COMMAND` (with something to run) is an ordinary one-off command and opens nothing. Asking only for a shell (`ssh HOST -t bash`) counts as a login.

Every result from a remote shell names the host it ran on.

---

## More than one shell

A session has a current shell and can hold others by name, up to eight.

| Command | What it does |
|---|---|
| `/shell` | List the open shells; `*` marks the current one. |
| `/shell ssh [NAME=]HOST` | Open a shell on another computer and make it current. ssh options may come first: `/shell ssh -p 2222 me@host`. For a password login: `/shell ssh --password PW me@host`. |
| `/shell new NAME` | Open another shell on this computer and make it current. |
| `/shell use NAME` | Make an open shell the current one. `local` is the main shell on this computer. |
| `/shell close [NAME]` | Close a shell (default: the current one). |
| `/shell restart` | Close the current shell and start it clean. |

The model switches shells the same way you do, by running `/shell use NAME` through `session_command`. Only the current shell moves the session's directory.

In `agent_tui`, each lane has its own shells. A `/fork` starts with a fresh shell in the parent's directory; it does not share the parent's variables.

---

## Turning it off

```text
/set shell_persistent off
```

Each command then runs in a new shell of its own, as it did before: `cd` and variables do not carry over, and `/cd` is the only way to change the directory.

## See also

- [Core tools](core-tools.md) (`run_command`)
- [REPL session & context](repl-session.md) (`/cd`)
- [Browser tools](browser.md), the other tool that stays open between turns
