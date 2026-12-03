---
title: Skills (/skill)
description: Named sets of instructions for a kind of work; use one for a session or for a single request.
---

# Skills

A skill is a named set of instructions for one kind of work: `git`, `python_testing`, `code_review`, `concise`. It is a small JSON file with a description and a prompt, and its prompt is added after the system prompt while the skill is in use.

There are two ways to use one:

- **For the session.** `/skill use NAME` keeps a skill on for every request until you change it. The skill a new session starts with is the `skill` setting (default `coding`).
- **For one request.** `/skill run NAME REQUEST` answers a single request with a skill. If the skill has a workflow, the model first plans a few steps and then carries them out one at a time.

Skills replace the earlier prompt templates: a template is a skill with nothing but a description and a prompt.

---

## Commands

| Command | What it does |
|---|---|
| **`/skill`** or **`/skill list`** | The skills, marking the one in use. `[workflow]` marks skills that plan steps when run. |
| **`/skill show [NAME]`** | One skill: description, triggers, prompt and file. Without a name, the one in use. |
| **`/skill use NAME`** | Use a skill for the rest of this session. |
| **`/skill off`** | Use no skill in this session. |
| **`/skill run NAME REQUEST`** | Answer one request with a skill, running its workflow if it has one. |
| **`/skill auto REQUEST`** | The same, with the model choosing the skill from the descriptions. |
| **`/skill reload`** | Read the skill files again, after adding or editing one. |

```text
/skill use concise
/skill run git commit the README change with a clear message
/skill auto write tests for utils/dates.py
/set skill teacher
/save
```

**Tab** completes the verbs and the skill names.

### The `skill` setting

`/set skill NAME` chooses the skill that sessions start with, and `/set skill off` starts them with none. Like any setting it applies to every lane and is kept by `/save`. `/skill use` and `/skill off` change only the current session, and a session that has chosen for itself keeps its choice when the setting changes.

On the command line, `--skill NAME` (or `--skill off`) does the same for one run.

### What a skill in use changes

Only the prompt. `/skill use` does not run the workflow and does not narrow the tools, so an ordinary message stays an ordinary single request. The workflow and the skill's `tools` list apply to `/skill run` and `/skill auto` (and to a trigger match, below).

A skill is added to whatever system prompt is in effect, including one you set with `/prompt set`. `/prompt show` prints the result. `/prompt pin` freezes that text and turns the session's skill off, so it is not added twice.

### Matching by trigger

With `/set skill_auto_match_triggers on`, an ordinary message that contains one of a skill's trigger phrases gets that skill's prompt and tool list for that request (no workflow). The longest matching phrase wins. It is off by default, and a skill without triggers is never matched.

### The model and skills

Through [`session_command`](session-command.md) the model can run `/skill list`, `/skill show` and `/skill use`. It cannot run `/skill run` or `/skill auto`, which start work of their own.

---

## Shipped skills

| Kind | Skills |
|---|---|
| Ways of working | `coding` (the default), `concise`, `brainstorm`, `code_review`, `debugging`, `refactor`, `performance`, `security_audit`, `data_analysis`, `devops`, `product`, `write`, `teacher` |
| Subject areas, with a workflow | `python`, `python_testing`, `python_packaging`, `rust`, `c_cpp`, `apple_ios`, `shell_scripting`, `sql_databases`, `docker`, `git`, `api_openapi`, `documentation`, `research`, `grounded_cli` |

`/skill list` shows each one's description.

---

## Writing your own

Put a JSON file in a directory of your own and point the `skills_dir` setting at it:

```text
/set skills_dir ~/my-skills
/save
/skill reload
```

Your skills are added to the shipped ones. A file with the same name as a shipped skill replaces it. The file name is the skill's name: `~/my-skills/terse_reviewer.json` is the skill `terse_reviewer`.

```json
{
  "description": "Terse reviewer: findings only, most serious first.",
  "prompt": "Review:\n- Read the code before judging it.\n- List findings only, most serious first.\n- One line each: file, line, problem, fix."
}
```

| Field | Purpose |
|---|---|
| `description` | One line, shown by `/skill list` and read by the model for `/skill auto`. |
| `prompt` | The instructions. Short bullets with one instruction each work best with small models. |
| `triggers` (optional) | Phrases for trigger matching. Prefer specific phrases (`unit test`) to common words (`test`). |
| `workflow` (optional) | `planner_prompt`, `step_prompt` and `max_steps` (default 8, at most 20) for `/skill run`. |
| `tools` (optional) | Tool ids to narrow a `/skill run` request to. Leave it out to keep the session's tools. |
| `reference_files`, `doc_urls`, `grounding_commands` (optional) | Text added to the prompt: files under the skills directory, documentation links, and commands to run first. |

The planner is told to match the plan to the size of the request, so a small request run through a workflow skill is a single step.

---

## See also

- [Settings (`/set`, `/show`)](settings-repl.md): the `skill`, `skills_dir` and `skill_auto_match_triggers` settings, and `/prompt`
- [session_command](session-command.md)
- [Core tools](core-tools.md)
