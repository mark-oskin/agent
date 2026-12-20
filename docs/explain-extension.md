---
title: Explain extension (/explain)
description: An extension that reports how the last answer was reached, from the reasoning and tool calls of that request, without adding the report to the conversation.
---

# Explain extension (`/explain`)

`/explain` gives an account of how the last answer was reached. It works from the record of that request: the reasoning of each step, the tools that were called, what they returned, and the answer.

```text
/load extensions/explain.py
/explain
/explain Which orders did you leave out of the totals, and why?
```

## Commands

| Command | What it does |
|---|---|
| `/explain` | Describes how the last request was handled: what was done in order, what was assumed, what was considered and dropped, what the reasoning was unsure of, and anything in the record that the answer does not reflect. |
| `/explain QUESTION` | Answers one question about the last request from the same record. |
| `/explain fold` | Adds the last explanation to the conversation, as a question and its answer. |

## Outside the conversation

The explanation is shown and nothing more. The request that produces it is made outside the conversation, and its reply is not added to it, so an explanation cannot colour later answers, and asking for one costs no room in the context window.

When an explanation is worth having in the conversation, for example because you want the model to act on what it found, `/explain fold` adds the last one. It can be folded once.

## What the model is given

The record of the last request, from your message to the answer:

- each step's reasoning, when the model reasoned (long reasoning is cut in the middle);
- each tool call with its arguments, and what the tool returned (long results are cut);
- notes the agent itself gave the model while it worked, marked as such;
- the answer.

The model is told to use only what the record shows, not to defend the answer, to refer to steps by number, and to say so where the record does not explain something.

Reasoning is in the record only when the model produced any: `/set thinking on`. Without it the record still has the tool calls and their results. A request that used no tools and came with no reasoning has nothing to explain, and `/explain` says so without asking the model.

## Limits

- It reports what the model wrote while it worked. That is good evidence of what was considered, and weaker evidence of why the answer came out as it did: a model's reasoning does not always show what decided the result.
- The explanation is itself written by the model, and can misread the record. Where it matters, check the step it names.
- A very long record is cut to fit, and the part left out may be the part that mattered.
- Only the last request is covered.
