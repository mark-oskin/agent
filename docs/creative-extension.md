---
title: Creative extension (/creative)
description: An experimental extension that brainstorms a request in rounds, keeps the most original idea that still answers it, and develops that one.
---

# Creative extension (`/creative`)

An experiment. `/creative` trades time for a less conventional answer: it has the model brainstorm several ways to answer a request, sorts them (by originality, unless `favor=` says otherwise), repeats from the best ones, and then answers by developing the idea ranked first.

```text
/load extensions/creative.py
/creative Invent a board game for two players that uses a chessboard and a handful of coins.
```

## What it does

1. **Brainstorm.** The request goes to the model several times with thinking on. Each pass gets a different angle, such as "assume the usual solution is forbidden", so the passes differ in idea and not only in wording.
2. **Sort.** One more pass states what the request asks for and its limits, discards ideas that would not achieve that, and keeps the most original of the rest.
3. **Repeat.** The next round starts from the kept ideas and is told to push one further, cross two, or beat them all. The kept ideas compete in the next sort.
4. **Answer.** An ordinary turn gets the request and the one idea ranked first, with an instruction to stay within the request's limits and not to swap the idea for a safer one.

The passes and each round's kept ideas are shown as reasoning (the thinking panel in `agent_tui`).

## Asking about the other ideas

Only the idea ranked first is developed, and only that idea is in the request the model answers. Once the answer is given, the other ideas the rounds kept are added to that request in the conversation, marked as not developed, so a follow-up such as "which other ideas did you consider?" has something to work from.

```text
/creative ideas
```

lists every idea the last `/creative` request kept, the developed one first, without asking the model.

## Options and settings

```text
/creative [N] [r=ROUNDS] [k=KEEP] [t=TEMP] [p=MIN_P] [domain=D] [favor=F] <prompt>
```

| Option | Setting | Default | Meaning |
|---|---|---|---|
| `N` | `creative.passes` | 3 | Brainstorming passes in each round. |
| `r=` | `creative.rounds` | 2 | Rounds of brainstorming and sorting. |
| `k=` | `creative.keep` | 3 | Ideas kept by each sort. |
| `t=` | `creative.temperature` | 0 | Temperature of the brainstorming passes. 0 leaves sampling as the server has it. |
| `p=` | `creative.min_p` | 0.05 | `min_p` of a hot pass. |
| `domain=` | `creative.domain` | `general` | Which angles the brainstorming passes start from. |
| `favor=` | `creative.favor` | `novelty` | What the sorting ranks ideas by. |

With the defaults one request makes eight model calls before the answer, and took about two minutes where a plain answer took two seconds.

## Domain and favor

The angles and the ranking are two separate choices.

`domain=` picks the set of angles the passes draw from. `general` works for anything. The others hold the moves that tend to produce unusual work in one field:

| Domain | For | An angle from it |
|---|---|---|
| `general` | anything | "Assume the usual solution is forbidden. What is left?" |
| `writing` | stories, poems, speeches, names | "Choose a form that seems wrong for the subject, such as a recipe, a manual or a letter, and make it fit." |
| `art` | visual work, music, design | "Limit the means severely: one colour, one shape, one instrument or one material." |
| `engineering` | software, hardware, systems | "Move the work to a different time: do it ahead, do it only when asked, or never do it." |
| `science` | research questions, experiments | "Design the cheapest test that could prove the idea wrong." |
| `business` | products, pricing, strategy | "Take away the feature every rival competes on." |

`favor=` picks what the sorting keeps, what a later round is pushed towards, and what the answer is told to hold on to. The brainstorming itself is the same whatever is favoured.

| Favor | The sorting keeps |
|---|---|
| `novelty` | the most original ideas: those few people would think of. An idea is not preferred for being safe. |
| `practical` | the ideas most likely to work: by ordinary means, at a reasonable cost, with the least to go wrong. |
| `simple` | the ideas with the fewest parts and special cases. |
| `balanced` | the most original of the ideas that could be carried out by ordinary means. |

```text
/creative domain=engineering favor=practical Design a cache for a slow address lookup service.
/set creative.domain writing
```

## About temperature

The extension began as a test of one idea: think at a high temperature, then answer at the normal one. Temperature is fixed for a whole request, so that is done as separate requests. What the tests showed:

- A server's own `top_p` and `top_k` cancel a high temperature (omlx defaults to 0.95 and 20), so a hot pass turns both off and filters with `min_p` alone.
- With no filter, text falls apart from a temperature of about 1.5. With `min_p` 0.05, temperature 2.5 reads like normal sampling.
- In a blind comparison the rounds of brainstorming and sorting made answers more original with or without the heat, by the same amount.

So heat is off by default. `t=2.5` turns it on for one request.

## Limits

- Answers are more original and less reliable than plain ones: an idea can be interesting and still not do what was asked.
- The same model does the brainstorming and the judging, so its idea of "original" has habits of its own.
- The comparisons behind these statements are small: four prompts, two runs each, one rater.

`evals/creative_compare.py` runs prompts plainly and through `/creative`, and writes the outputs shuffled and unlabelled for rating.
