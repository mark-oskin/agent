"""Compare plain answers with ``/creative`` answers, rated without knowing which is which.

    uv run python -m evals.creative_compare run [--runs 2] [--creative "3 r=2 t=2.5"] ...
    (rate the outputs in the blind.md it writes)
    uv run python -m evals.creative_compare report DIR [--ratings COPY.md]

``run`` asks each prompt ``--runs`` times plainly and ``--runs`` times through ``/creative``
for every ``--creative`` option string given, each in a fresh session with the settings the
agent normally starts with. It writes a directory holding:

    blind.md    every output under a letter, shuffled within its prompt, with two lines to fill in
    key.json    which letter was which, how long it took, and what the brainstorming kept

``report`` reads the ratings back out of blind.md and prints the averages for each condition,
along with time, length, and a rough measure of how much repeated runs differ from each other.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import re
import string
import sys
import time
from typing import Dict, List

PROMPTS = {
    "game": "Invent a new board game for two players that uses only a chessboard and a handful of coins. Give the name and the rules in under 120 words.",
    "story": "Give the premise for a short story about a lighthouse keeper, in three sentences.",
    "name": "Propose one name for a small company that repairs old mechanical watches, with one sentence on why it fits.",
    "design": "A city wants fewer cars near its primary schools at drop-off time. Propose one measure, in under 100 words.",
    "explain": "Explain to a ten-year-old why the sky is dark at night even though there are so many stars. Use under 100 words.",
    "poem": "Write a four-line poem about a bridge.",
}
EXTENSION = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "extensions", "creative.py")
NO_TOOLS = " Answer directly; do not use any tools."
RATING_LINES = ("originality (1-5):", "works (1-5):")


def run_once(line: str, workdir: str) -> dict:
    """One request in a fresh session: the answer, the seconds it took, and what was kept."""
    from agentlib import build_embedded_session

    here = os.getcwd()
    os.chdir(workdir)
    try:
        _app, sess = build_embedded_session(verbose=0)
        thinking: List[str] = []

        def emit(ev: dict) -> None:
            if ev.get("type") == "thinking":
                thinking.append(str(ev.get("text") or ""))

        sess.execute_line(f"/load {EXTENSION}", emit=emit)
        start = time.time()
        res = sess.execute_line(line, emit=emit)
        seconds = time.time() - start
        if line.startswith("/creative"):  # an extension command: its answer is the session's last one
            res = {"answer": sess.repl_last_assistant_answer or res.get("output")}
    finally:
        os.chdir(here)
    kept = [chunk.split("\n\n── ")[0].strip() for chunk in "".join(thinking).split("══ kept after ")[1:]]
    return {"answer": str(res.get("answer") or res.get("output") or "").strip(), "seconds": round(seconds, 1), "kept": kept}


def cmd_run(args: argparse.Namespace) -> int:
    names = args.prompt or list(PROMPTS)
    unknown = [n for n in names if n not in PROMPTS]
    if unknown:
        print(f"Unknown prompt(s) {unknown}; there are: {', '.join(PROMPTS)}", file=sys.stderr)
        return 2
    conditions = ["plain"] + [f"creative {opts}".strip() for opts in (args.creative or [""])]
    out_dir = args.out or os.path.join("evals", "results", "creative-" + time.strftime("%Y%m%d-%H%M%S"))
    work = os.path.join(out_dir, "work")
    os.makedirs(work, exist_ok=True)
    rng = random.Random(args.seed)
    key: Dict[str, dict] = {}
    blind = [
        "# Blind comparison",
        "",
        "Rate each output on the two lines under it, 1 (low) to 5 (high), then run",
        f"`uv run python -m evals.creative_compare report {out_dir}`.",
        "",
        "- originality: how unlikely it is that most people or models would give this answer",
        "- works: whether it does what the request asked, within its limits, and holds together",
    ]
    total = len(names) * len(conditions) * args.runs
    done = 0
    for name in names:
        prompt = PROMPTS[name] + NO_TOOLS
        rows = []
        for cond, run in itertools.product(conditions, range(1, args.runs + 1)):
            done += 1
            print(f"[{done}/{total}] {name}: {cond} (run {run})", file=sys.stderr, flush=True)
            line = prompt if cond == "plain" else f"/{cond} {prompt}"
            rows.append({"prompt": name, "condition": cond, "run": run, **run_once(line, os.path.abspath(work))})
        rng.shuffle(rows)
        blind += ["", f"## {name}", "", f"> {PROMPTS[name]}"]
        for letter, row in zip(string.ascii_uppercase, rows):
            label = f"{name}-{letter}"
            row["words"] = len(row["answer"].split())
            key[label] = row
            blind += ["", f"### {label}", "", row["answer"] or "(no answer)", "", *RATING_LINES]
        with open(os.path.join(out_dir, "key.json"), "w", encoding="utf-8") as f:
            json.dump(key, f, indent=2, ensure_ascii=False)
        with open(os.path.join(out_dir, "blind.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(blind) + "\n")
    print(f"Wrote {out_dir}/blind.md ({len(key)} outputs). The key is in key.json; do not open it before rating.")
    return 0


def read_ratings(text: str) -> Dict[str, Dict[str, float]]:
    """``{label: {"originality": n, "works": n}}`` for every rating filled in."""
    out: Dict[str, Dict[str, float]] = {}
    label = ""
    for line in text.splitlines():
        m = re.match(r"###\s+(\S+)\s*$", line)
        if m:
            label = m.group(1)
            continue
        m = re.match(r"\s*(originality|works)\s*\(1-5\):\s*([0-9.]+)\s*$", line, re.I)
        if m and label:
            out.setdefault(label, {})[m.group(1).lower()] = float(m.group(2))
    return out


def variety(answers: List[str]) -> float:
    """Mean share of words two answers do not have in common (0: same words, 1: none shared).

    Rough: it sees different wording as well as different ideas.
    """
    sets = [set(re.findall(r"[a-z']+", a.lower())) for a in answers]
    pairs = [(a, b) for a, b in itertools.combinations(sets, 2) if a | b]
    if not pairs:
        return float("nan")
    return sum(1 - len(a & b) / len(a | b) for a, b in pairs) / len(pairs)


def _mean(values: List[float]) -> str:
    return f"{sum(values) / len(values):.2f}" if values else "  - "


def cmd_report(args: argparse.Namespace) -> int:
    with open(os.path.join(args.dir, "key.json"), encoding="utf-8") as f:
        key = json.load(f)
    with open(args.ratings or os.path.join(args.dir, "blind.md"), encoding="utf-8") as f:
        ratings = read_ratings(f.read())
    conditions = sorted({row["condition"] for row in key.values()}, key=lambda c: (c != "plain", c))
    width = max(len(c) for c in conditions)
    rated = sum(1 for label in key if len(ratings.get(label, {})) == 2)
    print(f"{rated} of {len(key)} outputs rated.\n")
    print(f"{'condition':{width}}  n  originality  works  seconds  words  variety")
    for cond in conditions:
        rows = {label: row for label, row in key.items() if row["condition"] == cond}
        orig = [ratings[label]["originality"] for label in rows if "originality" in ratings.get(label, {})]
        works = [ratings[label]["works"] for label in rows if "works" in ratings.get(label, {})]
        by_prompt: Dict[str, List[str]] = {}
        for row in rows.values():
            by_prompt.setdefault(row["prompt"], []).append(row["answer"])
        var = [v for v in (variety(a) for a in by_prompt.values()) if v == v]
        print(
            f"{cond:{width}} {len(rows):2d}  {_mean(orig):>11}  {_mean(works):>5}  "
            f"{_mean([r['seconds'] for r in rows.values()]):>7}  {_mean([float(r['words']) for r in rows.values()]):>5}  {_mean(var):>7}"
        )
    if args.detail:
        print()
        for label, row in key.items():
            r = ratings.get(label, {})
            print(f"{label:12} {row['condition']:{width}} originality={r.get('originality', '-')} works={r.get('works', '-')}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="evals.creative_compare", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="ask the prompts both ways and write blind.md")
    r.add_argument("--runs", type=int, default=2, help="times each condition answers each prompt (default 2)")
    r.add_argument("--prompt", action="append", help=f"a prompt to use; repeat for several (default all: {', '.join(PROMPTS)})")
    r.add_argument("--creative", action="append", help='options for /creative, such as "3 r=2 t=2.5"; repeat to compare several')
    r.add_argument("--out", help="directory to write (default evals/results/creative-TIME)")
    r.add_argument("--seed", type=int, default=None, help="seed for the shuffling")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("report", help="average the ratings filled in to blind.md")
    s.add_argument("dir")
    s.add_argument("--ratings", help="read the ratings from this file instead of DIR/blind.md (a second rater's copy)")
    s.add_argument("--detail", action="store_true", help="also list every output with its condition and ratings")
    s.set_defaults(fn=cmd_report)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
