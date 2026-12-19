"""What repeating a task could buy: read a results file from ``python -m evals -n N``.

    uv run python -m evals --model gemma4:e4b-mlx-bf16 -n 8
    uv run python -m evals.repeats evals/results/<file>.json        # k = 3
    uv run python -m evals.repeats evals/results/<file>.json -k 5

For each model it prints how often each case passed, and three numbers over all cases:

- single: the chance one run passes (what the agent does today).
- majority of k: the chance more than half of k runs pass. Voting can reach this only if
  the passing runs agree with each other and the failing ones do not agree on one wrong
  result, so read it as the most that voting could give.
- best of k: the chance at least one of k runs passes. No way of choosing among k runs can
  do better.

A case that always passes or never passes gains nothing from repeats. The room is in the
cases in between, and the report counts them. "same check" is the share of a case's failed
runs that failed the same check. It does not compare what the runs answered: runs that give
four different wrong numbers all fail the same check. To see whether a model repeats one
mistake, which a vote would confirm rather than fix, read the answers in the results file.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from math import comb
from typing import Dict, List, Optional


def majority(p: float, k: int) -> float:
    """Chance that more than half of ``k`` independent runs pass."""
    return sum(comb(k, i) * p**i * (1 - p) ** (k - i) for i in range(k // 2 + 1, k + 1))


def best(p: float, k: int) -> float:
    return 1 - (1 - p) ** k


def failure_kind(msg: str) -> str:
    """A failure message without the part that quotes the run's own output."""
    return re.split(r": ['\"(]|: \w+ is |\(called", msg, maxsplit=1)[0].strip()


def by_case(runs: List[dict]) -> Dict[str, Dict[str, List[dict]]]:
    out: Dict[str, Dict[str, List[dict]]] = {}
    for r in runs:
        out.setdefault(f"{r.get('model')} [{r.get('mode')}]", {}).setdefault(r["case"], []).append(r)
    return out


def same_failure(rs: List[dict]) -> Optional[float]:
    kinds = [failure_kind((r.get("failures") or ["?"])[0]) for r in rs if not r["passed"]]
    if len(kinds) < 2:
        return None
    return Counter(kinds).most_common(1)[0][1] / len(kinds)


def report(runs: List[dict], k: int = 3) -> str:
    lines: List[str] = []
    for group, cases in by_case(runs).items():
        ps = {c: sum(bool(r["passed"]) for r in rs) / len(rs) for c, rs in cases.items()}
        n = max(len(rs) for rs in cases.values())
        lines.append(f"\n{group}: {len(cases)} cases, up to {n} runs each")
        lines.append(f"  {'case':<28} {'passed':>7} {'maj/' + str(k):>6} {'best/' + str(k):>7}  same check")
        for c, rs in cases.items():
            p, sf = ps[c], same_failure(rs)
            lines.append(
                f"  {c:<28} {sum(bool(r['passed']) for r in rs):>3}/{len(rs):<3} {majority(p, k):>6.0%} {best(p, k):>7.0%}"
                f"  {'' if sf is None else format(sf, '.0%')}"
            )
        m = len(ps)
        mixed = [c for c, p in ps.items() if 0 < p < 1]
        lines.append(
            f"  always passed: {sum(p == 1 for p in ps.values())}, never: {sum(p == 0 for p in ps.values())},"
            f" sometimes: {len(mixed)}"
        )
        lines.append(
            f"  single {sum(ps.values()) / m:.0%}, majority of {k} at most {sum(majority(p, k) for p in ps.values()) / m:.0%},"
            f" best of {k} {sum(best(p, k) for p in ps.values()) / m:.0%}"
        )
        secs = sum(float(r.get("seconds") or 0) for rs in cases.values() for r in rs)
        lines.append(f"  mean {secs / sum(len(rs) for rs in cases.values()):.1f}s a run")
    return "\n".join(lines).lstrip("\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.repeats", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", help="results files from python -m evals (their runs are pooled)")
    ap.add_argument("-k", type=int, default=3, help="how many repeats to reason about (odd; default 3)")
    args = ap.parse_args(argv)
    runs: List[dict] = []
    for path in args.results:
        with open(path, "r", encoding="utf-8") as f:
            runs.extend(json.load(f).get("runs") or [])
    if not runs:
        print("No runs in those files.")
        return 2
    print(report(runs, max(1, args.k) | 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
