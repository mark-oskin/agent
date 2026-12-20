"""Run the evals: real models on short scripted tasks, scored by outcome.

    uv run python -m evals                          # every case, model from ~/.agent.json
    uv run python -m evals --model gemma4:12b-mlx   # another model (repeatable)
    uv run python -m evals --model hosted:          # the hosted model in ~/.agent.json
    uv run python -m evals --model hosted:NAME      # another model on that server
    uv run python -m evals --case 'web_*' -n 3      # some cases, three runs each
    uv run python -m evals --mode both              # native and JSON tool calls
    uv run python -m evals --baseline evals/results/<file>.json   # show what got worse

Small models are not deterministic: one run of one case says little. Use ``-n`` and read the
pass counts. Results are also written to ``evals/results/`` as JSON.
"""

from __future__ import annotations

import argparse
import datetime
import fnmatch
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional

from evals.cases import CASES
from evals.worker import RESULT_PREFIX

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def _default_model() -> str:
    try:
        with open(os.path.expanduser("~/.agent.json"), "r", encoding="utf-8") as f:
            prefs = json.load(f)
        m = (prefs.get("ollama") or {}).get("model") or prefs.get("ollama_model")
        if isinstance(m, str) and m.strip():
            return m.strip()
    except (OSError, ValueError):
        pass
    return ""


def run_once(case, *, model: str, mode: str, keep: bool = False) -> dict:
    """One run of ``case`` in a fresh process, killed at the case's time limit."""
    cmd = [sys.executable, "-m", "evals.worker", case.id, "--model", model, "--mode", mode]
    if keep:
        cmd.append("--keep")
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=_ROOT, capture_output=True, text=True, timeout=case.timeout)
    except subprocess.TimeoutExpired:
        return {
            "case": case.id,
            "passed": False,
            "failures": [f"timed out after {case.timeout}s"],
            "seconds": float(case.timeout),
            "tools": [],
            "answers": [],
        }
    for line in reversed((proc.stdout or "").splitlines()):
        if line.startswith(RESULT_PREFIX):
            result = json.loads(line[len(RESULT_PREFIX) :])
            if keep:
                kept = [ln for ln in (proc.stderr or "").splitlines() if ln.startswith("work directory kept")]
                result["workdir_note"] = kept[-1] if kept else ""
            return result
    tail = " | ".join((proc.stderr or proc.stdout or "").strip().splitlines()[-3:])
    return {
        "case": case.id,
        "passed": False,
        "failures": [f"run crashed (exit {proc.returncode}): {tail[:300]}"],
        "seconds": round(time.time() - t0, 1),
        "tools": [],
        "answers": [],
    }


def _compare(baseline_path: str, summary: Dict[str, dict]) -> None:
    try:
        with open(baseline_path, "r", encoding="utf-8") as f:
            base = json.load(f).get("summary") or {}
    except (OSError, ValueError) as e:
        print(f"\nCould not read baseline {baseline_path}: {e}")
        return
    worse, better = [], []
    for key, now in summary.items():
        was = base.get(key)
        if not was:
            continue
        a, b = was["passes"] / max(1, was["runs"]), now["passes"] / max(1, now["runs"])
        line = f"  {key}: {was['passes']}/{was['runs']} -> {now['passes']}/{now['runs']}"
        if b < a:
            worse.append(line)
        elif b > a:
            better.append(line)
    print(f"\nCompared with {os.path.basename(baseline_path)}:")
    print("  worse:" if worse else "  nothing got worse")
    for ln in worse:
        print("  " + ln)
    if better:
        print("  better:")
        for ln in better:
            print("  " + ln)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m evals", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", action="append", help="Ollama model tag, or hosted:NAME for a model on the hosted server in ~/.agent.json (repeatable). Default: the Ollama model in ~/.agent.json")
    ap.add_argument("--mode", default="native", choices=("native", "json", "both"), help="tool-call transport")
    ap.add_argument("--case", action="append", help="case id or glob (repeatable), e.g. 'web_*'")
    ap.add_argument("--tag", action="append", help="only cases with this tag (basic, files, code, web, shell, browser)")
    ap.add_argument("-n", "--repeat", type=int, default=1, help="runs per case (default 1)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="an agent setting for every run, e.g. return_reasoning=false (repeatable)")
    ap.add_argument("--baseline", help="an earlier results file to compare against")
    ap.add_argument("--keep", action="store_true", help="keep each run's work directory for inspection")
    ap.add_argument("--list", action="store_true", help="list the cases and exit")
    ap.add_argument("--no-save", action="store_true", help="do not write a results file")
    args = ap.parse_args(argv)
    if args.set:
        import json

        os.environ["EVALS_AGENT_SET"] = json.dumps(args.set)  # the worker processes read it

    cases = list(CASES)
    if args.case:
        cases = [c for c in cases if any(fnmatch.fnmatch(c.id, pat) for pat in args.case)]
    if args.tag:
        cases = [c for c in cases if any(t in c.tags for t in args.tag)]
    if args.list:
        for c in cases:
            print(f"{c.id:<28} [{', '.join(c.tags)}]  {c.about}")
        return 0
    if not cases:
        print("No cases match.")
        return 2

    models = args.model or [_default_model()]
    if not models[0]:
        print("No model given and none found in ~/.agent.json. Pass --model.")
        return 2
    modes = ["native", "json"] if args.mode == "both" else [args.mode]
    repeat = max(1, args.repeat)

    summary: Dict[str, dict] = {}
    runs: List[dict] = []
    started = time.time()
    for model in models:
        for mode in modes:
            print(f"\n{model}  [{mode}]")
            rows = []
            for case in cases:
                passes, secs, failures = 0, 0.0, []
                for _ in range(repeat):
                    r = run_once(case, model=model, mode=mode, keep=args.keep)
                    r.update(model=model, mode=mode)
                    runs.append(r)
                    passes += bool(r["passed"])
                    secs += float(r["seconds"])
                    for msg in r["failures"]:
                        if msg not in failures:
                            failures.append(msg)
                    if args.keep and r.get("workdir_note"):
                        failures.append(r["workdir_note"])
                row = {"case": case.id, "passes": passes, "seconds": secs / repeat, "failures": failures}
                rows.append(row)
                summary[f"{model} [{mode}] {case.id}"] = {"passes": passes, "runs": repeat}
                mark = "PASS" if passes == repeat else ("FAIL" if passes == 0 else "FLAKY")
                print(f"  {case.id:<28} {passes}/{repeat}  {mark:<5} {secs / repeat:>6.1f}s", flush=True)
                for msg in failures:
                    print(f"  {'':<28}   - {msg}", flush=True)
            total = sum(r["passes"] for r in rows)
            print(f"  {'':<28} {total}/{len(rows) * repeat} runs passed")

    passed = sum(v["passes"] for v in summary.values())
    total = sum(v["runs"] for v in summary.values())
    print(f"\n{passed}/{total} runs passed in {time.time() - started:.0f}s")

    if args.baseline:
        _compare(args.baseline, summary)
    if not args.no_save:
        os.makedirs(_RESULTS_DIR, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        out = os.path.join(_RESULTS_DIR, f"{stamp}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"when": stamp, "models": models, "modes": modes, "repeat": repeat, "summary": summary, "runs": runs}, f, indent=1)
        print(f"Results: {os.path.relpath(out, _ROOT)}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
