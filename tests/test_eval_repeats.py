"""evals/repeats.py: what a results file says repeating a task could buy."""

from evals import repeats


def _runs(case, passed, failures=()):
    return [
        {"model": "m", "mode": "native", "case": case, "passed": p, "seconds": 2.0, "failures": [] if p else [next(f)]}
        for f in [iter(failures)]
        for p in passed
    ]


def test_the_arithmetic():
    assert repeats.majority(0.5, 3) == 0.5 and repeats.majority(1.0, 3) == 1.0 and repeats.majority(0.0, 5) == 0.0
    assert abs(repeats.majority(0.7, 3) - 0.784) < 1e-9
    assert abs(repeats.best(0.5, 3) - 0.875) < 1e-9


def test_failures_are_compared_without_the_quoted_output():
    a = repeats.failure_kind("answer lacks ['12']: 'the total is 13'")
    assert a == repeats.failure_kind("answer lacks ['12']: 'I think 14'") == "answer lacks ['12']"
    assert repeats.failure_kind("timed out after 90s") == "timed out after 90s"


def test_the_report_counts_what_repeats_could_change():
    runs = (
        _runs("always", [True] * 4)
        + _runs("never", [False] * 4, ["answer lacks ['x']: 'a'", "answer lacks ['x']: 'b'", "timed out after 90s", "answer lacks ['x']: 'c'"])
        + _runs("half", [True, False, True, False], ["f.txt does not exist", "timed out after 90s"])
    )
    text = repeats.report(runs, 3)
    assert "always passed: 1, never: 1, sometimes: 1" in text
    assert "single 50%, majority of 3 at most 50%, best of 3 62%" in text
    never = [ln for ln in text.splitlines() if ln.strip().startswith("never")][0]
    assert never.split()[1] == "0/4" and never.endswith("75%")
    assert "mean 2.0s a run" in text
