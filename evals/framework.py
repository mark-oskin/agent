"""Building blocks for eval cases: the case itself, what a run produced, and the checks.

A case is a prompt (or several, for a multi-turn conversation), optional files to start
with, an optional fake web or local test site, and checks on what came out. Checks are small functions that
return ``None`` when satisfied or a short message saying what was wrong.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple


@dataclass
class Run:
    """What one run of a case produced."""

    workdir: str
    answers: List[str] = field(default_factory=list)  # one per prompt
    answered: List[bool] = field(default_factory=list)
    tools: List[str] = field(default_factory=list)  # tool ids, in call order
    events: List[dict] = field(default_factory=list)  # every emitted display event

    @property
    def answer(self) -> str:
        return self.answers[-1] if self.answers else ""

    def read(self, rel: str) -> Optional[str]:
        try:
            with open(os.path.join(self.workdir, rel), "r", encoding="utf-8") as f:
                return f.read()
        except OSError:
            return None


Check = Callable[[Run], Optional[str]]


@dataclass
class FakeWeb:
    """An offline web: what a search returns and what each URL serves.

    ``results`` are ``(title, url, snippet)``. ``pages`` maps URL to HTML. Any other URL
    answers 404. No request leaves the machine.
    """

    results: Sequence[Tuple[str, str, str]]
    pages: Dict[str, str]


@dataclass
class Case:
    id: str
    prompts: Sequence[str]
    checks: Sequence[Check]
    files: Dict[str, str] = field(default_factory=dict)
    web: Optional[FakeWeb] = None
    # Plugin toolsets to switch on, and whether to serve the local test site
    # (evals/browser_site.py); "{site}" in a prompt becomes its address.
    toolsets: Tuple[str, ...] = ()
    site: bool = False
    tags: Tuple[str, ...] = ()
    timeout: int = 90  # seconds for the whole case
    about: str = ""


# --- Checks ------------------------------------------------------------------------------


def _clip(s: str, n: int = 160) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def answer_has(*needles: str) -> Check:
    """The final answer contains every needle (case-insensitive)."""

    def check(run: Run) -> Optional[str]:
        low = run.answer.lower()
        missing = [n for n in needles if n.lower() not in low]
        return f"answer lacks {missing}: {_clip(run.answer)!r}" if missing else None

    return check


def answer_matches(pattern: str) -> Check:
    def check(run: Run) -> Optional[str]:
        if re.search(pattern, run.answer, re.IGNORECASE | re.DOTALL):
            return None
        return f"answer does not match /{pattern}/: {_clip(run.answer)!r}"

    return check


def answer_lacks(pattern: str) -> Check:
    def check(run: Run) -> Optional[str]:
        m = re.search(pattern, run.answer, re.IGNORECASE | re.DOTALL)
        return f"answer contains /{pattern}/ ({m.group(0)!r})" if m else None

    return check


def called(*tools: str) -> Check:
    """At least one of ``tools`` was called."""

    def check(run: Run) -> Optional[str]:
        if any(t in run.tools for t in tools):
            return None
        return f"none of {list(tools)} was called (called: {run.tools or 'nothing'})"

    return check


def file_has(rel: str, *needles: str) -> Check:
    def check(run: Run) -> Optional[str]:
        text = run.read(rel)
        if text is None:
            return f"{rel} does not exist"
        missing = [n for n in needles if n not in text]
        return f"{rel} lacks {missing}: {_clip(text)!r}" if missing else None

    return check


def file_lacks(rel: str, needle: str) -> Check:
    def check(run: Run) -> Optional[str]:
        text = run.read(rel)
        if text is None:
            return f"{rel} does not exist"
        return f"{rel} still contains {needle!r}" if needle in text else None

    return check


def file_is(rel: str, expected: str) -> Check:
    """The file's content equals ``expected``, ignoring surrounding whitespace."""

    def check(run: Run) -> Optional[str]:
        text = run.read(rel)
        if text is None:
            return f"{rel} does not exist"
        return None if text.strip() == expected.strip() else f"{rel} is {_clip(text)!r}"

    return check


def command_succeeds(*argv: str, timeout: int = 60) -> Check:
    """``argv`` exits 0 in the work directory. ``{python}`` is this interpreter."""

    def check(run: Run) -> Optional[str]:
        cmd = [sys.executable if a == "{python}" else a for a in argv]
        try:
            r = subprocess.run(cmd, cwd=run.workdir, capture_output=True, text=True, timeout=timeout)
        except Exception as e:  # noqa: BLE001
            return f"{' '.join(argv)} could not run: {e}"
        if r.returncode == 0:
            return None
        return f"{' '.join(argv)} exited {r.returncode}: {_clip((r.stdout or '') + (r.stderr or ''), 240)!r}"

    return check


def hidden_tests(source: str, *, name: str = "test_hidden_check.py", timeout: int = 60) -> Check:
    """Tests the model never saw pass: ``source`` is written into the work directory and run."""

    def check(run: Run) -> Optional[str]:
        path = os.path.join(run.workdir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(source)
        try:
            r = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-x", name],
                cwd=run.workdir, capture_output=True, text=True, timeout=timeout,
            )
        except Exception as e:  # noqa: BLE001
            return f"hidden tests could not run: {e}"
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
        if r.returncode == 0:
            return None
        failed = re.findall(r"^(?:FAILED|ERROR) \S*?(?:::(\w+))?(?: |$)", r.stdout or "", re.MULTILINE)
        what = ", ".join(sorted({f or "import" for f in failed})) or _clip((r.stdout or "") + (r.stderr or ""), 200)
        return f"hidden tests failed: {what}"

    return check


# --- Checks applied to every case --------------------------------------------------------

_TEMPLATE_TOKEN = re.compile(r"<\|[a-z_]+\|>|<end_of_turn>|<start_of_turn>")


def _every_turn_answered(run: Run) -> Optional[str]:
    for i, ok in enumerate(run.answered):
        if not ok or not (run.answers[i] or "").strip():
            return f"turn {i + 1} produced no answer (step limit, error or empty reply)"
    return None


def _no_template_tokens(run: Run) -> Optional[str]:
    for a in run.answers:
        m = _TEMPLATE_TOKEN.search(a or "")
        if m:
            return f"answer contains chat-template token {m.group(0)!r}"
    return None


def _no_raw_tool_json(run: Run) -> Optional[str]:
    for a in run.answers:
        if re.search(r'\{\s*"action"\s*:\s*"tool_call"', a or ""):
            return "answer is a raw tool call, not text"
    return None


ALWAYS: Tuple[Check, ...] = (_every_turn_answered, _no_template_tokens, _no_raw_tool_json)


def evaluate(case: Case, run: Run) -> List[str]:
    """Messages for every failed check (empty when the run passed)."""
    out: List[str] = []
    for chk in tuple(ALWAYS) + tuple(case.checks):
        try:
            msg = chk(run)
        except Exception as e:  # noqa: BLE001
            msg = f"check raised {type(e).__name__}: {e}"
        if msg:
            out.append(msg)
    return out
