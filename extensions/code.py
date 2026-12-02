"""
Feature pipeline: designer → coder → reviewer ⟲ → tester ⟲.

Load with ``/load extensions/code.py`` (from repo root) or an absolute path. In ``agent_tui`` you can
keep one lane with ``/load extensions/code.py --single_lane`` (no post-load ``/fork_background`` lanes;
the pipeline uses ``execute_line`` on the current session even when fork/delegate hooks exist).

**Multi-lane (``agent_tui.py``):** when ``python_fork_background_agent`` and ``python_delegate_line``
are both set, post-load forks background lanes (designer, coder, reviewer, tester) and each step
delegates to the matching lane — unless ``--single_lane`` was used on ``/load`` (see above).

**Single-lane (plain ``agent`` / CLI, or TUI with ``--single_lane``):** prompts run on the current
session via ``execute_line`` (one conversation; no ``/fork`` for pipeline steps).

Every step prompt is self-contained: the role's instructions, the working directory, a short git
snapshot (``git status -sb`` and ``git diff --stat``; roles read the diff itself with their tools),
the task, and how to finish. A reply finishes with two lines the orchestrator reads::

    VERDICT: PASS or FAIL
    SUMMARY: ...

The parser is forgiving about punctuation and wrappers. When a reply has no verdict the same
conversation gets one short follow-up asking for it.

A tester that finds no tests to run passes with a ``WARNING: no tests were run`` summary, and the
final report repeats that warning.

Loop limits default to 3 test cycles, 3 review rounds per cycle and 2 tries per step; override with
``/set extensions code_pipeline set <key> <value>`` (then ``/set save``).

Optional ``/code`` flags (any combination, before the description): ``--skip_design`` (work from the
request; after a **tester** failure the designer writes a plan from the test output), ``--skip_review``,
``--skip_test``.
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
from typing import NamedTuple, Optional, Tuple

from agentlib.repl_extensions import ReplExtensionRegistry
from agentlib.session import SessionLineResult
from agentlib.sink import sink_print_compat
from agentlib.tui_parse import format_fork_command_line

# Prefs id under ``session.settings.extensions`` (optional overrides via ``/set extensions``).
EXTENSION_SETTINGS_ID = "code_pipeline"

# Self-contained pipeline tunables (override per-session with ``/set extensions code_pipeline …``).
_PIPELINE_DEFAULTS: dict[str, int] = {
    # Review rounds (reviewer FAIL -> designer revises -> coder again) per test cycle.
    "design_review_max": 3,
    # Test cycles (tester FAIL -> coder again).
    "code_test_max": 3,
    # Tries per step when a reply has no verdict.
    "inner_round_max": 2,
    # Short/empty replies tolerated across the whole run before giving up.
    "parse_fail_max": 4,
    "user_ask_max_len": 8000,
}

# Replies at least this long without a verdict get a follow-up nudge and do not count against
# ``parse_fail_max`` (``inner_round_max`` still limits tries).
_SUBSTANTIAL_REPLY_MIN_CHARS = 200


# Optional ``/code`` flags (leading tokens, whitespace-separated).
_CODE_FLAG_SKIP_DESIGN = "--skip_design"
_CODE_FLAG_SKIP_REVIEW = "--skip_review"
_CODE_FLAG_SKIP_TEST = "--skip_test"
_CODE_KNOWN_FLAGS = frozenset({_CODE_FLAG_SKIP_DESIGN, _CODE_FLAG_SKIP_REVIEW, _CODE_FLAG_SKIP_TEST})


class _CodePipelineFlags(NamedTuple):
    skip_design: bool = False
    skip_review: bool = False
    skip_test: bool = False


def _parse_code_rest(rest: str) -> tuple[_CodePipelineFlags, str]:
    """
    Parse leading ``--skip_*`` tokens; remainder is the user request text.

    Example: ``"--skip_design --skip_test fix login"`` → flags + ``"fix login"``.
    """
    remaining = (rest or "").strip()
    seen: set[str] = set()
    while True:
        m = re.match(r"(\S+)(\s+|$)", remaining)
        if not m or m.group(1) not in _CODE_KNOWN_FLAGS:
            break
        seen.add(m.group(1))
        remaining = remaining[m.end() :]
    # The request keeps its line breaks and indentation (pasted code, multi-line descriptions).
    return (
        _CodePipelineFlags(
            _CODE_FLAG_SKIP_DESIGN in seen,
            _CODE_FLAG_SKIP_REVIEW in seen,
            _CODE_FLAG_SKIP_TEST in seen,
        ),
        remaining.strip(),
    )


class _PipelineLimits(NamedTuple):
    design_review_max: int
    code_test_max: int
    inner_round_max: int
    parse_fail_max: int
    user_ask_max_len: int


def _pipeline_limits(session) -> _PipelineLimits:
    base = dict(_PIPELINE_DEFAULTS)
    st = getattr(session, "settings", None)
    if st is not None:
        raw = st.get(("extensions", EXTENSION_SETTINGS_ID))
        if isinstance(raw, dict):
            for k in _PIPELINE_DEFAULTS:
                if k in raw:
                    base[k] = raw[k]

    def _int(name: str, *, minimum: int = 1) -> int:
        v = base.get(name)
        try:
            n = int(str(v).strip(), 10)
        except Exception:
            n = int(_PIPELINE_DEFAULTS[name])
        return max(minimum, n)

    return _PipelineLimits(
        design_review_max=_int("design_review_max"),
        code_test_max=_int("code_test_max"),
        inner_round_max=_int("inner_round_max"),
        parse_fail_max=_int("parse_fail_max"),
        user_ask_max_len=_int("user_ask_max_len", minimum=256),
    )

_GIT_TIMEOUT_SEC = 25
# The snapshot is orientation only (which files changed). Roles read the actual diff with their
# tools, so the patch text is not pasted into every step prompt.
_GIT_SNAPSHOT_MAX_TOTAL = 3000


def _git_repo_snapshot_blurb(session) -> str:
    """
    Best-effort ``git status`` / ``git diff`` from ``session_cwd`` on the orchestrator host.

    When the tree is not a git repo, ``git`` is missing, or commands fail, returns a short
    explanation so lanes still know orchestrator snapshot is unavailable (not an error in the pipeline).
    """
    raw = (getattr(session, "session_cwd", None) or "").strip()
    if not raw:
        return ""
    cwd = os.path.abspath(os.path.expanduser(raw))
    if not os.path.isdir(cwd):
        return ""

    def _note(msg: str) -> str:
        return f"Orchestrator repo snapshot (git):\n{msg}\n\n"

    def _run_git(args: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", "-C", cwd, *args],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SEC,
        )

    try:
        st = _run_git(["status", "-sb"])
    except FileNotFoundError:
        return _note("git executable not found on PATH — no status/diff captured.")
    except (subprocess.TimeoutExpired, OSError) as e:
        return _note(f"git could not be run ({type(e).__name__}) — no status/diff captured.")

    if st.returncode != 0:
        err = (st.stderr or "").strip().lower()
        out_l = (st.stdout or "").strip().lower()
        if "not a git repository" in err or "not a git repository" in out_l:
            return _note(
                "This workspace is not a git repository (or .git is inaccessible) — "
                "no status/diff captured. Use your tools to inspect files as usual."
            )
        tail = (st.stderr or st.stdout or "").strip() or f"exit {st.returncode}"
        return _note(f"git status failed — no diff captured. ({tail})")

    status_block = (st.stdout or "").rstrip() or "(empty working tree — status output empty)"

    try:
        dst = _run_git(["diff", "--stat"])
    except (subprocess.TimeoutExpired, OSError):
        dst = None
    stat_block = ""
    if dst is not None and dst.returncode == 0:
        stat_block = (dst.stdout or "").rstrip()

    body = f"Orchestrator repo snapshot (git):\n$ git status -sb\n{status_block}\n"
    if stat_block:
        body += f"\n$ git diff --stat\n{stat_block}\n"

    if len(body) > _GIT_SNAPSHOT_MAX_TOTAL:
        body = body[: _GIT_SNAPSHOT_MAX_TOTAL - 40] + "\n…(snapshot truncated)\n"
    return body + "\n"


# --- Verdict ------------------------------------------------------------------
#
# Each step's reply must end with a verdict the orchestrator can read:
#
#     VERDICT: PASS
#     SUMMARY: what was done
#
# The parser is deliberately forgiving (bold markers, missing SUMMARY label, the older
# ---PIPELINE--- / ---END--- wrapper): a small model that states a clear verdict should not be
# sent round again over punctuation.

_VERDICT_LINE = re.compile(r"VERDICT\W{0,6}(PASS|FAIL)\b", re.IGNORECASE)
_SUMMARY_LABEL = re.compile(r"SUMMARY\W{0,4}", re.IGNORECASE)
_WRAPPER_LINES = re.compile(r"^\s*-{3,}\s*(PIPELINE|END)\s*-{3,}\s*$", re.IGNORECASE | re.MULTILINE)
_SUMMARY_FALLBACK_MAX = 1500

VERDICT_INSTRUCTIONS = (
    "End your reply with these two lines:\n"
    "VERDICT: PASS or FAIL\n"
    "SUMMARY: a few lines on what you did or found"
)


def parse_pipeline_verdict(text: str) -> Optional[Tuple[bool, str]]:
    """
    Read the last ``VERDICT: PASS|FAIL`` in ``text``.

    Returns ``(is_pass, summary)``, or ``None`` when no verdict is stated. The summary is the
    text after ``SUMMARY:``; without that label, whatever follows the verdict; failing that,
    the end of the reply before the verdict.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    matches = list(_VERDICT_LINE.finditer(text))
    if not matches:
        return None
    m = matches[-1]
    is_pass = m.group(1).upper() == "PASS"

    def clean(raw: str) -> str:
        raw = _WRAPPER_LINES.sub("", raw)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        return "\n".join(ln for ln in lines if ln).strip().strip("*").strip()

    after = text[m.end() :]
    end = re.search(r"-{3,}\s*END\s*-{3,}", after, re.IGNORECASE)
    if end:
        after = after[: end.start()]
    label = _SUMMARY_LABEL.search(after)
    summary = clean(after[label.end() :] if label else after)
    if not summary:
        summary = clean(text[: m.start()])[-_SUMMARY_FALLBACK_MAX:].strip()
    if not summary:
        summary = "(no summary given)"
    return is_pass, summary


def _text_from_delegate(res: object) -> str:
    if not isinstance(res, dict):
        return str(res)
    if res.get("type") == "turn":
        return str(res.get("answer") or "")
    if res.get("type") == "command":
        return str(res.get("output") or "")
    return str(res)


def _workspace_blurb(session) -> str:
    cwd = (getattr(session, "session_cwd", None) or "").strip()
    if not cwd:
        return ""
    return f"Working directory: {cwd}\n"


def _retry_nudge(prior_reply: str) -> str:
    """Follow-up sent to the same conversation when a step's reply had no verdict."""
    if (prior_reply or "").strip():
        lead = "Your last reply did not end with a VERDICT line."
    else:
        lead = "Your last turn ended without a reply."
    return (
        f"{lead} If the work for this step is not finished, finish it now. "
        "Then reply again.\n\n" + VERDICT_INSTRUCTIONS + "\n"
        "Use FAIL if you could not finish."
    )


def _multilane_pipeline_available(session) -> bool:
    """True when the host can fork background lanes and delegate to them (e.g. ``agent_tui``)."""
    return (
        getattr(session, "python_fork_background_agent", None) is not None
        and getattr(session, "python_delegate_line", None) is not None
    )


def _delegate(session, role: str, prompt: str) -> str:
    text = (prompt or "").strip()
    use_execute = (not _multilane_pipeline_available(session)) or bool(
        getattr(session, "repl_code_extension_single_lane", False)
    )
    if use_execute:
        el = getattr(session, "execute_line", None)
        if not callable(el):
            raise RuntimeError("single-lane pipeline requires session.execute_line")
        return _text_from_delegate(el(text))
    return _text_from_delegate(session.python_delegate_line(role, text))


def _msg(line: str) -> None:
    """Progress line on the orchestrator lane (stdout / emit sink when active)."""
    sink_print_compat(f"[code] {line}")


def _step_prompt(session, role: str, task: str) -> str:
    """One step's full prompt: who you are, where you are, the task, how to finish.

    The role text is repeated in every step so single-lane runs (one conversation playing all
    four roles) and lanes whose boot message was compacted away still know the job.
    """
    return (
        ROLE_INSTRUCTIONS[role]
        + "\n\n"
        + _workspace_blurb(session)
        + _git_repo_snapshot_blurb(session)
        + "\n"
        + task.strip()
        + "\n\n"
        + VERDICT_INSTRUCTIONS
        + "\n"
        + ROLE_VERDICT_RULES[role]
    )


def _parse_or_retry(
    session,
    role: str,
    build_prompt,
    *,
    parse_fails: list,
    stage: str,
    lim: _PipelineLimits,
) -> Tuple[bool, str]:
    """Run the step, then nudge up to ``lim.inner_round_max - 1`` times until a verdict is read.

    ``build_prompt(prev_reply)`` returns the step's task text. A retry sends only a short nudge:
    the conversation (lane or single session) already holds the task.
    """
    last_text = ""
    for i in range(lim.inner_round_max):
        attempt = f"{i + 1}/{lim.inner_round_max}"
        _msg(f"→ {role}: {stage} (try {attempt}) …")
        if i == 0:
            prompt = _step_prompt(session, role, build_prompt(last_text))
        else:
            prompt = _retry_nudge(last_text)
        last_text = _delegate(session, role, prompt)
        parsed = parse_pipeline_verdict(last_text)
        if parsed:
            verdict, summary = parsed
            one_line = " ".join(summary.split())
            prev = (one_line[:160] + "…") if len(one_line) > 160 else one_line
            _msg(f"← {role}: {'PASS' if verdict else 'FAIL'} — {prev}")
            return parsed
        if len((last_text or "").strip()) >= _SUBSTANTIAL_REPLY_MIN_CHARS:
            _msg(f"← {role}: reply had no verdict; asking again.")
        else:
            parse_fails[0] += 1
            _msg(
                f"← {role}: empty or very short reply with no verdict "
                f"({parse_fails[0]}/{lim.parse_fail_max} allowed for this run)."
            )
            if parse_fails[0] >= lim.parse_fail_max:
                break
    return False, (last_text or "")[:2000]


# --- Roles ---------------------------------------------------------------------
#
# Plain instructions, one per line, with no mention of reply formats beyond the verdict lines:
# the session's system prompt already covers how to call tools and how to answer.

ROLE_INSTRUCTIONS: dict[str, str] = {
    "designer": (
        "You are the designer in an automated coding pipeline. Your job is to write the plan "
        "that a coder will follow.\n"
        "- Look at the project first with your tools, unless the folder is empty.\n"
        "- List the steps in order, naming the files to change or create.\n"
        "- Say how the change should be tested.\n"
        "- Where the request is unclear, choose a sensible default and state it. If you have "
        "a tool for asking the user, use it only for a choice you cannot make yourself."
    ),
    "coder": (
        "You are the coder in an automated coding pipeline. Your job is to make the change "
        "described in the plan.\n"
        "- Make the smallest change that does the job. Do not refactor or reformat unrelated code.\n"
        "- Follow the style of the existing code.\n"
        "- Add or update tests as the plan says, and run them.\n"
        "- Do the work with your tools; do not just describe it."
    ),
    "reviewer": (
        "You are the reviewer in an automated coding pipeline. Your job is to decide whether "
        "the change is ready to test.\n"
        "- Read the changed files and the diff with your tools; do not rely on the coder's "
        "summary alone.\n"
        "- Check that the change does what the user asked and follows the plan, without extra changes.\n"
        "- Check that the tests the plan promised exist.\n"
        "- Do not change any files yourself."
    ),
    "tester": (
        "You are the tester in an automated coding pipeline. Your job is to run the project's "
        "tests and report the result.\n"
        "- Find how the project runs its tests (for example pytest, make test, npm test, cargo test) "
        "and run them with your tools.\n"
        "- Report the commands you ran and whether they passed.\n"
        "- Do not fix the code yourself."
    ),
}

#: Prefix a tester uses in SUMMARY when it passed without being able to run any tests.
NO_TESTS_WARNING = "WARNING: no tests were run"

ROLE_VERDICT_RULES: dict[str, str] = {
    "designer": (
        "Use PASS and put the whole plan in SUMMARY. "
        "Use FAIL only if no reasonable plan is possible."
    ),
    "coder": (
        "Use PASS when the change is made and ready for review; list the files you changed and "
        "the commands you ran in SUMMARY. Use FAIL if you are blocked, and say why."
    ),
    "reviewer": (
        "Use PASS if the change is ready to test; note any remaining risk in SUMMARY. "
        "Use FAIL if it must be reworked, and say exactly what to change."
    ),
    "tester": (
        "Use PASS if the tests pass. Use FAIL if any test fails, and include the failure output. "
        "If the project has no tests and you could not check the change another way, use PASS "
        f'and start SUMMARY with "{NO_TESTS_WARNING}".'
    ),
}


def _boot_message(role: str) -> str:
    """First message for a forked lane. No double quotes: it is embedded in a /fork line."""
    return (
        f"You are the {role} lane of an automated coding pipeline. "
        "Each task will arrive as a message with full instructions. "
        "For now, reply with the single word READY."
    )


_BOOT_DESIGNER = _boot_message("designer")
_BOOT_CODER = _boot_message("coder")
_BOOT_REVIEWER = _boot_message("reviewer")
_BOOT_TESTER = _boot_message("tester")


def _fork_line(role: str, boot: str) -> str:
    """
    Build a ``/fork_background`` line using :func:`agentlib.tui_parse.format_fork_command_line`.

    Do not use :func:`shlex.quote` for ``boot``: apostrophes become ``'\"'\"'`` fragments containing
    ``"``, and :func:`agentlib.tui_parse.parse_fork_command` locates the payload by the first ``"``
    in the remainder, so parsing fails and the fork is skipped.
    """
    line = format_fork_command_line(role, [boot])
    if not line.startswith("/fork "):
        raise RuntimeError("format_fork_command_line returned unexpected prefix")
    return "/fork_background" + line[len("/fork") :]


_POST_LOAD_LINES = (
    _fork_line("designer", _BOOT_DESIGNER),
    _fork_line("coder", _BOOT_CODER),
    _fork_line("reviewer", _BOOT_REVIEWER),
    _fork_line("tester", _BOOT_TESTER),
)

_pipeline_lock = threading.Lock()


def _run_pipeline(session, user_ask: str) -> str:
    multilane = _multilane_pipeline_available(session)
    if not multilane and not callable(getattr(session, "execute_line", None)):
        return (
            "[code] No pipeline host: need either (1) agent_tui with fork + delegate hooks, or "
            "(2) a normal session with execute_line for single-lane mode."
        )

    lim = _pipeline_limits(session)

    flags, raw_ask = _parse_code_rest(user_ask)
    ask = raw_ask.strip()
    if not ask:
        return (
            "[code] Usage: /code [--skip_design] [--skip_review] [--skip_test] "
            "<description of the feature or change>"
        )
    if len(ask) > lim.user_ask_max_len:
        ask = ask[: lim.user_ask_max_len] + "\n…(truncated)"

    parse_fails = [0]
    design_review_cycles = 0
    code_test_cycles = 0

    designer_summary = ""
    coder_summary = ""
    reviewer_summary = ""
    tester_summary = ""
    tester_feedback = ""

    flag_note = []
    if flags.skip_design:
        flag_note.append("skip_design")
    if flags.skip_review:
        flag_note.append("skip_review")
    if flags.skip_test:
        flag_note.append("skip_test")
    active = f" [flags: {', '.join(flag_note)}]" if flag_note else ""

    if multilane:
        _msg(
            "Starting pipeline (multi-lane: each step delegates to that lane)."
            + active
            + " Flow: designer → coder → reviewer → tester; "
            f"tester FAIL re-enters coder (max {lim.code_test_max} test cycles)."
        )
    else:
        _msg(
            "Starting pipeline (single-lane: all steps on this session via execute_line)."
            + active
            + f" Max {lim.design_review_max} design/review rounds, {lim.code_test_max} test/code cycles."
        )

    if flags.skip_design:
        designer_summary = "(No separate plan: work directly from the user request.)"
        _msg("Design skipped (--skip_design): using user request as the working plan for the coder.")
    else:

        def designer_prompt_initial(_: str) -> str:
            return f"Write the plan for this request.\n\nUSER REQUEST:\n{ask}"

        ok, designer_summary = _parse_or_retry(
            session,
            "designer",
            designer_prompt_initial,
            parse_fails=parse_fails,
            stage="initial plan from user request",
            lim=lim,
        )
        if not ok:
            return f"[code] designer could not produce a passing plan (or parse failed). Last excerpt:\n{designer_summary[:1500]}"

        _msg("Initial designer plan accepted (VERDICT: PASS). Entering implement/review loop.")

    while code_test_cycles < lim.code_test_max:
        reviewer_pass = False
        _msg(
            f"— Test cycle {code_test_cycles + 1}/{lim.code_test_max} "
            f"(tester failures so far: {code_test_cycles}; design/review rounds used: {design_review_cycles})."
        )

        while design_review_cycles < lim.design_review_max:

            def coder_prompt(_: str) -> str:
                task = f"Make this change.\n\nUSER REQUEST:\n{ask}\n\nPLAN:\n{designer_summary}"
                if tester_feedback.strip():
                    task += (
                        "\n\nThe tests failed after your last attempt. Fix this:\n"
                        f"{tester_feedback}"
                    )
                return task

            c_stage = "implement from design"
            if tester_feedback.strip():
                c_stage += " (incorporating tester feedback)"
            ok_c, coder_summary = _parse_or_retry(
                session, "coder", coder_prompt, parse_fails=parse_fails, stage=c_stage, lim=lim
            )
            if not ok_c:
                return f"[code] coder blocked or failed verdict.\n{coder_summary[:1500]}"

            _msg(f"Coder step complete (design/review round index {design_review_cycles}).")

            if flags.skip_review:
                reviewer_summary = "(Review skipped by user flag --skip_review.)"
                reviewer_pass = True
                _msg("Reviewer skipped (--skip_review) — proceeding.")
                break

            def reviewer_prompt(_: str) -> str:
                return (
                    "Review the change the coder just made.\n\n"
                    f"USER REQUEST:\n{ask}\n\n"
                    f"PLAN:\n{designer_summary}\n\n"
                    f"CODER'S SUMMARY:\n{coder_summary}"
                )

            ok_r, reviewer_summary = _parse_or_retry(
                session,
                "reviewer",
                reviewer_prompt,
                parse_fails=parse_fails,
                stage="review implementation vs design",
                lim=lim,
            )
            if ok_r:
                reviewer_pass = True
                _msg("Reviewer PASS — proceeding to tester.")
                break

            design_review_cycles += 1
            _msg(
                f"Reviewer FAIL — asking designer to revise (review round {design_review_cycles}/{lim.design_review_max})."
            )
            if design_review_cycles >= lim.design_review_max:
                return (
                    f"[code] reviewer/design loop exceeded {lim.design_review_max} cycles.\n"
                    f"Last review summary:\n{reviewer_summary[:1200]}"
                )

            def redesign_prompt(_: str) -> str:
                return (
                    "The reviewer rejected the change. Write a revised plan that fixes the "
                    "reviewer's points.\n\n"
                    f"USER REQUEST:\n{ask}\n\n"
                    f"PREVIOUS PLAN:\n{designer_summary}\n\n"
                    f"REVIEWER'S FEEDBACK:\n{reviewer_summary}"
                )

            ok_d2, designer_summary = _parse_or_retry(
                session,
                "designer",
                redesign_prompt,
                parse_fails=parse_fails,
                stage="revise plan after reviewer feedback",
                lim=lim,
            )
            if not ok_d2:
                return f"[code] designer could not recover after review FAIL.\n{designer_summary[:1500]}"
            _msg("Designer revised plan; re-running coder with updated design.")

        if not reviewer_pass:
            return "[code] internal: expected reviewer pass before tester (please report)."

        if flags.skip_test:
            tester_summary = "(Tests skipped by user flag --skip_test.)"
            ok_t = True
            _msg("Tester skipped (--skip_test).")
        else:

            def tester_prompt(_: str) -> str:
                return (
                    "Test the change the coder just made.\n\n"
                    f"USER REQUEST:\n{ask}\n\n"
                    f"PLAN:\n{designer_summary}\n\n"
                    f"CODER'S SUMMARY:\n{coder_summary}"
                )

            ok_t, tester_summary = _parse_or_retry(
                session,
                "tester",
                tester_prompt,
                parse_fails=parse_fails,
                stage="run tests / report",
                lim=lim,
            )
        if ok_t:
            design_snip = designer_summary if len(designer_summary) <= 500 else designer_summary[:500] + "…"
            bits = ["[code] Pipeline complete."]
            if flags.skip_review:
                bits.append("Reviewer skipped (--skip_review).")
            if flags.skip_test:
                bits.append("Tester skipped (--skip_test).")
            untested = NO_TESTS_WARNING.lower() in tester_summary.lower()
            if not flags.skip_review:
                bits.append("Reviewer PASS.")
            if untested:
                bits.append("WARNING: the tester could not run any tests, so the change is unverified.")
            elif not flags.skip_test:
                bits.append("Tester PASS.")
            head = " ".join(bits)
            return (
                f"{head}\n\n"
                f"Tester summary:\n{tester_summary}\n\n"
                f"Design (excerpt):\n{design_snip}"
            )

        code_test_cycles += 1
        _msg(
            f"Tester FAIL — scheduling another coder pass (tester failures now: {code_test_cycles}/{lim.code_test_max})."
        )
        if code_test_cycles >= lim.code_test_max:
            return (
                f"[code] test/code loop exceeded {lim.code_test_max} cycles.\n"
                f"Last tester output:\n{tester_summary[:1500]}"
            )

        if flags.skip_design:
            _msg("Tester failed with --skip_design: running designer to revise the plan from test output.")

            def designer_after_test_fail(_: str) -> str:
                return (
                    "The tests failed. Write a revised plan that fixes the failures.\n\n"
                    f"USER REQUEST:\n{ask}\n\n"
                    f"PREVIOUS PLAN:\n{designer_summary}\n\n"
                    f"TESTER'S REPORT:\n{tester_summary}"
                )

            ok_td, designer_summary = _parse_or_retry(
                session,
                "designer",
                designer_after_test_fail,
                parse_fails=parse_fails,
                stage="revise plan after tester FAIL (--skip_design mode)",
                lim=lim,
            )
            if not ok_td:
                return (
                    "[code] designer could not produce a plan after tester failure "
                    f"(skip_design recovery).\n{designer_summary[:1500]}"
                )
            tester_feedback = ""
            _msg("Designer updated plan after test failure; re-entering coder with new design.")
        else:
            tester_feedback = tester_summary

        design_review_cycles = 0

    return f"[code] aborted after {lim.code_test_max} test/code cycles (outer guard)."


def describe_repl_load_options() -> str:
    return """REPL extension load options for this file (after the path on the same line):

  --single_lane   When the host exposes fork/delegate hooks, run the ``/code`` pipeline on the
                  current session only (no ``/fork_background`` helper lanes). Ignored if the host
                  is already single-lane.

Same documentation: ``/load`` on this file with ``--help`` or ``-h``, or ``/load info`` on this path.
"""


def _cmd_code(session, rest: str) -> SessionLineResult:
    if not _pipeline_lock.acquire(blocking=False):
        return SessionLineResult(output="[code] Pipeline already running; wait for it to finish.")
    try:
        msg = _run_pipeline(session, rest)
        return SessionLineResult(output=msg)
    except Exception as e:
        return SessionLineResult(output=f"[code] error: {type(e).__name__}: {e}")
    finally:
        _pipeline_lock.release()


def register_repl(session, registry: ReplExtensionRegistry):
    registry.register_help(
        "/code [--skip_design] [--skip_review] [--skip_test] <description> — "
        "designer → coder ↔ reviewer → tester pipeline."
    )
    registry.register_command("code", _cmd_code)
    if _multilane_pipeline_available(session) and "single_lane" not in getattr(
        registry, "load_flags", frozenset()
    ):
        return list(_POST_LOAD_LINES)
    return []
