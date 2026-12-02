"""Unit tests for ``extensions/code.py`` verdict parsing and fork post-load lines."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from agentlib.repl_extensions import ReplExtensionRegistry
from agentlib.settings import AgentSettings
from agentlib.tui_parse import parse_fork_background_command

_EXT = Path(__file__).resolve().parent.parent / "extensions" / "code.py"


@pytest.fixture(scope="module")
def code_ext():
    spec = importlib.util.spec_from_file_location("code_ext_under_test", _EXT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_pipeline_verdict_pass(code_ext):
    text = """Hello
---PIPELINE---
VERDICT: PASS
SUMMARY: all good
---END---
tail"""
    assert code_ext.parse_pipeline_verdict(text) == (True, "all good")


def test_parse_pipeline_verdict_fail(code_ext):
    text = """---PIPELINE---
VERDICT: FAIL
SUMMARY: broken
---END---"""
    assert code_ext.parse_pipeline_verdict(text) == (False, "broken")


def test_parse_pipeline_verdict_last_block_wins(code_ext):
    text = """---PIPELINE---
VERDICT: FAIL
SUMMARY: first
---END---
more
---PIPELINE---
VERDICT: PASS
SUMMARY: second
---END---"""
    assert code_ext.parse_pipeline_verdict(text) == (True, "second")


def test_parse_pipeline_verdict_none(code_ext):
    assert code_ext.parse_pipeline_verdict("no block here") is None
    assert code_ext.parse_pipeline_verdict("") is None


def test_post_load_fork_lines_parse_as_single_command(code_ext):
    """Regression: coder boot must parse (apostrophe in designer's; naive shlex.quote breaks on first ")."""
    for ln in code_ext._POST_LOAD_LINES:
        r = parse_fork_background_command(ln)
        assert r is not None, ln[:120]
        name, cmds = r
        assert name in ("designer", "coder", "reviewer", "tester")
        assert len(cmds) == 1, (name, len(cmds))


def test_pipeline_limits_reads_extensions_prefs(code_ext):
    class _S:
        settings: AgentSettings

    s = _S()
    s.settings = AgentSettings.defaults()
    s.settings.extensions_set_kv("code_pipeline", "code_test_max", "2")
    lim = code_ext._pipeline_limits(s)
    assert lim.code_test_max == 2
    assert lim.design_review_max >= 1


def test_parse_pipeline_verdict_preserves_multiline_summary(code_ext):
    text = """---PIPELINE---
VERDICT: PASS
SUMMARY: line one
  spaced  
line three
---END---"""
    v, s = code_ext.parse_pipeline_verdict(text)
    assert v is True
    assert "line one" in s
    assert "spaced" in s
    assert "line three" in s
    assert "\n" in s


def test_parse_verdict_is_lenient(code_ext):
    v = code_ext.parse_pipeline_verdict
    assert v("I changed a.py.\n\nVERDICT: PASS\nSUMMARY: changed a.py") == (True, "changed a.py")
    assert v("**Verdict:** fail\n**Summary:** tests broke") == (False, "tests broke")
    assert v("VERDICT: PASS\nall three tests pass") == (True, "all three tests pass")
    # No summary after the verdict: fall back to the reply text before it.
    assert v("Edited a.py and ran pytest.\nVERDICT: PASS") == (True, "Edited a.py and ran pytest.")
    assert v("the verdict is unclear") is None


def test_retry_nudge_is_short_and_states_the_format(code_ext):
    n = code_ext._retry_nudge("some prior text")
    assert "VERDICT: PASS or FAIL" in n and "did not end with a VERDICT" in n
    assert "JSON" not in n and len(n) < 400
    assert "without a reply" in code_ext._retry_nudge("")


def test_step_prompts_have_no_json_or_wrapper_talk(code_ext):
    class S:
        session_cwd = ""

    for role in ("designer", "coder", "reviewer", "tester"):
        p = code_ext._step_prompt(S(), role, "TASK_TEXT")
        assert "TASK_TEXT" in p and p.startswith(f"You are the {role}")
        assert p.count("VERDICT: PASS or FAIL") == 1
        assert "JSON" not in p and "---PIPELINE---" not in p and '"action"' not in p
    assert code_ext.NO_TESTS_WARNING in code_ext._step_prompt(S(), "tester", "t")


def _lane_session(dl):
    class S:
        python_fork_background_agent = staticmethod(lambda *_a, **_k: {"type": "fork", "ok": True})
        python_delegate_line = staticmethod(dl)
        settings = AgentSettings.defaults()
        session_cwd = ""

    return S()


def test_parse_or_retry_nudges_when_substantial_reply_has_no_verdict(code_ext):
    calls: list[str] = []

    def dl(role, cmd):
        calls.append(cmd)
        if len(calls) == 1:
            return {"type": "turn", "answer": "x" * 220}
        return {"type": "turn", "answer": "VERDICT: PASS\nSUMMARY: fixed\n"}

    s = _lane_session(dl)
    pf = [0]
    ok, summary = code_ext._parse_or_retry(
        s, "coder", lambda _prev: "BASE_TASK", parse_fails=pf, stage="unit", lim=code_ext._pipeline_limits(s)
    )
    assert (ok, summary) == (True, "fixed")
    assert pf[0] == 0
    assert "BASE_TASK" in calls[0]
    # The retry is a short nudge; the task is already in the conversation.
    assert "BASE_TASK" not in calls[1] and "did not end with a VERDICT" in calls[1]


def test_parse_or_retry_short_reply_increments_parse_fails(code_ext):
    calls: list[str] = []

    def dl(role, cmd):
        calls.append(cmd)
        return {"type": "turn", "answer": "short"}

    s = _lane_session(dl)
    lim = code_ext._pipeline_limits(s)
    assert (lim.code_test_max, lim.design_review_max, lim.inner_round_max) == (3, 3, 2)
    pf = [0]
    ok, _ = code_ext._parse_or_retry(s, "designer", lambda _p: "ASK", parse_fails=pf, stage="unit", lim=lim)
    assert ok is False
    assert pf[0] == 2 and len(calls) == 2


def test_parse_or_retry_nudges_when_first_reply_empty(code_ext):
    calls: list[str] = []

    def dl(role, cmd):
        calls.append(cmd)
        if len(calls) == 1:
            return {"type": "turn", "answer": ""}
        return {"type": "turn", "answer": "VERDICT: PASS\nSUMMARY: ok\n"}

    s = _lane_session(dl)
    ok, _ = code_ext._parse_or_retry(
        s, "coder", lambda _prev: "BASE_TASK", parse_fails=[0], stage="unit", lim=code_ext._pipeline_limits(s)
    )
    assert ok is True and len(calls) == 2
    assert "without a reply" in calls[1]


def test_multilane_pipeline_available_requires_both_hooks(code_ext):
    class _ForkOnly:
        python_fork_background_agent = lambda *_a, **_k: None
        python_delegate_line = None

    class _DelOnly:
        python_fork_background_agent = None
        python_delegate_line = lambda *_a, **_k: None

    class _Both:
        python_fork_background_agent = lambda *_a, **_k: None
        python_delegate_line = lambda *_a, **_k: None

    assert not code_ext._multilane_pipeline_available(_ForkOnly())
    assert not code_ext._multilane_pipeline_available(_DelOnly())
    assert code_ext._multilane_pipeline_available(_Both())


def test_delegate_single_lane_uses_execute_line(code_ext):
    calls: list[str] = []

    def el(line: str, emit=None):
        calls.append(line)
        return {
            "type": "turn",
            "answer": "---PIPELINE---\nVERDICT: PASS\nSUMMARY: step\n---END---\n",
        }

    class S:
        python_fork_background_agent = None
        python_delegate_line = None
        execute_line = staticmethod(el)
        settings = AgentSettings.defaults()

    out = code_ext._delegate(S(), "designer", "  prompt  ")
    assert "PIPELINE" in out
    assert calls == ["prompt"]


def test_register_repl_post_load_empty_without_multilane(code_ext):
    class S:
        settings = AgentSettings.defaults()
        python_fork_background_agent = None
        python_delegate_line = None

        def _repl_register_extension_command(self, key, handler, *, complete=None):
            self._cmd = (key, handler)

    s = S()
    reg = ReplExtensionRegistry(session=s, script_path=str(_EXT))
    post = code_ext.register_repl(s, reg)
    assert post == []


def test_register_repl_post_load_fork_lines_when_multilane(code_ext):
    class S:
        settings = AgentSettings.defaults()
        python_fork_background_agent = staticmethod(lambda *_a, **_k: {"type": "fork", "ok": True})
        python_delegate_line = staticmethod(lambda *_a, **_k: {"type": "turn", "answer": ""})

        def _repl_register_extension_command(self, key, handler, *, complete=None):
            pass

    s = S()
    reg = ReplExtensionRegistry(session=s, script_path=str(_EXT))
    post = code_ext.register_repl(s, reg)
    assert isinstance(post, list)
    assert len(post) == len(code_ext._POST_LOAD_LINES)


def test_register_repl_single_lane_skips_fork_lines_even_when_multilane(code_ext):
    class S:
        settings = AgentSettings.defaults()
        python_fork_background_agent = staticmethod(lambda *_a, **_k: {"type": "fork", "ok": True})
        python_delegate_line = staticmethod(lambda *_a, **_k: {"type": "turn", "answer": ""})

        def _repl_register_extension_command(self, key, handler, *, complete=None):
            pass

    s = S()
    reg = ReplExtensionRegistry(session=s, script_path=str(_EXT), load_flags=frozenset({"single_lane"}))
    post = code_ext.register_repl(s, reg)
    assert post == []


def test_delegate_multilane_uses_execute_line_when_single_lane_flag(code_ext):
    calls: list[tuple] = []

    def el(line: str, emit=None):
        calls.append(("el", line[:50]))
        return {"type": "turn", "answer": "via_execute"}

    class S:
        settings = AgentSettings.defaults()
        python_fork_background_agent = staticmethod(lambda *_a, **_k: {"ok": True})

        def python_delegate_line(self, role, text):
            calls.append(("dl", role, text[:20]))
            return {"type": "turn", "answer": "via_delegate"}

        execute_line = staticmethod(el)
        repl_code_extension_single_lane = True

    out = code_ext._delegate(S(), "designer", "prompt")
    assert out == "via_execute"
    assert calls and calls[0][0] == "el"
    verdict = "VERDICT: PASS\nSUMMARY: ok\n"
    calls: list[str] = []

    def el(line: str, emit=None):
        calls.append(line)
        return {"type": "turn", "answer": verdict}

    class S:
        settings = AgentSettings.defaults()
        session_cwd = "/tmp"
        python_fork_background_agent = None
        python_delegate_line = None
        execute_line = staticmethod(el)

    msg = code_ext._run_pipeline(S(), "add a small feature")
    assert "Pipeline complete" in msg
    assert len(calls) == 4


def test_parse_code_rest_empty(code_ext):
    f, ask = code_ext._parse_code_rest("")
    assert ask == ""
    assert not any(f)


def test_parse_code_rest_flags_and_ask(code_ext):
    f, ask = code_ext._parse_code_rest("  --skip_design   --skip_test  fix login  ")
    assert f.skip_design and f.skip_test and not f.skip_review
    assert ask == "fix login"


def test_parse_code_rest_all_flags_order_independent_for_ask(code_ext):
    f, ask = code_ext._parse_code_rest("--skip_review --skip_design do thing")
    assert f.skip_design and f.skip_review and not f.skip_test
    assert ask == "do thing"


def test_parse_code_rest_unknown_token_stops_flags(code_ext):
    f, ask = code_ext._parse_code_rest("--skip_design --not_a_flag rest")
    assert f.skip_design
    assert ask == "--not_a_flag rest"


def test_run_pipeline_single_lane_skip_all_but_coder(code_ext):
    verdict = "VERDICT: PASS\nSUMMARY: ok\n"
    calls: list[str] = []

    def el(line: str, emit=None):
        calls.append(line)
        return {"type": "turn", "answer": verdict}

    class S:
        settings = AgentSettings.defaults()
        session_cwd = "/tmp"
        python_fork_background_agent = None
        python_delegate_line = None
        execute_line = staticmethod(el)

    msg = code_ext._run_pipeline(S(), "--skip_design --skip_review --skip_test only coder runs")
    assert "Pipeline complete" in msg
    assert len(calls) == 1


def test_git_repo_snapshot_empty_cwd(code_ext):
    class S:
        session_cwd = ""

    assert code_ext._git_repo_snapshot_blurb(S()) == ""


def test_git_repo_snapshot_non_repo_directory(code_ext, tmp_path):
    class S:
        session_cwd = str(tmp_path)

    blur = code_ext._git_repo_snapshot_blurb(S())
    assert "Orchestrator repo snapshot (git)" in blur
    assert "not a git repository" in blur.lower() or "not under git" in blur.lower()


def test_git_repo_snapshot_populated_repo(code_ext, tmp_path):
    import subprocess

    try:
        subprocess.run(["git", "--version"], check=True, capture_output=True, timeout=5)
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        import pytest

        pytest.skip("git not installed")

    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True, timeout=10)
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.email", "test@test.t"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.name", "test"],
        check=True,
        capture_output=True,
    )
    (tmp_path / "f.txt").write_text("v1\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "f.txt"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-m", "c1"], check=True, capture_output=True)
    (tmp_path / "f.txt").write_text("v2\n")

    class S:
        session_cwd = str(tmp_path)

    blur = code_ext._git_repo_snapshot_blurb(S())
    assert "git status" in blur.lower()
    assert "f.txt" in blur


def _single_lane(replies):
    calls: list[str] = []
    it = iter(replies)

    def el(line: str, emit=None):
        calls.append(line)
        return {"type": "turn", "answer": next(it)}

    class S:
        settings = AgentSettings.defaults()
        session_cwd = ""
        python_fork_background_agent = None
        python_delegate_line = None
        execute_line = staticmethod(el)

    return S(), calls


def test_request_keeps_its_line_breaks(code_ext):
    f, ask = code_ext._parse_code_rest("--skip_test add this:\n    def f():\n        return 1")
    assert f.skip_test and ask == "add this:\n    def f():\n        return 1"
    s, calls = _single_lane(["VERDICT: PASS\nSUMMARY: ok"])
    code_ext._run_pipeline(s, "--skip_design --skip_review --skip_test add this:\n    def f():\n        return 1")
    assert "    def f():\n        return 1" in calls[0]


def test_no_tests_passes_with_warning(code_ext):
    ok = "VERDICT: PASS\nSUMMARY: ok"
    s, calls = _single_lane([ok, ok, ok, "VERDICT: PASS\nSUMMARY: WARNING: no tests were run. No test suite found."])
    msg = code_ext._run_pipeline(s, "add a feature")
    assert "Pipeline complete" in msg and "WARNING" in msg and "unverified" in msg
    assert "Tester PASS" not in msg
    assert len(calls) == 4


def test_tester_fail_reruns_coder_with_feedback_and_stops_at_limit(code_ext):
    ok = "VERDICT: PASS\nSUMMARY: ok"
    bad = "VERDICT: FAIL\nSUMMARY: test_x failed: boom"
    # designer, then (coder, reviewer, tester-fail) x3
    s, calls = _single_lane([ok] + [ok, ok, bad] * 3)
    msg = code_ext._run_pipeline(s, "add a feature")
    assert "exceeded 3 cycles" in msg and "boom" in msg
    assert len(calls) == 10
    assert "test_x failed: boom" in calls[4]  # second coder pass sees the tester's report
