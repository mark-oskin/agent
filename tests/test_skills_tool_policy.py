"""Skill trigger matching and per-turn tool allowlists."""

from agentlib.skills.selection import match_skill_detail


def test_short_skill_trigger_does_not_match_inside_mcp():
    skills = {
        "python": {
            "triggers": ["py", "python"],
            "tools": ["call_python"],
        }
    }
    sid, _ = match_skill_detail("use the MCP get_headers tool", skills)
    assert sid is None
    sid2, _ = match_skill_detail("write a py script", skills)
    assert sid2 == "python"


def test_grounded_cli_trigger_matches_how_do_i_use():
    skills = {
        "grounded_cli": {
            "triggers": ["how do i use"],
            "tools": ["run_command", "read_file"],
        }
    }
    sid, tr = match_skill_detail("How do I use get_headers for my inbox?", skills)
    assert sid == "grounded_cli"
    assert tr == "how do i use"


def test_match_skill_for_turn_off_by_default(monkeypatch):
    from tests.harness import build_test_session

    _app, sess = build_test_session(monkeypatch)
    sid, tr = sess._match_skill_for_turn("How do I use get_headers for my inbox?")
    assert sid is None and tr is None


def test_match_skill_for_turn_when_enabled(monkeypatch):
    from tests.harness import build_test_session

    _app, sess = build_test_session(monkeypatch)
    sess._match_skill_detail = match_skill_detail
    sess.settings.set(("agent", "skill_auto_match_triggers"), True)
    sid, tr = sess._match_skill_for_turn("How do I use get_headers for my inbox?")
    assert sid == "grounded_cli"
    assert tr == "how do i use"


def test_bundled_skills_and_templates_are_consistent():
    """Bundled skills must not name tools that no longer exist, and templates must suit both modes."""
    import os

    from agentlib import prompt_templates_io
    from agentlib.skills.loader import load_skills_from_dir
    from agentlib.tools.routing import CORE_TOOL_ENTRIES

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    known = {tid for tid, _l, _a in CORE_TOOL_ENTRIES}
    skills = load_skills_from_dir(os.path.join(root, "skills"))
    assert skills
    for sid, rec in skills.items():
        assert set(rec.get("tools") or ()) <= known, sid
        assert len(rec["prompt"]) < 3500, sid
        # Single common words fire on unrelated requests under substring matching.
        assert not {"status", "log", "diff", "test", "build", "example", "function", "class"} & set(rec["triggers"]), sid
    templates = prompt_templates_io.load_prompt_templates_from_dir(os.path.join(root, "prompt_templates"))
    assert "coding" in templates
    for name, t in templates.items():
        assert "JSON" not in t.get("text", ""), name
