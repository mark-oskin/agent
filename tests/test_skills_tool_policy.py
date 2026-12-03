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


def test_bundled_skills_are_consistent():
    """Bundled skills must not name tools that no longer exist, and must suit both tool-call modes."""
    import os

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
    assert "coding" in skills and "git" in skills
    for sid, rec in skills.items():
        assert rec["description"] and rec["prompt"], sid
        if not rec.get("workflow"):
            # A skill meant to stay on for a session must not talk about the reply format.
            assert "JSON" not in rec["prompt"], sid


def test_a_skill_without_triggers_is_never_matched_by_its_name():
    assert match_skill_detail("help with coding please", {"coding": {"triggers": []}}) == (None, None)


def test_the_users_skills_are_added_to_the_shipped_ones(tmp_path):
    import os

    from agentlib.skills.loader import load_skills

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    (tmp_path / "mine.json").write_text('{"description": "d", "prompt": "Be terse."}')
    (tmp_path / "git.json").write_text('{"description": "my git", "prompt": "Mine."}')
    skills = load_skills(os.path.join(root, "skills"), str(tmp_path))
    assert skills["mine"]["prompt"] == "Be terse." and skills["mine"]["triggers"] == []
    assert skills["git"]["description"] == "my git"  # a same-named file of the user's wins
    assert "coding" in skills
