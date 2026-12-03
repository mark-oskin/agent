"""/set, /show, /reset and the noun commands (/tools, /prompt, /skill): one grammar,
one name per setting, and settings that extensions add."""

from __future__ import annotations

import pytest

from agentlib import settings as settings_mod
from agentlib.repl.complete import complete_repl_candidates
from agentlib.repl_extensions import ReplExtensionRegistry
from agentlib.settings_commands import MANAGED_SETTINGS, setting_names
from tests.harness import build_test_app, build_test_session


@pytest.fixture
def run(monkeypatch, tmp_path):
    _app, session = build_test_session(monkeypatch, verbose=0, prefs_path=str(tmp_path / "p.json"))

    def _run(line: str) -> str:
        return session.execute_line(line).get("output") or ""

    _run.session = session
    return _run


def test_every_setting_has_a_description_and_one_name():
    names = settings_mod.all_setting_names()
    assert set(names) == set(settings_mod.SETTING_HELP)
    assert len(names) == len(set(names))
    for name in names:
        assert settings_mod.setting_name(*settings_mod.resolve_setting_name(name)) == name
    assert set(MANAGED_SETTINGS) <= set(names)
    assert set(settings_mod.SETTING_CHOICES) <= set(names)


def test_every_setting_round_trips_through_set_and_show(run):
    """Whatever /show prints for a setting, /set accepts back."""
    for name in setting_names(run.session):
        if name in ("model", "reviewer"):
            continue
        shown = run(f"/show {name}").split("\n")[0]
        value = shown.split(" = ", 1)[1].split("   ")[0].strip()
        if value == "":
            continue  # empty text settings have nothing to pass
        out = run(f"/set {name} '{value}'")
        assert out.startswith(f"{name} = ") or "verbose level" in out, (name, out)


def test_extension_settings_work_like_any_other(run):
    registry = ReplExtensionRegistry(run.session, "/x/pipe.py")
    registry.register_settings(
        "pipe", {"tries": 3, "command": ""}, help={"tries": "Times to try before giving up."}
    )
    assert "pipe.tries = 3" in run("/show pipe")
    assert "Times to try before giving up." in run("/show pipe.tries")
    assert "pipe.tries" in run("/show all")
    assert "pipe.tries = 5" in run("/set pipe.tries 5")
    assert "pipe.tries = 5" in run("/show")  # differs from the extension's default
    assert "whole number" in run("/set pipe.tries lots")
    assert "unknown setting pipe.typo" in run("/set pipe.typo 1")
    assert "pipe.tries = 3" in run("/reset pipe.tries")
    assert "pipe.tries" not in run("/show")
    assert "pipe.tries" in complete_repl_candidates(run.session, "/set pipe.", 10)


def test_an_extension_cannot_replace_a_built_in_command(run):
    registry = ReplExtensionRegistry(run.session, "/x/ext.py")
    with pytest.raises(ValueError, match="built-in command"):
        registry.register_command("save", lambda session, rest: None)
    registry.register_command("mine", lambda session, rest: None)
    assert "/mine" in run.session._repl_extension_commands


def test_the_code_extension_declares_its_settings(run):
    import extensions.code as code_ext

    code_ext.register_repl(run.session, ReplExtensionRegistry(run.session, code_ext.__file__))
    assert "code_pipeline.fix_attempts_max = 3" in run("/show code_pipeline")
    run("/set code_pipeline.fix_attempts_max 7")
    assert code_ext._config(run.session).fix_attempts_max == 7


def test_prompt_commands(run, tmp_path):
    session = run.session
    assert "built-in" in run("/prompt show")
    assert "System prompt set" in run("/prompt set Answer in one word.")
    assert session.session_system_prompt == "Answer in one word."
    assert "Answer in one word." in run("/prompt show")
    out_file = tmp_path / "saved_prompt.txt"
    run(f"/prompt save {out_file}")
    assert "Answer in one word." in out_file.read_text(encoding="utf-8")
    src = tmp_path / "p.txt"
    src.write_text("From a file.", encoding="utf-8")
    assert "loaded" in run(f"/prompt file {src}")
    assert session.session_system_prompt == "From a file."
    assert "reset" in run("/prompt reset")
    assert session.session_system_prompt is None
    assert "pinned" in run("/prompt pin")
    assert session.session_system_prompt
    assert "Usage:" in run("/prompt") and "Usage:" in run("/prompt frobnicate")


def test_skill_commands(run):
    session = run.session
    assert session.skill_in_use() == "coding"  # the skill setting's default
    assert "* coding" in run("/skill") and "  concise" in run("/skill list")
    assert "Skill 'coding' (in use)" in run("/skill show")

    assert "Using skill 'concise'" in run("/skill use concise")
    assert session.skill_in_use() == "concise"
    assert session.system_prompt_for_turn().endswith(session.skills_map["concise"]["prompt"])
    assert session.session_system_prompt is None  # a skill is not a prompt override; /save skips it
    assert "with skill 'concise'" in run("/prompt show")
    assert "Did you mean concise" in run("/skill use concis")

    assert "No skill in use" in run("/skill off")
    assert session.skill_in_use() is None and session.system_prompt_for_turn() is None
    assert "No skill in use" in run("/skill show")
    assert "Workflow: plans up to 6 steps" in run("/skill show git")

    # The setting is what sessions start with; a session that chose for itself keeps its choice.
    assert "skill = teacher" in run("/set skill teacher")
    assert session.skill_in_use() is None
    session.session_skill = None
    assert session.skill_in_use() == "teacher"
    assert "No skill named 'nope'" in run("/set skill nope")
    assert "skill = off" in run("/set skill off") and session.skill_in_use() is None
    run("/reset skill")
    assert session.skill_in_use() == "coding"

    assert "Loaded" in run("/skill reload")
    assert "Usage:" in run("/skill frobnicate") and "Usage: /skill run" in run("/skill run git")
    assert "Use /skill run git REQUEST" in run("/skill git commit my work")
    assert "/skill reuse is gone" in run("/skill reuse again")


def test_a_custom_prompt_keeps_the_skill_and_pin_freezes_both(run):
    session = run.session
    run("/prompt set You are a pirate.")
    assert session.system_prompt_for_turn() == (
        "You are a pirate.\n\n" + session.skills_map["coding"]["prompt"]
    )
    run("/prompt pin")
    assert session.skill_in_use() is None  # now part of the pinned text, not added twice
    assert session.system_prompt_for_turn().count(session.skills_map["coding"]["prompt"]) == 1


def test_skill_run_applies_the_skill_to_one_request(run, monkeypatch):
    session = run.session
    seen = {}
    monkeypatch.setattr(
        session, "_prepare_agent_turn_messages",
        lambda req, *a, **kw: seen.update(req=req, **kw) or ("SYS", req),
    )
    monkeypatch.setattr("agentlib.session.run_agent_conversation_turn", lambda *a, **k: (True, "done"))
    run("/skill run teacher explain recursion")
    assert seen["req"] == "explain recursion"
    assert seen["skill_suffix"] == session.skills_map["teacher"]["prompt"]
    assert seen["system_instruction_override"].endswith(session.skills_map["coding"]["prompt"])
    # The skill already in use for the session is not sent a second time.
    run("/skill run coding fix it")
    assert seen["skill_suffix"] == ""


def test_removed_commands_point_to_their_replacement(run, capsys):
    for line, new in (("/template list", "/skill list"), ("/use-skill git x", "/skill run"), ("/use-skills x", "/skill auto")):
        run(line)
        assert new in capsys.readouterr().out, line


def test_tab_completion_offers_names_then_values(run):
    session = run.session
    assert "streaming" in complete_repl_candidates(session, "/set str", 8)
    assert complete_repl_candidates(session, "/set streaming o", 16) == ["on", "off"]
    assert complete_repl_candidates(session, "/set thinking m", 15) == ["medium"]
    assert "max_agent_steps" in complete_repl_candidates(session, "/reset max_a", 11)
    assert "mcp_enabled" not in complete_repl_candidates(session, "/set mcp", 8)  # owned by /mcp
    assert "enable" in complete_repl_candidates(session, "/tools e", 8)
    assert "read_file" in complete_repl_candidates(session, "/tools disable read_", 20)
    assert "concise" in complete_repl_candidates(session, "/skill use c", 12)
    assert "run" in complete_repl_candidates(session, "/skill r", 8)
    assert complete_repl_candidates(session, "/set skill of", 13) == ["off"]
    assert "teacher" in complete_repl_candidates(session, "/set skill te", 13)


def test_unknown_names_in_the_prefs_file_are_reported_once(monkeypatch, capsys):
    app = build_test_app(monkeypatch)
    old = {"agent": {"stream_assistant": False, "streaming": False}}
    app.apply_prefs(old)
    app.apply_prefs(old)
    err = capsys.readouterr().err
    assert err.count("agent.stream_assistant") == 1
    assert app.settings.get_bool(("agent", "streaming"), True) is False
