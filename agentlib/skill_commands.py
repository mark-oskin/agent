"""The ``/skill`` command.

A skill is a named set of instructions (a JSON file with a description and a prompt) that is
added after the system prompt. One can be in use for the whole session (``/skill use``, or the
``skill`` setting for new sessions), and one can be applied to a single request
(``/skill run``, ``/skill auto``), where its optional workflow also runs: the model first
plans steps, then carries them out one at a time.
"""

from __future__ import annotations

import difflib
from typing import TYPE_CHECKING, Optional

from agentlib.settings_commands import SAVE_HINT, _locked, _out

if TYPE_CHECKING:
    from agentlib.session import AgentSession, SessionLineResult

SKILL_USAGE = (
    "Usage:\n"
    "  /skill list                the skills\n"
    "  /skill show [NAME]         one skill (default: the one in use)\n"
    "  /skill use NAME            use a skill for the rest of this session\n"
    "  /skill off                 use no skill in this session\n"
    "  /skill run NAME REQUEST    answer one request with a skill, running its workflow\n"
    "  /skill auto REQUEST        the same, with the model choosing the skill\n"
    "  /skill reload              read the skill files again\n"
    "The skill new sessions start with is a setting: /set skill NAME (or off)."
)

#: Verbs that start a model turn; ``session_command`` refuses these.
SKILL_RUN_VERBS = ("run", "auto")


def unknown_skill_text(session: "AgentSession", name: str) -> str:
    close = difflib.get_close_matches(name, sorted(session.skills_map), n=3, cutoff=0.6)
    hint = f" Did you mean {', '.join(close)}?" if close else " /skill list shows them."
    return f"No skill named {name!r}.{hint}"


def _list_text(session: "AgentSession") -> str:
    if not session.skills_map:
        return "(no skills)"
    in_use = session.skill_in_use()
    width = max(len(n) for n in session.skills_map)
    rows = []
    for name in sorted(session.skills_map):
        rec = session.skills_map.get(name) or {}
        mark = "*" if name == in_use else " "
        steps = "  [workflow]" if rec.get("workflow") else ""
        rows.append(f"{mark} {name.ljust(width)}  {(rec.get('description') or '').strip()}{steps}")
    rows.append("")
    rows.append(f"* in use: {in_use}" if in_use else "No skill in use.")
    return "\n".join(rows)


def _show_text(session: "AgentSession", name: str) -> str:
    rec = session.skills_map.get(name) or {}
    lines = [f"Skill {name!r}" + (" (in use)" if name == session.skill_in_use() else "")]
    if rec.get("description"):
        lines.append(rec["description"])
    if rec.get("triggers"):
        lines.append("Triggers: " + ", ".join(rec["triggers"]))
    if rec.get("tools"):
        lines.append("Tools: " + ", ".join(str(t) for t in rec["tools"]))
    wf = rec.get("workflow") or {}
    if wf:
        lines.append(f"Workflow: plans up to {wf.get('max_steps', 8)} steps (with /skill run and /skill auto)")
    if rec.get("path"):
        lines.append(f"File: {rec['path']}")
    lines.append("")
    lines.append((rec.get("prompt") or "").strip() or "(no prompt text)")
    return "\n".join(lines)


def cmd_skill(session: "AgentSession", line: str) -> "SessionLineResult":
    parts = line.strip().split(None, 2)
    verb = parts[1].lower() if len(parts) > 1 else "list"
    rest = parts[2].strip() if len(parts) > 2 else ""

    if verb == "list" and not rest:
        return _out(_list_text(session))
    if verb == "show":
        name = rest or session.skill_in_use() or ""
        if not name:
            return _out("No skill in use. /skill show NAME shows one.")
        if name not in session.skills_map:
            return _out(unknown_skill_text(session, name))
        return _out(_show_text(session, name))
    if verb == "use" and rest:
        blocked = _locked(session)
        if blocked:
            return blocked
        if rest not in session.skills_map:
            return _out(unknown_skill_text(session, rest))
        session.session_skill = rest
        return _out(
            f"Using skill {rest!r} for this session. "
            f"(/set skill {rest} makes it the skill new sessions start with.)"
        )
    if verb == "off" and not rest:
        blocked = _locked(session)
        if blocked:
            return blocked
        session.session_skill = ""
        return _out("No skill in use for this session.")
    if verb == "reload" and not rest:
        blocked = _locked(session)
        if blocked:
            return blocked
        session.skills_map = session.reload_skills()
        return _out(f"Loaded {len(session.skills_map)} skills.")
    if verb == "run":
        bits = rest.split(None, 1)
        if len(bits) < 2:
            return _out("Usage: /skill run NAME REQUEST")
        name, request = bits[0], bits[1].strip()
        if name not in session.skills_map:
            return _out(unknown_skill_text(session, name))
        session._run_with_selected_skill(request, name, rationale="")
        return _out("")
    if verb == "auto":
        if not rest:
            return _out("Usage: /skill auto REQUEST")
        name, why = session._ml_select_skill_id(
            rest, session.skills_map, primary_profile=session.primary_profile, verbose=session.verbose
        )
        if not name:
            return _out(f"No skill chosen. {why}".strip())
        session._run_with_selected_skill(rest, name, rationale=why)
        return _out("")
    if verb == "reuse":
        return _out("/skill reuse is gone. Use /skill run NAME REQUEST, or /skill use NAME to keep a skill on.")
    if verb in session.skills_map and rest:
        return _out(f"Use /skill run {verb} REQUEST.")
    return _out(SKILL_USAGE)


def validate_skill_setting(session: "AgentSession", value: str) -> Optional[str]:
    """Error text when ``value`` is not ``off`` or the name of a skill."""
    v = (value or "").strip()
    if v.lower() == "off" or v in session.skills_map:
        return None
    return unknown_skill_text(session, v) + " The value can also be off."


__all__ = ["SAVE_HINT", "SKILL_RUN_VERBS", "SKILL_USAGE", "cmd_skill", "validate_skill_setting"]
