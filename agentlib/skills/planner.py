from __future__ import annotations

from typing import AbstractSet, Callable, Optional, Tuple


def skill_plan_steps(
    *,
    user_request: str,
    today_str: str,
    skill_id: str,
    skills_map: dict,
    primary_profile,
    enabled_tools: AbstractSet[str],
    verbose: int,
    system_prompt_override: Optional[str],
    agent_progress: Callable[[str], None],
    call_llm_json_content: Callable[..., str],
    try_json_loads_object: Callable[[str], object],
    parse_workflow_plan_dict: Callable[[str], Optional[dict]],
    scalar_to_int: Callable[[object, int], int],
    scalar_to_str: Callable[[object, str], str],
) -> Tuple[Optional[list], str]:
    """
    If the selected skill declares a workflow, ask the model for a step plan.
    Returns (steps or None, planner_raw_text_or_error).
    """
    # enabled_tools / system_prompt_override are intentionally unused here: the planner
    # is isolated from the main agent and must not see the long tool/JSON contract.
    _ = enabled_tools
    _ = system_prompt_override

    rec = skills_map.get(skill_id) or {}
    wf = (rec.get("workflow") or {}) if isinstance(rec, dict) else {}
    if not isinstance(wf, dict) or not wf:
        return None, "Skill has no workflow."
    planner = (wf.get("planner_prompt") or "").strip()
    if not planner:
        return None, "Skill workflow missing planner_prompt."
    max_steps = scalar_to_int(wf.get("max_steps"), 8)
    if max_steps < 1:
        max_steps = 8
    max_steps = min(max_steps, 20)
    skill_prompt = (rec.get("prompt") or "").strip() if isinstance(rec, dict) else ""
    plan_sys = (
        "You plan work for an assistant that will carry out each step with tools. "
        "You do not do the work yourself.\n"
        "Reply with one JSON object and nothing else, in exactly this shape:\n"
        '{"questions":[],"steps":[{"title":"string","details":"string","success":"string"}]}\n'
        "- steps: the ordered steps, at least 1 and "
        f"at most {max_steps}. title is a short name, details says what to do, "
        "success says how to tell the step is done.\n"
        "- questions: things you would ask the user; use [] if there are none.\n"
    )
    if skill_prompt:
        plan_sys += "\n--- Skill context ---\n" + skill_prompt + "\n"
    plan_sys += (
        "\n--- Planner instructions ---\n"
        + planner
        + f"\n\nContext: today's date (system clock) is {today_str}.\n"
        "If the request is vague, list questions and still give a best-guess plan.\n"
        "Match the plan to the size of the request: something that can be done in one go is a "
        "plan with exactly one step. Never add a step that only checks, restates or presents "
        "an earlier step."
    )
    user_body = user_request
    msgs: list = [
        {"role": "system", "content": plan_sys},
        {"role": "user", "content": user_body},
    ]
    agent_progress("Planning workflow (model)…")
    raw = call_llm_json_content(msgs, primary_profile, verbose=verbose)
    err0 = try_json_loads_object(raw)
    if isinstance(err0, dict) and err0.get("_call_error"):
        return None, str(err0.get("_call_error") or "Planner call failed.")
    plan_obj = parse_workflow_plan_dict(raw)
    if plan_obj is None and (raw or "").strip():
        repair = (
            "Your last reply was not a valid plan. Reply with one JSON object that has a non-empty "
            "\"steps\" array of {title, details, success} objects, and nothing else. Your last reply was:\n"
        )
        cap = 3200
        repair += (raw[:cap] + ("…" if len(raw) > cap else ""))
        msgs2 = list(msgs) + [{"role": "user", "content": repair}]
        agent_progress("Re-asking model for valid step plan…")
        raw2 = call_llm_json_content(msgs2, primary_profile, verbose=verbose)
        err1 = try_json_loads_object(raw2)
        if isinstance(err1, dict) and err1.get("_call_error"):
            return None, str(err1.get("_call_error") or "Planner retry failed.")
        plan_obj = parse_workflow_plan_dict(raw2)
        if plan_obj is not None:
            raw = raw2
    if plan_obj is None:
        return None, raw
    steps = plan_obj.get("steps")
    if not isinstance(steps, list) or not steps:
        return None, raw
    out_steps = []
    for st in steps:
        if not isinstance(st, dict):
            continue
        title = scalar_to_str(st.get("title"), "").strip()
        details = scalar_to_str(st.get("details"), "").strip()
        success = scalar_to_str(st.get("success"), "").strip()
        if not title:
            continue
        out_steps.append({"title": title, "details": details, "success": success})
        if len(out_steps) >= max_steps:
            break
    return out_steps or None, raw

