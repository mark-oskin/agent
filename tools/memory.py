"""Memory tool: the model adds a fact to the memory file ``/memory start`` named.

The toolset is switched on by ``/memory start FILE`` (``extensions/memory.py``) and off by
``/memory stop``; without a file in use the tool says so and writes nothing.
"""

from __future__ import annotations


def memory_write(params: dict) -> str:
    from agentlib import memory as M
    from agentlib.session_context import current_session

    st = M.state_of(current_session())
    if st is None or st.file is None:
        return "memory_write error: no memory file is in use. The user starts one with /memory start FILE."
    raw = ""
    for k in ("fact", "text", "content", "note", "memory", "value"):
        if str((params or {}).get(k) or "").strip():
            raw = str(params[k])
            break
    fact = M.clean_fact(raw)
    if len(fact) < 8:
        return "memory_write error: give the fact as one complete sentence."
    try:
        added = M.append_facts(st.file, [fact])
    except OSError as e:
        return f"memory_write error: could not write {st.file}: {e}"
    if not added:
        return f"Already in {st.file}; nothing was added."
    st.saved += 1
    return f"Saved to {st.file}. It will be there in later conversations."


TOOLSET = {
    "name": "memory",
    "description": "Keep a fact for later conversations, in the memory file /memory start named.",
    "triggers": [],
    "tools": [
        {
            "id": "memory_write",
            "description": (
                "Save one fact to the memory file so that it is known in later conversations. "
                "Call it when the user asks you to remember something, states a preference or a "
                "rule for how to work (\"from now on\", \"always\", \"never\"), or corrects you. "
                "Give the fact as one sentence that makes sense on its own, with exact names, "
                "paths and commands, and call the user \"the user\". Example: memory_write(fact=\"The user wants commit messages "
                "written as one sentence ending with a period.\")"
            ),
            "aliases": ("remember", "save_memory", "memory_save", "memory_add"),
            "parameters_schema": {
                "type": "object",
                "properties": {"fact": {"type": "string", "description": "The fact, as one complete sentence."}},
                "required": ["fact"],
            },
            "handler": memory_write,
            "returns": "A line saying the fact was saved, or why it was not.",
        }
    ],
}
