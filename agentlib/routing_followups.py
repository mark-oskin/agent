"""Follow-up prompts for router edge cases (tool-free first answers, capability asks)."""

from __future__ import annotations

import re
from typing import AbstractSet

from agentlib.tools.routing import preferred_web_search_tool


def _reply_instruction(native: bool, *, web_tool: str = "") -> str:
    if native:
        tool = f"call {web_tool} with a focused query" if web_tool else "call the tool you need"
        return f"If yes, {tool}. If no, reply to the user in plain text with your complete answer."
    tool = (
        f'{{"action":"tool_call","tool":"{web_tool}","parameters":{{"query":"..."}}}}'
        if web_tool
        else '{"action":"tool_call",...}'
    )
    return (
        f"If yes, reply with {tool}. "
        'If no, reply with {"action":"answer","answer":"..."} holding your complete answer.'
    )


def tool_need_review_followup(
    user_query: str,
    proposed_answer: str,
    enabled_tools: AbstractSet[str],
    *,
    native: bool = False,
) -> str:
    """Web-verification check after a tool-free first answer (``agent.web_verification``).

    The model is asked to decide silently and then either search or give the full answer;
    earlier wording led models to put the "is this timeless?" discussion in the answer itself.
    """
    wt = preferred_web_search_tool(enabled_tools) or "search_web"
    return (
        "You answered without using a tool. Before that answer is shown, decide silently: does a "
        "correct answer need current facts from the web (news, prices, who holds a job today, "
        "versions, outages)? When unsure, treat it as yes.\n"
        f"{_reply_instruction(native, web_tool=wt)}\n"
        "Either way, the user must only see the answer to their question, not this check."
    )


def is_self_capability_question(user_query: str) -> bool:
    """Questions about the assistant itself (not third-party facts) — generic web-review misfires."""
    q = (user_query or "").strip().lower()
    if not q:
        return False
    return bool(
        re.search(
            r"\b(what\s+(kind\s+of\s+)?model|which\s+model|what\s+llm|"
            r"who\s+are\s+you|what\s+are\s+you|your\s+capabilities|"
            r"what\s+can\s+you\s+do|what\s+do\s+you\s+support|what\s+tools\s+do\s+you|"
            r"describe\s+yourself|your\s+limitations|"
            r"what\s+kinds?\s+of\s+(outputs?|inputs?)|\binputs?\s+and\s+outputs?)\b",
            q,
        )
    )


def self_capability_followup(user_query: str, proposed_answer: str, *, native: bool = False) -> str:
    """Web-verification check for questions about the assistant itself (no web search needed)."""
    how = (
        "Reply to the user in plain text."
        if native
        else 'Reply with {"action":"answer","answer":"..."}.'
    )
    return (
        "The user is asking about you: which model you are, what you can do, or which tools you "
        "have. Answer that directly from your system instructions and tools; no web search is "
        f"needed, and do not discuss whether one is. {how}"
    )
