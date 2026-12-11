"""Agent system vs user message split for LLM API calls."""

from __future__ import annotations

from agentlib import prompts

_JSON_SHAPE = '"action":"tool_call"'


def _system(**kw):
    args = dict(
        today_str="2026-05-18 (Monday)",
        second_opinion=False,
        cloud=False,
        primary_profile=None,
        reviewer_ollama_model=None,
        reviewer_hosted_profile=None,
        enabled_tools=frozenset(),
        system_instruction_override=None,
        skill_suffix=None,
        ollama_model="test:latest",
        hosted_review_ready=lambda *_a, **_k: False,
    )
    args.update(kw)
    return prompts.build_agent_system_message(**args)


def test_interactive_turn_user_content_is_what_the_user_typed():
    assert prompts.interactive_turn_user_content("What is 2+2?") == "What is 2+2?"
    assert prompts.interactive_turn_user_content(" next ", continuation=True) == "next"


def test_native_system_message_has_no_json_protocol_and_no_tool_list():
    system = _system(
        enabled_tools=frozenset({"search_web", "grep", "use_git"}),
        tool_call_mode="native",
        cwd="/work/proj",
    )
    assert system.startswith(prompts.NATIVE_SYSTEM_INSTRUCTIONS)
    assert "JSON" not in system and _JSON_SHAPE not in system and '"action"' not in system
    # Tools are described by the native schemas only; nothing names them in the prompt.
    for tid in ("search_web", "grep", "use_git", "session_command", "agent_ask", "browser_"):
        assert tid not in system
    assert "2026-05-18" in system
    assert "Working directory: /work/proj" in system
    assert "'test:latest'" in system


def test_native_system_message_is_small():
    system = _system(enabled_tools=frozenset({"search_web", "read_file"}), cwd="/w")
    assert len(system) < 2000


def test_json_system_message_lists_only_enabled_tools():
    system = _system(enabled_tools=frozenset({"search_web", "grep"}), tool_call_mode="json")
    assert system.startswith(prompts.JSON_SYSTEM_INSTRUCTIONS)
    assert system.count(_JSON_SHAPE) == 1
    assert "- search_web: " in system and "- grep: " in system
    assert "run_command" not in system and "session_command" not in system
    assert system.rstrip().endswith("Respond with JSON only. No other text.")


def test_an_openai_compatible_server_follows_tool_call_mode_like_ollama():
    from agentlib.llm.profile import LlmProfile

    kw = dict(
        cloud=True,
        primary_profile=LlmProfile(backend="hosted", base_url="https://x/v1", model="m", api_key="k"),
        enabled_tools=frozenset({"search_web"}),
    )
    assert _JSON_SHAPE not in _system(tool_call_mode="native", **kw)
    system = _system(tool_call_mode="json", **kw)
    assert _JSON_SHAPE in system and "- search_web: " in system


def test_second_opinion_listed_only_when_available():
    assert "second_opinion" not in _system(tool_call_mode="json")
    assert "- second_opinion: " in _system(tool_call_mode="json", second_opinion=True)
    assert "second_opinion" not in _system(tool_call_mode="native", second_opinion=True)


def test_skill_in_use_follows_tool_call_mode():
    override = prompts.system_prompt_with_skill(None, "Focus on minimal diffs.")
    tools = frozenset({"search_web", "grep"})
    native = prompts.effective_system_instruction_text_for_tools(
        override, tools, tool_call_mode="native", primary_profile=None
    )
    assert native == prompts.NATIVE_SYSTEM_INSTRUCTIONS + "\n\nFocus on minimal diffs."
    json_body = prompts.effective_system_instruction_text_for_tools(
        override, tools, tool_call_mode="json", primary_profile=None
    )
    assert json_body.startswith(prompts.JSON_SYSTEM_INSTRUCTIONS)
    assert "- grep: " in json_body and json_body.endswith("Focus on minimal diffs.")
    assert json_body.index("- grep: ") < json_body.index("Focus on minimal diffs.")
    # A custom prompt keeps its own text and still gets the skill; no skill leaves it alone.
    assert prompts.system_prompt_with_skill("Be a pirate.", "Be brief.") == "Be a pirate.\n\nBe brief."
    assert prompts.system_prompt_with_skill("Be a pirate.", "") == "Be a pirate."
    assert prompts.system_prompt_with_skill(None, None) is None


def test_custom_prompt_is_used_as_written():
    native = prompts.effective_system_instruction_text_for_tools(
        "You are a pirate.", frozenset({"grep"}), tool_call_mode="native", primary_profile=None
    )
    assert native == "You are a pirate."
    json_body = prompts.effective_system_instruction_text_for_tools(
        "You are a pirate.", frozenset({"grep"}), tool_call_mode="json", primary_profile=None
    )
    assert json_body.startswith("You are a pirate.\n\nTools:\n- grep: ")


def test_saved_legacy_builtin_prompt_is_replaced_keeping_overlay():
    legacy = (
        "You are a universal agent. ...\n\nTools you can use and how to call them:\n- x\n\n"
        "Finishing:\n... compose with write_file or a direct answer.\n\nFocus on minimal diffs."
    )
    body = prompts.effective_system_instruction_text_for_tools(
        legacy, frozenset(), tool_call_mode="native", primary_profile=None
    )
    assert body == prompts.NATIVE_SYSTEM_INSTRUCTIONS + "\n\nFocus on minimal diffs."


def test_messages_for_agent_api_call_prepends_single_system():
    transcript = [{"role": "user", "content": "User request:\nhello"}]
    api = prompts.messages_for_agent_api_call(transcript, "SYSTEM_BLOCK")
    assert api[0] == {"role": "system", "content": "SYSTEM_BLOCK"}
    assert api[1] == {"role": "user", "content": "hello"}
    assert sum(1 for m in api if m["role"] == "system") == 1


def test_strip_legacy_agent_turn_user_content():
    legacy = (
        "You are a universal agent.\n\n"
        "Today's date (system clock): 2026-01-01\n\n"
        "User request:\nlegacy question\n\n"
        "Respond with JSON only. No other text."
    )
    assert prompts.strip_legacy_agent_turn_user_content(legacy) == "legacy question"
    assert prompts.strip_legacy_agent_turn_user_content("New user request:\nnext") == "next"
    assert prompts.strip_legacy_agent_turn_user_content("plain") == "plain"
