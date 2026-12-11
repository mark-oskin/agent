"""Native tool schema registry (Phase 1)."""

from agentlib.llm.tool_schemas import (
    NATIVE_PHASE1_TOOL_IDS,
    ollama_function_tool_definition,
    ollama_tools_for_enabled,
)


def test_phase1_search_web_schema():
    tool = ollama_function_tool_definition("search_web")
    assert tool is not None
    assert tool["type"] == "function"
    fn = tool["function"]
    assert fn["name"] == "search_web"
    assert "query" in fn["parameters"]["properties"]
    assert fn["parameters"]["required"] == ["query"]


def test_ollama_tools_for_enabled_filters_and_sorts():
    tools = ollama_tools_for_enabled(frozenset({"search_web", "grep", "read_file", "use_git"}))
    names = [t["function"]["name"] for t in tools]
    assert names == ["grep", "read_file", "search_web", "use_git"]


def test_grep_list_directory_replace_text_native_schemas():
    for tid in ("grep", "list_directory", "replace_text", "edit_file"):
        tool = ollama_function_tool_definition(tid)
        assert tool is not None
        assert tool["function"]["name"] == tid
    grep_fn = ollama_function_tool_definition("grep")["function"]
    assert grep_fn["parameters"]["required"] == ["pattern"]
    assert "path" in grep_fn["parameters"]["properties"]
    list_fn = ollama_function_tool_definition("list_directory")["function"]
    assert list_fn["parameters"]["required"] == ["path"]
    replace_fn = ollama_function_tool_definition("replace_text")["function"]
    assert replace_fn["parameters"]["required"] == ["path", "pattern", "replacement"]
    sw_fn = ollama_function_tool_definition("search_web")["function"]
    assert sw_fn["parameters"]["required"] == ["query"]
    assert "fetch_top_n" in sw_fn["parameters"]["properties"]
    edit_fn = ollama_function_tool_definition("edit_file")["function"]
    assert edit_fn["parameters"]["required"] == ["path", "old_text", "new_text"]
    read_fn = ollama_function_tool_definition("read_file")["function"]
    assert {"offset", "limit"} <= set(read_fn["parameters"]["properties"])
    # Tools merged into others are no longer offered to the model.
    assert ollama_function_tool_definition("search_web_fetch_top") is None
    assert ollama_function_tool_definition("tail_file") is None


def test_ollama_tools_empty_when_none_enabled():
    assert ollama_tools_for_enabled(frozenset()) == []
    assert ollama_tools_for_enabled(None) == []


def test_use_git_call_python_native_schemas():
    for tid in ("use_git", "call_python", "run_applescript", "download_file"):
        tool = ollama_function_tool_definition(tid)
        assert tool is not None
        assert tool["function"]["name"] == tid


def test_second_opinion_native_schema():
    tool = ollama_function_tool_definition("second_opinion")
    assert tool is not None
    assert "draft_answer" in tool["function"]["parameters"]["properties"]


def test_ollama_tools_includes_plugins_when_enabled():
    from agentlib.tools.plugins import PLUGIN_TOOL_HANDLERS

    if not PLUGIN_TOOL_HANDLERS:
        return
    tid = next(iter(PLUGIN_TOOL_HANDLERS))
    tools = ollama_tools_for_enabled(frozenset({tid}))
    assert any(t["function"]["name"] == tid for t in tools)


def test_web_search_required_user_content_native_vs_json():
    from agentlib.llm.tool_schemas import tool_call_only_nudge, web_search_required_user_content

    native = web_search_required_user_content("search_web", "who is president", tool_call_mode="native")
    assert "call search_web" in native
    assert "who is president" in native
    assert "JSON" not in native and "action" not in native

    json_msg = web_search_required_user_content("search_web", "who is president", tool_call_mode="json")
    assert "JSON tool_call only" in json_msg

    assert "JSON" not in tool_call_only_nudge(tool_call_mode="native")
    assert "JSON tool_call only" in tool_call_only_nudge(tool_call_mode="json")

    from agentlib.llm.profile import LlmProfile
    from agentlib.llm.tool_schemas import tool_transport_uses_native

    hosted = LlmProfile(backend="hosted", base_url="https://x/v1", model="m", api_key="k")
    # An OpenAI-compatible server gets real tool calls too; JSON text only when asked for.
    assert tool_transport_uses_native(tool_call_mode="native", primary_profile=hosted) is True
    assert tool_transport_uses_native(tool_call_mode="json", primary_profile=hosted) is False
    hosted_msg = web_search_required_user_content(
        "search_web", "q", tool_call_mode="json", primary_profile=hosted
    )
    assert "JSON tool_call only" in hosted_msg


def test_native_nudges_never_show_json_tool_shape():
    """Small models copy the format they are shown, so native nudges must not show the JSON one."""
    from agentlib.llm import tool_schemas as ts

    for fn in (
        ts.invalid_agent_response_user_content,
        ts.truncated_json_recovery_user_content,
        ts.garbled_answer_user_content,
        ts.missing_answer_field_user_content,
        ts.deliverable_full_document_user_content,
        ts.second_opinion_missing_rationale_user_content,
        ts.second_opinion_unavailable_user_content,
        ts.second_opinion_limit_user_content,
    ):
        native = fn(tool_call_mode="native")
        assert '"action"' not in native and "JSON" not in native, fn.__name__
    assert "plain text" in ts.invalid_agent_response_user_content(tool_call_mode="native")
    assert '"action":"tool_call"' in ts.invalid_agent_response_user_content(tool_call_mode="json")


def test_tool_descriptions_single_source():
    """Native description and JSON-mode tool line come from the same description + schema."""
    from agentlib.llm import tool_schemas as ts
    from agentlib.tools.routing import CORE_TOOL_DESCRIPTIONS, CORE_TOOL_ENTRIES

    assert {tid for tid, _l, _a in CORE_TOOL_ENTRIES} == set(CORE_TOOL_DESCRIPTIONS)
    for tid, desc in CORE_TOOL_DESCRIPTIONS.items():
        entry = ts.ollama_function_tool_definition(tid)
        assert entry["function"]["description"] == desc
        assert "parameters." not in desc and '"action"' not in desc
        line = ts.tool_prompt_doc(tid)
        assert line.startswith(f"{tid}: {desc}")
    line = ts.tool_prompt_doc("grep")
    assert "pattern (string)" in line and "ignore_case (boolean, optional)" in line
    assert line.index("pattern (string)") < line.index("path (string, optional)")


def test_infer_bare_args_maps_common_native_shapes():
    from agentlib.agent_json import infer_tool_call_from_bare_args, parse_agent_json
    from agentlib.agent_json import AgentJsonDeps
    from agentlib.tools import turn_support
    from agentlib.tools.registry import ToolRegistry
    import os

    project = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    reg = ToolRegistry(default_tools_dir=os.path.join(project, "tools"))
    reg.load_plugin_toolsets(reg.default_tools_dir)
    reg.register_aliases()
    known = reg.all_known_tools()
    deps = AgentJsonDeps(
        all_known_tools=reg.all_known_tools,
        coerce_enabled_tools=reg.coerce_enabled_tools,
        merge_tool_param_aliases=turn_support.merge_tool_param_aliases,
    )

    q = infer_tool_call_from_bare_args({"query": "Seattle Mariners schedule"}, known)
    assert q["tool"] == "search_web"
    assert q["parameters"]["query"] == "Seattle Mariners schedule"

    u = infer_tool_call_from_bare_args({"url": "https://example.com"}, known)
    assert u["tool"] == "fetch_page"

    parsed = parse_agent_json('{"query": "who is president"}', deps)
    assert parsed["action"] == "tool_call"
    assert parsed["tool"] == "search_web"


def test_tool_result_user_message_shapes():
    from agentlib.tools import turn_support

    kw = dict(tool_output_max=1000)
    # Native tool-role content: the output and nothing else.
    assert turn_support.tool_result_user_message("read_file", {}, "file body", bare=True, **kw) == "file body"
    native = turn_support.tool_result_user_message("read_file", {}, "file body", native_transport=True, **kw)
    assert native.startswith("Result of read_file:\nfile body")
    assert "JSON" not in native and "URL" not in native and "search_web" not in native
    json_msg = turn_support.tool_result_user_message("read_file", {}, "file body", **kw)
    assert '{"action":"answer"' in json_msg and "search_web" not in json_msg
    # Web advice only on a web tool that came back empty.
    weak = turn_support.tool_result_user_message("search_web", {}, "No results found.", bare=True, **kw)
    assert weak.startswith("No results found.") and "[Note:" in weak
    long = turn_support.tool_result_user_message("read_file", {}, "x" * 50, bare=True, tool_output_max=10)
    assert long == "x" * 10 + "\n...[output truncated: 40 more characters not shown]"
