"""Multi-step agent conversation loop (LLM + tools + second opinion)."""

from __future__ import annotations

import re
from typing import AbstractSet, Any, Optional, Tuple

from agentlib.agent_json import consume_last_json_parse_note
from agentlib.prompts import messages_for_agent_api_call
from agentlib import confine
from agentlib.sink import sink_emit
from agentlib.tools import mcp_registry, turn_support
from agentlib.tools.plugins import plugin_tool_is_repeatable
from agentlib.tools.python_validate import (
    CALL_PYTHON_SHOWN_AS_TEXT_NOTE,
    answer_looks_like_garbled_tool_output,
    prefer_display_answer,
)
from agentlib.tools.routing import preferred_web_search_tool

from agentlib.llm.tool_schemas import (
    SECOND_OPINION_TOOL_ID,
    deliverable_full_document_user_content,
    garbled_answer_user_content,
    malformed_tool_call_user_content,
    invalid_agent_response_user_content,
    missing_answer_field_user_content,
    second_opinion_limit_user_content,
    second_opinion_unavailable_user_content,
    tool_call_only_nudge,
    tool_transport_uses_native,
    truncated_json_recovery_user_content,
    web_search_required_user_content,
)
from agentlib.llm.calls import consume_last_ollama_raw_message
from agentlib.llm.second_opinion import run_second_opinion_tool
from agentlib.transcript_shape import (
    assistant_transcript_message,
    first_tool_call_id,
    tool_transcript_message,
)

from .deps import ConversationTurnDeps

_NEEDS_MORE_WEB_RE = re.compile(
    r"(?is)\b("
    r"need to (?:do|perform|run|try) (?:a|another|more|a more specific) (?:web )?search"
    r"|need to search (?:again|more)"
    r"|need to (?:perform|do|run|try) another query"
    r"|i (?:should|must|need to) (?:search|look) (?:it|this) up"
    r"|i (?:can't|cannot) (?:tell|determine|confirm) from (?:these|the) results"
    r")\b"
)


def _answer_requests_more_web(answer_text: str) -> bool:
    """Heuristic: model 'answered' but is really requesting another web lookup."""
    a = (answer_text or "").strip()
    if not a:
        return False
    return bool(_NEEDS_MORE_WEB_RE.search(a))


_DEFLECTS_UNDER_WEB_REQUIRED_RE = re.compile(
    r"(?is)\b("
    r"unable to provide"
    r"|cannot provide"
    r"|can't provide"
    r"|unable to (?:confirm|determine)"
    r"|cannot (?:confirm|determine)"
    r"|can't (?:confirm|determine)"
    r"|do not contain a definitive"
    r"|does not contain"
    r"|doesn't contain"
    r"|missing the current"
    r"|missing the name"
    r"|primarily code"
    r"|schema markup"
    r"|css/structure"
    r"|css styling"
    r"|styling information"
    r"|no factual (?:text|information)"
    r"|contains no factual"
    r"|does not contain any factual"
    r"|fetched content.*(?:does not contain|contains no)"
    r"|html/schema"
    r"|not (?:a )?definitive"
    r"|conflicting"
    r"|ambiguous"
    r"|based solely on (?:the )?provided search snippets"
    r"|please visit"
    r"|recommend checking"
    r"|recommend (?:you )?(?:checking|visiting)"
    r"|i recommend (?:checking|visiting)"
    r"|visit (?:the )?(?:official|primary) source"
    r"|for (?:the )?most accurate.*visit"
    r"|major news"
    r"|reputable news"
    r"|please provide an authoritative link"
    r"|provide an authoritative link"
    r"|i will be unable to definitively answer"
    r"|unable to definitively answer"
    r")\b"
)


def _answer_deflects_instead_of_verifying(answer_text: str) -> bool:
    """Heuristic: model punts user to websites instead of fetching/verifying."""
    a = (answer_text or "").strip()
    if not a:
        return False
    return bool(_DEFLECTS_UNDER_WEB_REQUIRED_RE.search(a))


_CLARIFYING_QUESTION_RE = re.compile(
    r"(?is)\b("
    r"which"
    r"|what"
    r"|do you mean"
    r"|could you"
    r"|can you"
    r"|please clarify"
    r")\b"
)


def _answer_is_clarifying_question(answer_text: str) -> bool:
    """Allow answering with a clarifying question even under web_required."""
    a = (answer_text or "").strip()
    if not a:
        return False
    if a.endswith("?"):
        return True
    return bool(_CLARIFYING_QUESTION_RE.search(a))

_REFUSES_DUE_TO_ACCESS_RE = re.compile(
    r"(?is)\b("
    r"i (?:can't|cannot|do not|don't) (?:directly )?(?:access|interact with|control|modify)"
    r"|i (?:don't|do not) have (?:direct|programmatic) access"
    r"|i am (?:unable|not able) to (?:access|interact|control|modify)"
    r"|no tool is provided"
    r"|no tool (?:is|was) available"
    r"|not (?:possible|able) to (?:access|interact|control|modify)"
    r")\b"
)


def _answer_refuses_despite_tools(answer_text: str) -> bool:
    """Heuristic: model refuses with 'no access' language even though tools may exist."""
    a = (answer_text or "").strip()
    if not a:
        return False
    return bool(_REFUSES_DUE_TO_ACCESS_RE.search(a))


def _transcript_append_assistant_user(
    messages: list,
    raw_msg: Optional[dict],
    response_text: str,
    user_content: str,
    *,
    native_transport: bool,
) -> None:
    messages.append(
        assistant_transcript_message(
            raw_msg, fallback_content=response_text, use_provider_shape=native_transport
        )
    )
    messages.append({"role": "user", "content": user_content})


STEP_LIMIT_REPORT_REQUEST = (
    "[You have used all the steps allowed for one request, so you cannot call another tool now. "
    "Reply in plain text: what you have done and found so far, and what is still left to do. "
    "The user can ask you to continue.]"
)

_SAME_SEARCH_RESULTS_NOTE = (
    "[Note: this search found no pages you have not already been given in this turn. "
    "Rewording the query again will not find more. Answer from the pages you have; if they "
    "do not contain the answer, tell the user the sources do not say.]"
)


def _run_search_web(
    deps: ConversationTurnDeps, params: dict, seen_urls: Optional[set] = None
) -> str:
    """``search_web``; with ``fetch_top_n`` it also returns excerpts of the top result pages.

    ``seen_urls`` collects the result URLs of the turn. A later search that turns up nothing
    new says so, which stops a model from rewording one query until the step limit.
    """
    if params.get("fetch_top_n") is not None:
        result = deps.search_web_fetch_top(params.get("query"), params=params)
    else:
        result = deps.search_web(params.get("query"), params=params)
    if seen_urls is not None and isinstance(result, str):
        from agentlib.tools.websearch import urls_from_search_output

        urls = set(urls_from_search_output(result.split("[Fetched excerpts]")[0], max_urls=30))
        if urls and seen_urls and urls <= seen_urls:
            result = result.rstrip() + "\n\n" + _SAME_SEARCH_RESULTS_NOTE
        seen_urls |= urls
    return result


def _run_ask_user(deps: ConversationTurnDeps, params: dict) -> str:
    question = deps.scalar_to_str(params.get("question"), "").strip()
    if not question:
        return "ask_user error: question is empty."
    if deps.ask_user is None:
        return "ask_user error: the user cannot be asked in this session. Make a reasonable assumption and say what you assumed."
    reply = deps.scalar_to_str(deps.ask_user(question), "").strip()
    if not reply:
        return "The user gave no answer. Make a reasonable assumption and say what you assumed."
    return f"The user answered: {reply}"


def _transcript_append_tool_result(
    messages: list,
    raw_msg: Optional[dict],
    response_text: str,
    tool: str,
    *,
    tool_message_content: str,
    user_message_content: str,
    native_transport: bool,
) -> None:
    """Record the assistant's tool call and the tool's output — once.

    A native tool call gets a ``tool`` role reply. A tool call written as JSON text (JSON mode,
    or a native-mode model that fell back to text) has no tool role to answer, so the output
    goes back as a user message.
    """
    if native_transport and isinstance(raw_msg, dict) and raw_msg.get("tool_calls"):
        messages.append(
            assistant_transcript_message(raw_msg, fallback_content=response_text, use_provider_shape=True)
        )
        messages.append(
            tool_transcript_message(
                tool, tool_message_content, tool_call_id=first_tool_call_id(raw_msg.get("tool_calls"))
            )
        )
    else:
        messages.append({"role": "assistant", "content": response_text})
        messages.append({"role": "user", "content": user_message_content})


def _reply_was_cut_off(err: object) -> bool:
    """The server could not read the model's tool call because the reply ended early."""
    low = str(err or "").lower()
    return (
        "invalid tool call arguments" in low
        or ("tool call" in low and ("unexpected end of json" in low or "failed to parse" in low))
        or _prompt_too_big(err)
    )


def _prompt_too_big(err: object) -> bool:
    """The server refused the request because the prompt alone is larger than the window."""
    low = str(err or "").lower()
    return "exceeds the available context size" in low or "context length exceeded" in low


def _prompt_overhead_tokens(system_message: str, native_tools, include_second_opinion: bool) -> int:
    """Rough size of what is sent besides the messages: system prompt and tool definitions."""
    chars = len(system_message or "")
    if native_tools is not None:
        try:
            import json as _json

            from agentlib.llm.tool_schemas import ollama_tools_for_enabled

            chars += len(
                _json.dumps(ollama_tools_for_enabled(native_tools, include_second_opinion=include_second_opinion))
            )
        except Exception:
            pass
    return int(chars / 3.2)


def _compact(deps: ConversationTurnDeps, messages: list, *, overhead_tokens: int, force: bool, **kw) -> list:
    """``deps.maybe_compact_context_window``; hosts that replaced it may take only the old arguments."""
    try:
        return deps.maybe_compact_context_window(messages, overhead_tokens=overhead_tokens, force=force, **kw)
    except TypeError:
        return deps.maybe_compact_context_window(messages, **kw)


def run_agent_conversation_turn(
    messages: list,
    user_query: str,
    today_str: str,
    deps: ConversationTurnDeps,
    *,
    web_required: bool,
    deliverable_wanted: bool,
    verbose: int,
    second_opinion_enabled: bool,
    cloud_ai_enabled: bool,
    primary_profile: Any = None,
    reviewer_hosted_profile: Any = None,
    reviewer_ollama_model: Optional[str] = None,
    enabled_tools: Optional[AbstractSet[str]] = None,
    interactive_tool_recovery: bool = False,
    print_answer: bool = True,
    max_agent_steps: int = 30,
    max_agent_steps_web: int = 15,
    max_tool_calls_web: int = 15,
    max_fetch_page_web: int = 15,
    agent_system_message: Optional[str] = None,
) -> Tuple[bool, Optional[str]]:
    from agentlib.llm import streaming as llm_streaming
    from agentlib.sink import emit_sink_active, reset_cli_answer_display

    if not emit_sink_active():
        reset_cli_answer_display()
    llm_streaming.reset_assistant_answer_streamed()
    et = deps.coerce_enabled_tools(enabled_tools)
    if deps.ask_user is None and "ask_user" in et:
        # Nobody to ask (one-shot run, piped input, embedded use): do not offer the tool.
        et = frozenset(t for t in et if t != "ask_user")
    mandatory_web_tool = preferred_web_search_tool(et)
    if web_required and mandatory_web_tool is None:
        web_required = False
    seen_tool_fingerprints: set = set()
    last_call_fp: Optional[str] = None
    same_call_streak = 0
    ask_user_calls = 0
    malformed_tool_calls = 0
    reviewed_tool_need = False
    saw_strong_web_result = False
    search_urls_seen: set = set()
    answered = False
    tool_executed = False
    tool_calls_executed = 0
    fetch_pages_executed = 0
    second_opinion_rounds = 0
    final_answer: Optional[str] = None
    deliverable_path: Optional[str] = None
    deliverable_read_ok = False
    deliverable_file_chars = 0
    known = deps.all_known_tools()
    ms = max(1, int(max_agent_steps))
    msw = max(1, int(max_agent_steps_web))
    mtcw = max(1, int(max_tool_calls_web))
    fetch_limit = max(1, int(max_fetch_page_web))
    step_limit = msw if web_required else ms
    verified_by_fetch = False
    forced_tool_attempt_after_refusal = False
    tool_call_mode = deps.ollama_tool_call_mode()
    web_verification = bool(deps.web_verification_enabled())
    output_budget = max(1000, int(deps.tool_output_budget(primary_profile)))
    include_second_opinion = bool(
        second_opinion_enabled
        or deps.hosted_review_ready(cloud_ai_enabled, reviewer_hosted_profile)
    )
    cut_off_replies = 0
    force_compact = False
    from agentlib.session_context import current_session as _current_session

    # The session whose conversation this is, when it can be given notes while it works.
    steered = _current_session()
    if getattr(steered, "messages", None) is not messages or not hasattr(steered, "take_steer_notes"):
        steered = None
    for _ in range(step_limit):
        if steered is not None:
            notes = steered.take_steer_notes()
            if notes:
                from agentlib.steering import steer_message

                messages.append(steer_message(notes))
                sink_emit({"type": "steer", "text": "\n\n".join(notes)})
        native_transport = tool_transport_uses_native(
            tool_call_mode=tool_call_mode, primary_profile=primary_profile
        )
        api_et = frozenset(set(et) | {SECOND_OPINION_TOOL_ID}) if include_second_opinion else et
        # The system prompt and the tool definitions take part of the window as well.
        overhead_tokens = _prompt_overhead_tokens(
            agent_system_message or "", api_et if native_transport else None, include_second_opinion
        )
        shorter = _compact(
            deps,
            messages,
            user_query=user_query,
            primary_profile=primary_profile,
            verbose=verbose,
            overhead_tokens=overhead_tokens,
            force=force_compact,
        )
        did_compact = shorter is not messages and shorter != messages
        if did_compact:
            # In place: ``messages`` is the session's own list, and the rest of this turn must
            # land in it. The session's history keeps what the context is about to lose.
            from agentlib.session_context import current_session

            owner = current_session()
            if owner is not None and getattr(owner, "messages", None) is not messages:
                owner = None
            if owner is not None:
                owner.history_sync()
            messages[:] = shorter
            if owner is not None:
                owner.history_compacted()
            sink_emit(
                {
                    "type": "warning",
                    "text": "The conversation was nearing the model's context window; older messages were summarised.",
                }
            )
        compacted_after_cut_off = force_compact and did_compact
        force_compact = False
        api_messages = messages_for_agent_api_call(messages, agent_system_message or "")
        try:
            with llm_streaming.stoppable(steered.steer_wants_restart if steered is not None else None):
                response_text = deps.call_ollama_chat(
                    api_messages,
                    primary_profile,
                    api_et,
                    verbose=verbose,
                    include_second_opinion=include_second_opinion,
                )
        except llm_streaming.StreamStopped:
            # The user asked for their note to be read now: what the model was writing is
            # dropped, and the next step starts with the note.
            sink_emit({"type": "thinking_done"})
            sink_emit({"type": "answer_reset"})
            consume_last_ollama_raw_message()
            llm_streaming.reset_assistant_answer_streamed()
            if not emit_sink_active():
                reset_cli_answer_display()
            continue
        raw_ollama_msg = consume_last_ollama_raw_message()
        response_data = deps.parse_agent_json(response_text)
        note = consume_last_json_parse_note()
        if note == CALL_PYTHON_SHOWN_AS_TEXT_NOTE and response_data.get("action") == "answer":
            ans = response_data.get("answer")
            if isinstance(ans, str):
                better = prefer_display_answer(ans, response_text or "")
                if better.strip():
                    response_data = {**response_data, "answer": better}
        if note:
            sink_emit({"type": "warning", "text": note})
        from agentlib import agent_json as _agent_json_mod
        from agentlib.llm.tool_schemas import tool_transport_label

        tool_transport = _agent_json_mod.consume_last_tool_transport()
        action = response_data.get("action")
        if action == "answer":
            rt = (response_text or "").strip()
            if rt.startswith("{") and ("\"action\"" in rt or "'action'" in rt) and not rt.rstrip().endswith("}"):
                _transcript_append_assistant_user(
                    messages,
                    raw_ollama_msg,
                    response_text,
                    truncated_json_recovery_user_content(
                        tool_call_mode=tool_call_mode, primary_profile=primary_profile
                    ),
                    native_transport=native_transport,
                )
                continue
            if response_data.get(_agent_json_mod.MALFORMED_TOOL_CALL_KEY):
                malformed_tool_calls += 1
                if malformed_tool_calls > 2:
                    final_answer = (
                        "The model kept sending a tool call that could not be read, so nothing "
                        "was run. Try the request again."
                    )
                    sink_emit({"type": "error", "text": final_answer})
                    answered = True
                    break
                sink_emit({"type": "warning", "text": "The model sent a malformed tool call; asking it to send it again."})
                _transcript_append_assistant_user(
                    messages,
                    raw_ollama_msg,
                    response_text,
                    malformed_tool_call_user_content(
                        tool_call_mode=tool_call_mode, primary_profile=primary_profile
                    ),
                    native_transport=native_transport,
                )
                continue
            if web_required and not saw_strong_web_result:
                _transcript_append_assistant_user(
                    messages,
                    raw_ollama_msg,
                    response_text,
                    (
                        "You must not answer from memory for this request because web verification is required. "
                        "No usable web results have been obtained yet (or they were empty/blocked). "
                        f"Call {mandatory_web_tool} again with a different, more effective query, or fetch_page on a credible source URL "
                        f"from any results you do have. {tool_call_only_nudge(tool_call_mode=tool_call_mode, primary_profile=primary_profile)}"
                    ),
                    native_transport=native_transport,
                )
                continue
            ans_out0 = response_data.get("answer")
            if isinstance(ans_out0, str) and answer_looks_like_garbled_tool_output(ans_out0):
                _transcript_append_assistant_user(
                    messages,
                    raw_ollama_msg,
                    response_text,
                    garbled_answer_user_content(
                        tool_call_mode=tool_call_mode, primary_profile=primary_profile
                    ),
                    native_transport=native_transport,
                )
                continue
            # Refusal-gate: when a model answers with "I can't access..." despite having allowed tools,
            # force one more step that requires a tool call.
            if (
                not web_required
                and not forced_tool_attempt_after_refusal
                and isinstance(ans_out0, str)
                and _answer_refuses_despite_tools(ans_out0)
                and et
            ):
                forced_tool_attempt_after_refusal = True
                _transcript_append_assistant_user(
                    messages,
                    raw_ollama_msg,
                    response_text,
                    (
                        "You have permission to use the allowed tools in this session. "
                        "Do not refuse due to lack of access when a relevant tool exists. "
                        "Pick an appropriate tool and call it now. "
                        f"{tool_call_only_nudge(tool_call_mode=tool_call_mode, primary_profile=primary_profile)}"
                    ),
                    native_transport=native_transport,
                )
                continue
            if web_required and not verified_by_fetch:
                # Web required means we need a real page fetch, not just URL-backed search snippets.
                # However, if the correct response is to ask the user for clarification (ambiguous request),
                # allow that without further tool calls.
                if isinstance(ans_out0, str) and _answer_is_clarifying_question(ans_out0):
                    pass
                else:
                    _transcript_append_assistant_user(
                        messages,
                        raw_ollama_msg,
                        response_text,
                        (
                            "Web verification is required. You must call fetch_page on a credible source URL "
                            "before giving a final answer. If the current results don't include a good URL, "
                            f"call {mandatory_web_tool} again with a better query to find a more direct page, then fetch_page it. "
                            f"Do not answer yet. {tool_call_only_nudge(tool_call_mode=tool_call_mode, primary_profile=primary_profile)}"
                        ),
                        native_transport=native_transport,
                    )
                    continue
            if (
                web_required
                and saw_strong_web_result
                and isinstance(ans_out0, str)
                and _answer_requests_more_web(ans_out0)
            ):
                _transcript_append_assistant_user(
                    messages,
                    raw_ollama_msg,
                    response_text,
                    (
                        "You said you need to search again. Do not give a final answer yet. "
                        f"Call {mandatory_web_tool} again with a more effective query (or fetch_page on a credible URL). "
                        f"{tool_call_only_nudge(tool_call_mode=tool_call_mode, primary_profile=primary_profile)}"
                    ),
                    native_transport=native_transport,
                )
                continue
            if (
                web_required
                and saw_strong_web_result
                and isinstance(ans_out0, str)
                and _answer_deflects_instead_of_verifying(ans_out0)
            ):
                _transcript_append_assistant_user(
                    messages,
                    raw_ollama_msg,
                    response_text,
                    (
                        "Web verification is required and you already have URL-backed search results. "
                        "Do not punt the user to 'visit a website' or say you can't answer from snippets. "
                        "Fetch and verify: call fetch_page on a credible source URL from the results (prefer official sites), "
                        "then answer with the verified name and cite the source. "
                        f"{tool_call_only_nudge(tool_call_mode=tool_call_mode, primary_profile=primary_profile)}"
                    ),
                    native_transport=native_transport,
                )
                continue
            if deliverable_wanted and deliverable_path and not deliverable_read_ok:
                _transcript_append_assistant_user(
                    messages,
                    raw_ollama_msg,
                    response_text,
                    deps.deliverable_followup_block(deliverable_path, native=native_transport),
                    native_transport=native_transport,
                )
                continue
            if deliverable_wanted and deliverable_read_ok and deps.answer_missing_written_body(
                response_data.get("answer") or "", deliverable_file_chars
            ):
                _transcript_append_assistant_user(
                    messages,
                    raw_ollama_msg,
                    response_text,
                    deliverable_full_document_user_content(
                        tool_call_mode=tool_call_mode, primary_profile=primary_profile
                    ),
                    native_transport=native_transport,
                )
                continue
            na = (response_data.get("next_action") or "finalize").strip().lower()
            if na == "second_opinion":
                if not include_second_opinion:
                    msg = second_opinion_unavailable_user_content(
                        tool_call_mode=tool_call_mode, primary_profile=primary_profile
                    )
                elif second_opinion_rounds >= 3:
                    msg = second_opinion_limit_user_content(
                        tool_call_mode=tool_call_mode, primary_profile=primary_profile
                    )
                else:
                    msg = (
                        f"To get a review, call the {SECOND_OPINION_TOOL_ID} tool with draft_answer "
                        "and rationale."
                    )
                _transcript_append_assistant_user(
                    messages, raw_ollama_msg, response_text, msg, native_transport=native_transport
                )
                continue
            # First tool-free answer: optionally make the model reconsider. Only when web
            # verification is on (agent.web_verification) or a written deliverable is expected;
            # otherwise the answer stands and no extra model calls are made.
            if not reviewed_tool_need and not tool_executed and (web_verification or deliverable_wanted):
                reviewed_tool_need = True
                messages.append(
                    assistant_transcript_message(
                        raw_ollama_msg,
                        fallback_content=response_text,
                        use_provider_shape=native_transport,
                    )
                )
                proposed = response_data.get("answer") or ""
                router_q2 = None
                if web_verification and not deps.deliverable_skip_mandatory_web(user_query):
                    router_q2 = deps.route_requires_websearch_after_answer(
                        user_query,
                        today_str,
                        proposed,
                        primary_profile,
                        et,
                        transcript_messages=messages,
                    )
                if router_q2:
                    messages.append(
                        {
                            "role": "user",
                            "content": web_search_required_user_content(
                                mandatory_web_tool,
                                router_q2,
                                tool_call_mode=tool_call_mode,
                                primary_profile=primary_profile,
                                lead_in="Before finalizing",
                            ),
                        }
                    )
                    continue
                if deliverable_wanted:
                    follow = deps.deliverable_first_answer_followup(
                        user_query, proposed, native=native_transport
                    )
                elif deps.is_self_capability_question(user_query):
                    follow = deps.self_capability_followup(
                        user_query, proposed, native=native_transport
                    )
                else:
                    follow = deps.tool_need_review_followup(
                        user_query, proposed, et, native=native_transport
                    )
                messages.append({"role": "user", "content": follow})
                continue
            messages.append(
                assistant_transcript_message(
                    raw_ollama_msg,
                    fallback_content=response_text,
                    use_provider_shape=native_transport,
                )
            )
            ans_out = response_data.get("answer")
            if isinstance(ans_out, str) and answer_looks_like_garbled_tool_output(ans_out):
                messages.append(
                    assistant_transcript_message(
                        raw_ollama_msg,
                        fallback_content=response_text,
                        use_provider_shape=native_transport,
                    )
                )
                messages.append(
                    {
                        "role": "user",
                        "content": garbled_answer_user_content(
                            tool_call_mode=tool_call_mode, primary_profile=primary_profile
                        ),
                    }
                )
                continue
            if ans_out is None or (isinstance(ans_out, str) and not ans_out.strip()):
                extracted = deps.extract_json_object_from_text(response_text)
                if extracted:
                    try:
                        recovered = deps.parse_agent_json(extracted)
                        n2 = consume_last_json_parse_note()
                        if n2:
                            sink_emit({"type": "warning", "text": n2})
                    except Exception:
                        recovered = None
                    if isinstance(recovered, dict) and recovered.get("action") == "answer":
                        ra = recovered.get("answer")
                        if isinstance(ra, str) and ra.strip():
                            response_data = recovered
                            ans_out = ra
                if ans_out is None or (isinstance(ans_out, str) and not ans_out.strip()):
                    messages.append(
                        {
                            "role": "user",
                            "content": missing_answer_field_user_content(
                                tool_call_mode=tool_call_mode, primary_profile=primary_profile
                            ),
                        }
                    )
                    continue
            if print_answer and not llm_streaming.assistant_answer_was_streamed():
                sink_emit({"type": "answer", "text": ans_out if ans_out is not None else ""})
            final_answer = ans_out if isinstance(ans_out, str) else str(ans_out)
            answered = True
            break
        elif action == "error" and _reply_was_cut_off(response_data.get("error")) and cut_off_replies < 1:
            # The reply stopped in the middle of a tool call: nearly always a full context
            # window. Make room and ask again, once.
            cut_off_replies += 1
            force_compact = True
            sink_emit(
                {
                    "type": "warning",
                    "text": (
                        "The conversation no longer fits the model's context window."
                        if _prompt_too_big(response_data.get("error"))
                        else "The model's reply was cut off in the middle of a tool call (the context window is full)."
                    )
                    + " Summarising older messages and trying again.",
                }
            )
            continue
        elif action == "error":
            if _prompt_too_big(response_data.get("error")):
                response_data = {
                    **response_data,
                    "error": (
                        "The request does not fit the model's context window even after summarising: the "
                        f"instructions and tool definitions alone take about {overhead_tokens} tokens. "
                        "/set ollama_context_tokens N asks Ollama for a larger window, and /tools disable "
                        f"NAME turns off toolsets you do not need. (The server said: {response_data.get('error')})"
                    ),
                }
            elif _reply_was_cut_off(response_data.get("error")):
                response_data = {
                    **response_data,
                    "error": (
                        "The model's reply was cut off in the middle of a tool call, twice. Its context "
                        "window is full or its reply limit is too low"
                        + ("" if compacted_after_cut_off else ", and there was nothing left to summarise")
                        + ". /compact shortens the conversation, /clear starts over, and "
                        "/set ollama_context_tokens N asks Ollama for a larger window. "
                        f"(The server said: {response_data.get('error')})"
                    ),
                }
            messages.append(
                assistant_transcript_message(
                    raw_ollama_msg,
                    fallback_content=response_text,
                    use_provider_shape=native_transport,
                )
            )
            err = response_data.get("error")
            sink_emit({"type": "error", "text": f"Agent error: {err}"})
            final_answer = str(err) if err is not None else None
            answered = True
            break
        elif action == "tool_call" or action in known:
            tool = response_data.get("tool")
            if tool is None:
                tool = action
            params = response_data.get("parameters", {})
            if not isinstance(params, dict):
                params = {}
            params = deps.merge_tool_param_aliases(tool, params)
            params = deps.ensure_tool_defaults(tool, params, user_query)
            params = turn_support.apply_session_cwd_tool_params(tool, params, deps)
            fp = deps.tool_params_fingerprint(tool, params)
            orig_fp = fp
            # Tools whose result depends on state the call itself changes (a browser page, the
            # shell's directory, a test run after an edit) are never "the same call again".
            dedupe_ok = tool not in (
                "read_file", "grep", "find_files", "task_list", "ask_user", "run_command"
            ) and not plugin_tool_is_repeatable(tool)
            skipped_duplicate = bool(dedupe_ok and fp in seen_tool_fingerprints)
            # Tools that may be repeated (a file can change between reads) are still stopped
            # when the model makes the very same call again and again with nothing in between.
            same_call_streak = same_call_streak + 1 if fp == last_call_fp else 1
            last_call_fp = fp
            if same_call_streak >= 3 and tool != "ask_user":
                skipped_duplicate = True
            policy_blocked = False
            transport_tag = ""
            if tool_transport and tool_transport[0] == tool:
                transport_tag = f" {tool_transport_label(tool, tool_transport[1])}"
            elif tool_transport:
                transport_tag = f" [{tool_transport[1]}] {tool}"
            else:
                transport_tag = f": {tool}"
            if verbose >= 1:
                if skipped_duplicate:
                    sink_emit({"type": "output", "text": f"[*] Skipping duplicate tool: {tool} (same logical parameters as earlier)"})
                else:
                    if tool == "search_web":
                        sink_emit(
                            {
                                "type": "output",
                                "text": f"[*] Executing tool{transport_tag} ({deps.search_backend_banner_line()}) with {params}",
                            }
                        )
                    else:
                        sink_emit(
                            {
                                "type": "output",
                                "text": f"[*] Executing tool{transport_tag} with {params}",
                            }
                        )
            if skipped_duplicate:
                result = (
                    f"[Not run again: you already called {tool} with exactly these parameters and the "
                    "result is above. Calling it again will not change the result. "
                    "Use that result, or call a tool with different parameters.]"
                )
            else:
                tool_executed = True
                if tool != SECOND_OPINION_TOOL_ID:
                    tool_calls_executed += 1
                if verbose < 1:
                    prog = deps.tool_progress_message(tool, params)
                    if tool_transport and tool_transport[0] == tool:
                        prog = f"{tool_transport_label(tool, tool_transport[1])} {prog}"
                    elif tool_transport:
                        prog = f"[{tool_transport[1]}] {prog}"
                    deps.agent_progress(prog)
                result = ""
                if web_required and tool_calls_executed > mtcw:
                    result = (
                        f"Tool error: web verification budget exceeded ({mtcw} tool calls). "
                        "Stop and explain the verification failure."
                    )
                    policy_blocked = True
                if not policy_blocked and tool == "fetch_page":
                    u_list = turn_support.normalize_fetch_urls(
                        params if isinstance(params, dict) else {},
                        scalar_to_str_fn=deps.scalar_to_str,
                    )
                    n_fetch = len(u_list) if u_list else 1
                    if web_required and fetch_pages_executed + n_fetch > fetch_limit:
                        result = (
                            f"Tool error: web verification budget exceeded ({fetch_limit} fetch_page URL fetches). "
                            "Stop and explain the verification failure."
                        )
                        policy_blocked = True
                    else:
                        fetch_pages_executed += n_fetch
                confined = None if policy_blocked else confine.refusal(str(tool), params)
                if policy_blocked:
                    pass
                elif confined:
                    policy_blocked = True
                    result = confined
                elif tool in known and tool not in et and tool != SECOND_OPINION_TOOL_ID:
                    policy_blocked = True
                    result = (
                        f"Tool error: {tool} is not available in this session. "
                        "Use one of your other tools, or answer the user."
                    )
                else:
                    try:
                        if tool == SECOND_OPINION_TOOL_ID:
                            if second_opinion_rounds >= 3:
                                result = "second_opinion error: limit reached for this session (max 3)."
                            else:
                                second_opinion_rounds += 1
                                reviewed_tool_need = True
                                result = run_second_opinion_tool(
                                    params,
                                    user_query,
                                    second_opinion_enabled=second_opinion_enabled,
                                    cloud_ai_enabled=cloud_ai_enabled,
                                    reviewer_hosted_profile=reviewer_hosted_profile,
                                    reviewer_ollama_model=reviewer_ollama_model,
                                    hosted_review_ready=deps.hosted_review_ready,
                                    second_opinion_reviewer_messages_fn=deps.second_opinion_reviewer_messages,
                                    call_ollama_plaintext=deps.call_ollama_plaintext,
                                    call_hosted_chat_plain=deps.call_hosted_chat_plain,
                                    call_openai_chat_plain=deps.call_openai_chat_plain,
                                    ollama_second_opinion_model=deps.ollama_second_opinion_model,
                                    scalar_to_str=deps.scalar_to_str,
                                )
                        elif tool == "search_web":
                            result = _run_search_web(deps, params, search_urls_seen)
                        elif tool == "fetch_page":
                            result = deps.fetch_page(params)
                        elif tool == "run_command":
                            cmd = deps.scalar_to_str(params.get("command"), "")
                            if web_required and re.search(r"\b(curl|wget)\b", cmd):
                                result = (
                                    "Command error: blocked. When web verification is required, do not use run_command "
                                    "with curl/wget to fetch web content. Use fetch_page instead."
                                )
                            else:
                                result = turn_support.run_command_with_session_cwd(
                                    deps,
                                    cmd,
                                    timeout=params.get("timeout"),
                                    shell=params.get("shell"),
                                    password=params.get("password"),
                                )
                        elif tool == "use_git":
                            result = deps.use_git(params)
                        elif tool == "write_file":
                            result = deps.write_file(params.get("path"), params.get("content"))
                        elif tool == "list_directory":
                            result = deps.list_directory(params.get("path"))
                        elif tool == "read_file":
                            result = deps.read_file(
                                params.get("path"),
                                params.get("offset"),
                                params.get("limit"),
                                max_chars=output_budget,
                            )
                        elif tool == "find_files":
                            result = deps.find_files(
                                params.get("pattern"),
                                params.get("path", "."),
                                params.get("max_results", 200),
                            )
                        elif tool == "task_list":
                            result = deps.task_list(params.get("tasks"))
                            if verbose < 1 and not result.startswith("Task list error"):
                                # Show the checklist to the user as the model works through it.
                                sink_emit({"type": "output", "text": result.rsplit("\n", 1)[0]})
                        elif tool == "ask_user":
                            ask_limit = int(deps.max_ask_user() or 0)
                            if ask_limit > 0 and ask_user_calls >= ask_limit:
                                result = (
                                    f"ask_user error: the limit of {ask_limit} question"
                                    f"{'s' if ask_limit != 1 else ''} for this request is reached. "
                                    "Make a reasonable assumption and say what you assumed."
                                )
                            else:
                                ask_user_calls += 1
                                result = _run_ask_user(deps, params)
                        elif tool == "edit_file":
                            result = deps.edit_file(
                                params.get("path"),
                                params.get("old_text"),
                                params.get("new_text"),
                                params.get("replace_all", False),
                            )
                        elif tool == "grep":
                            result = deps.grep(
                                params.get("pattern"),
                                params.get("path", "."),
                                params.get("glob_pattern") if params.get("glob_pattern") is not None else params.get("glob"),
                                params.get("max_matches", 200),
                                params.get("max_files", 8000),
                                params.get("ignore_case", False),
                            )
                        elif tool == "download_file":
                            result = deps.download_file(params.get("url"), params.get("path"))
                        elif tool == "replace_text":
                            result = deps.replace_text(
                                params.get("path"),
                                params.get("pattern"),
                                params.get("replacement"),
                                params.get("replace_all", True),
                            )
                        elif tool == "call_python":
                            result = deps.call_python(params.get("code"), params.get("globals"))
                        elif tool == "session_command":
                            result = deps.execute_session_command(
                                deps.scalar_to_str(params.get("command"), "")
                            )
                        elif mcp_registry.is_mcp_tool(tool):
                            result = deps.call_mcp_tool(tool, params if isinstance(params, dict) else {})
                        elif tool in deps.plugin_tool_handlers:
                            result = deps.plugin_tool_handlers[tool](params)
                        else:
                            result = f"Unknown tool: {tool}"
                    except KeyboardInterrupt:
                        raise
                    except BaseException as e:
                        result = deps.tool_fault_result(str(tool), e)
            if (
                deps.tool_recovery_may_run(interactive_tool_recovery)
                and not skipped_duplicate
                and not policy_blocked
                and tool in deps.tool_recovery_tools
                and deps.tool_result_indicates_retryable_failure(tool, result)
            ):
                old_params = dict(params)
                sug = deps.suggest_tool_recovery_params(
                    tool,
                    old_params,
                    result,
                    user_query,
                    primary_profile,
                    et,
                    verbose,
                )
                if sug is not None:
                    new_params, rationale = sug
                    new_fp = deps.tool_params_fingerprint(tool, new_params)
                    if new_fp == orig_fp:
                        if verbose >= 1:
                            sink_emit({"type": "output", "text": "[*] Tool recovery: proposed parameters unchanged; skip retry."})
                    elif dedupe_ok and new_fp in seen_tool_fingerprints:
                        if verbose >= 1:
                            sink_emit(
                                {
                                    "type": "output",
                                    "text": "[*] Tool recovery: proposed parameters match an earlier tool call; skip retry.",
                                }
                            )
                    elif deps.confirm_tool_recovery_retry(
                        tool,
                        old_params,
                        new_params,
                        rationale,
                        interactive_tool_recovery=interactive_tool_recovery,
                    ):
                        params = new_params
                        params = turn_support.apply_session_cwd_tool_params(tool, params, deps)
                        fp = new_fp
                        if verbose >= 1:
                            sink_emit({"type": "output", "text": f"[*] Re-running {tool} after confirmed recovery."})
                        else:
                            deps.agent_progress(f"Tool: {tool} (retry)")
                        tool_executed = True
                        if tool == "run_command":
                            cmd = deps.scalar_to_str(params.get("command"), "")
                            if web_required and re.search(r"\b(curl|wget)\b", cmd):
                                result = (
                                    "Command error: blocked. When web verification is required, do not use run_command "
                                    "with curl/wget to fetch web content. Use fetch_page instead."
                                )
                            else:
                                result = turn_support.run_command_with_session_cwd(
                                    deps,
                                    cmd,
                                    timeout=params.get("timeout"),
                                    shell=params.get("shell"),
                                    password=params.get("password"),
                                )
                        elif tool == "call_python":
                            result = deps.call_python(params.get("code"), params.get("globals"))
                        elif tool == "session_command":
                            result = deps.execute_session_command(
                                deps.scalar_to_str(params.get("command"), "")
                            )
                        elif tool == "search_web":
                            result = _run_search_web(deps, params, search_urls_seen)
                        elif tool == "fetch_page":
                            result = deps.fetch_page(params)
                        note = "[After one user-confirmed corrected retry]\n"
                        if isinstance(result, str) and not result.startswith(
                            "[After one user-confirmed corrected retry]"
                        ):
                            result = note + result
                    elif verbose >= 1:
                        sink_emit({"type": "output", "text": "[*] Tool recovery: retry not confirmed."})
            if tool == "write_file" and deliverable_wanted and not policy_blocked:
                wp = deps.scalar_to_str(params.get("path"), "").strip()
                if wp and (not str(result).startswith("Write error:")):
                    deliverable_path = wp
                    deliverable_read_ok = False
                    deliverable_file_chars = 0
            if tool == "read_file" and deliverable_wanted and deliverable_path and not policy_blocked:
                rp = deps.scalar_to_str(params.get("path"), "").strip()
                if rp == deliverable_path and (not str(result).startswith("Read error:")):
                    deliverable_read_ok = True
                    deliverable_file_chars = len(str(result))
            if not skipped_duplicate and not policy_blocked:
                # "Verified web" can come from either:
                # - search_web returning at least one URL-backed result, OR
                # - fetch_page successfully retrieving a page (the output includes a URL and is not an error).
                #
                # Previously, only search_web could satisfy this latch. In practice, fetch_page is
                # often the actual verification step (search yields thin/blocked results, then fetch
                # provides the authoritative content). Count that as "strong" too.
                if tool == "search_web" and not deps.is_tool_result_weak_for_dedup(result):
                    saw_strong_web_result = True
                    # With fetch_top_n the result includes page excerpts; count that as verification.
                    rtxt = str(result or "") if params.get("fetch_top_n") is not None else ""
                    if rtxt and "[Fetched excerpts]" in rtxt and "Excerpt:" in rtxt and "Fetch error:" not in rtxt[:200]:
                        verified_by_fetch = True
                elif tool == "fetch_page":
                    rtxt = str(result or "")
                    if (
                        rtxt
                        and not rtxt.startswith("Fetch error:")
                        and re.search(r"https?://", rtxt)
                    ):
                        saw_strong_web_result = True
                        verified_by_fetch = True
            if dedupe_ok and not skipped_duplicate and not policy_blocked:
                if orig_fp not in seen_tool_fingerprints:
                    seen_tool_fingerprints.add(orig_fp)
                if fp != orig_fp and fp not in seen_tool_fingerprints:
                    seen_tool_fingerprints.add(fp)
            deliverable_reminder = ""
            if deliverable_wanted and deliverable_path and not deliverable_read_ok:
                deliverable_reminder = (
                    f"Goal reminder (user request): {user_query}\n"
                    + deps.deliverable_followup_block(deliverable_path, native=native_transport)
                )
            elif deliverable_wanted and not deliverable_path:
                deliverable_reminder = (
                    f"Goal reminder (user request): {user_query}\n"
                    "If you will satisfy this with write_file, plan to read_file that same path before answering."
                )
            _transcript_append_tool_result(
                messages,
                raw_ollama_msg,
                response_text,
                tool,
                tool_message_content=deps.tool_result_user_message(
                    tool,
                    params,
                    result,
                    deliverable_reminder=deliverable_reminder,
                    bare=True,
                    tool_output_max=output_budget,
                ),
                user_message_content=deps.tool_result_user_message(
                    tool,
                    params,
                    result,
                    deliverable_reminder=deliverable_reminder,
                    native_transport=native_transport,
                    tool_output_max=output_budget,
                ),
                native_transport=native_transport,
            )
        else:
            _transcript_append_assistant_user(
                messages,
                raw_ollama_msg,
                response_text,
                invalid_agent_response_user_content(
                    tool_call_mode=tool_call_mode,
                    primary_profile=primary_profile,
                ),
                native_transport=native_transport,
            )
            continue
    if not answered:
        if web_required and not saw_strong_web_result:
            sink_emit(
                {
                    "type": "output",
                    "text": (
                        "Unable to verify with web: no strong search result (URL-backed) was obtained in this turn. "
                        "Refusing to answer from memory alone. "
                        "Try again with a more specific query, fetch_page on a URL the user provided, "
                        "or check network / site blocking."
                    ),
                }
            )
        elif web_required:
            sink_emit(
                {
                    "type": "output",
                    "text": (
                        "Unable to complete web verification within the step/tool budget. "
                        "Try again with a more specific query or provide a source URL to fetch."
                    ),
                }
            )
        else:
            # Out of steps with work done. Ask once more, for a report instead of another tool
            # call, so the work is not lost; the conversation is kept, so "continue" goes on.
            how_to_go_on = (
                f"(Stopped at the limit of {step_limit} steps for one request. Say \"continue\" to "
                "go on from here; /set max_agent_steps N raises the limit.)"
            )
            messages.append({"role": "user", "content": STEP_LIMIT_REPORT_REQUEST})
            report = ""
            try:
                response_text = deps.call_ollama_chat(
                    messages_for_agent_api_call(messages, agent_system_message or ""),
                    primary_profile,
                    api_et,
                    verbose=verbose,
                    include_second_opinion=include_second_opinion,
                )
                raw_ollama_msg = consume_last_ollama_raw_message()
                response_data = deps.parse_agent_json(response_text)
                consume_last_json_parse_note()
                if response_data.get("action") == "answer" and isinstance(response_data.get("answer"), str):
                    report = response_data["answer"].strip()
            except Exception:
                report = ""
            if report:
                messages.append({"role": "assistant", "content": report})
                if print_answer and not llm_streaming.assistant_answer_was_streamed():
                    sink_emit({"type": "answer", "text": report})
                sink_emit({"type": "output", "text": how_to_go_on})
                final_answer = report
                answered = True
            else:
                messages.pop()  # the request for a report got none; leave the conversation as it was
                sink_emit(
                    {"type": "output", "text": "Unable to complete the request within the step limit. " + how_to_go_on}
                )
    return answered, final_answer
