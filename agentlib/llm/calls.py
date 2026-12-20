from __future__ import annotations

import json
from contextvars import ContextVar
from typing import AbstractSet, Callable, Optional, Tuple

import requests
from requests.exceptions import HTTPError

from agentlib.sink import sink_emit
from agentlib.llm import streaming as llm_streaming
from agentlib.llm.request_options import (
    merge_hosted_request_options,
    merge_ollama_options_payload,
)


def raise_for_status_with_reason(r) -> None:
    """``raise_for_status`` that keeps what the server said was wrong.

    Ollama and hosted APIs put the reason in the body ("properties must be an object", "model
    not found"); the bare status line says nothing a user can act on.
    """
    try:
        r.raise_for_status()
    except requests.HTTPError as e:
        reason = ""
        try:
            data = r.json()
            err = data.get("error") if isinstance(data, dict) else None
            reason = str(err.get("message") if isinstance(err, dict) else err or "")
        except Exception:
            reason = (getattr(r, "text", "") or "")[:300]
        reason = " ".join(reason.split())
        if reason and reason not in str(e):
            raise requests.HTTPError(f"{e} — the server said: {reason}", response=r) from None
        raise



_THINK_FALLBACK_WARNING = (
    "Ollama rejected thinking for this model (HTTP 400); retrying without the think option.\n"
)
_NATIVE_JSON_FALLBACK_WARNING = (
    "Native Ollama tool call did not yield a usable tool_call or answer; retrying with JSON mode.\n"
)


DEFAULT_TOOL_CALL_MODE = "native"

# Per-turn scratch state: a ContextVar so concurrent turns on different threads
# (agent_tui lanes, embedders) cannot pick up each other's raw message.
def _without_reasoning(messages: list) -> list:
    """For a call that is not a step of the conversation: no message carries its reasoning."""
    from agentlib.llm import openai_compat

    return openai_compat.without_old_reasoning(messages, False)


_LAST_OLLAMA_RAW_MESSAGE: ContextVar[Optional[dict]] = ContextVar("_last_ollama_raw_message", default=None)


def consume_last_ollama_raw_message() -> Optional[dict]:
    """Return and clear the last Ollama ``message`` dict from an agent chat call."""
    msg = _LAST_OLLAMA_RAW_MESSAGE.get()
    _LAST_OLLAMA_RAW_MESSAGE.set(None)
    return msg if isinstance(msg, dict) else None


def _stash_ollama_raw_message(msg: object) -> None:
    _LAST_OLLAMA_RAW_MESSAGE.set(msg if isinstance(msg, dict) else None)


def normalize_tool_call_mode(mode: object) -> str:
    """``native`` (default) or ``json`` (Ollama ``format: json`` agent protocol)."""
    s = str(mode or DEFAULT_TOOL_CALL_MODE).strip().lower()
    if s in ("native", "tools", "ollama_tools", "ollama_native"):
        return "native"
    return "json"


def _agent_json_text_usable(agent_text: str, msg: dict) -> bool:
    """True when merged Ollama message maps to a tool call or non-empty agent answer."""
    if msg.get("tool_calls"):
        return True
    t = (agent_text or "").strip()
    if not t:
        return False
    if not t.startswith("{"):
        return True
    try:
        d = json.loads(t)
    except json.JSONDecodeError:
        return True
    if not isinstance(d, dict):
        return True
    action = d.get("action")
    if action == "tool_call":
        return bool(d.get("tool"))
    if action == "answer":
        return bool(str(d.get("answer") or "").strip())
    if action == "error":
        return True
    if action:
        return True
    return bool(t)


def _build_ollama_agent_chat_payload(
    *,
    model: str,
    messages: list,
    think_value: object,
    request_options: Optional[dict],
    native_tools: list[dict],
    use_native_tools: bool,
    num_ctx: Optional[int] = None,
) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "stream": True,
        "think": think_value,
    }
    if use_native_tools and native_tools:
        payload["tools"] = native_tools
    else:
        payload["format"] = "json"
    merge_ollama_options_payload(payload, request_options or {})
    _apply_default_num_ctx(payload, num_ctx)
    return payload


def _apply_default_num_ctx(payload: dict, num_ctx: Optional[int]) -> None:
    """Send ``options.num_ctx`` so the context window is the one the agent budgets for.

    Without it Ollama uses its own default and silently drops the oldest messages (including
    the system prompt) when the conversation outgrows it. A ``num_ctx`` the user set in
    request options wins. Every call for a model must send the same value, or Ollama reloads
    the model between calls.
    """
    if not num_ctx or int(num_ctx) <= 0:
        return
    opts = payload.get("options")
    if not isinstance(opts, dict):
        opts = {}
        payload["options"] = opts
    opts.setdefault("num_ctx", int(num_ctx))

def _emit_full_llm_prompts_if_verbose(messages: list, *, verbose: int, backend: str, model: str, format_json: bool) -> None:
    """
    Verbose level 3: emit the exact prompts (messages list) sent to the LLM.

    If ``--debug_log`` set a path via :mod:`agentlib.debug_llm_log`, the same dump is
    appended to that file only (no console/TUI spam). Otherwise ``verbose >= 3`` uses
    ``sink_emit`` as before.
    """
    from agentlib.debug_llm_log import append_llm_prompt_log, debug_llm_log_enabled

    to_file = debug_llm_log_enabled()
    to_sink = int(verbose) >= 3 and not to_file
    if not to_file and not to_sink:
        return
    try:
        header = f"[*] LLM request prompts (backend={backend}, model={model!r}, format_json={bool(format_json)}):"
        body = json.dumps(messages, ensure_ascii=False, indent=2)
        if to_file:
            append_llm_prompt_log(header + "\n" + body + "\n")
        if to_sink:
            sink_emit({"type": "output", "text": header})
            sink_emit({"type": "output", "text": body})
    except Exception:
        # Never fail the model call due to verbose printing.
        return


def _should_retry_ollama_chat_without_think(exc: BaseException, body: dict) -> bool:
    """If True, caller may retry the same /api/chat body with ``think: False``."""
    if not isinstance(exc, HTTPError) or exc.response is None:
        return False
    if exc.response.status_code != 400:
        return False
    return body.get("think") is not False


def call_ollama_plaintext(
    *,
    base_url: str,
    messages: list,
    model: str,
    think_value: object,
    merge_stream_message_chunks: Callable[..., Tuple[dict, Optional[dict], bool]],
    num_ctx: Optional[int] = None,
) -> str:
    """Ollama /api/chat without JSON format — for second-opinion reviewer text."""
    base = (base_url or "").rstrip("/")
    url = f"{base}/api/chat"
    payload = {
        "model": model,
        "messages": _without_reasoning(messages),
        "stream": True,
        "think": think_value,
    }
    _apply_default_num_ctx(payload, num_ctx)

    def run_chat(streaming: bool) -> Tuple[str, Optional[dict]]:
        body = {**payload, "stream": streaming}
        for attempt in range(2):
            try:
                if streaming:
                    with requests.post(url, json=body, stream=True, timeout=600) as r:
                        raise_for_status_with_reason(r)
                        msg, usage, _ = merge_stream_message_chunks(
                            llm_streaming.iter_ollama_ndjson_lines_from_response(r),
                            stream_chunks=False,
                        )
                    return (msg.get("content") or "").strip(), usage
                r = requests.post(url, json=body, timeout=600)
                raise_for_status_with_reason(r)
                data = r.json()
                msg = data.get("message") or {}
                usage = data.get("usage") if isinstance(data, dict) else None
                return (msg.get("content") or "").strip(), usage if isinstance(usage, dict) else None
            except HTTPError as e:
                if attempt == 0 and _should_retry_ollama_chat_without_think(e, body):
                    sink_emit({"type": "warning", "text": _THINK_FALLBACK_WARNING})
                    body = {**body, "think": False}
                    continue
                raise

    text, _usage = run_chat(streaming=True)
    if not text:
        text, _usage = run_chat(streaming=False)
    return text or "(empty reviewer response)"


def call_hosted_chat_plain(messages: list, *, base_url: str, model: str, api_key: str) -> str:
    """Non-streaming chat.completions for OpenAI-compatible APIs (OpenAI, Grok, Groq, Azure, etc.)."""
    from agentlib.llm import openai_compat

    base = (base_url or "").rstrip("/")
    url = f"{base}/chat/completions"
    headers = openai_compat.headers(base, api_key)
    body = {
        "model": model,
        "messages": openai_compat.to_openai_messages(messages),
        "stream": False,
        "temperature": 0.3,
    }
    openai_compat.apply_thinking(body, base, False)  # summaries and reviews: no thinking aloud
    try:
        r = requests.post(url, json=body, headers=headers, timeout=600 if openai_compat.is_private_server(base) else 120)
        raise_for_status_with_reason(r)
        data = r.json()
        choice0 = (data.get("choices") or [{}])[0]
        msg = choice0.get("message") or {}
        return (msg.get("content") or "").strip() or "(empty cloud response)"
    except Exception as e:
        return f"Cloud AI error: {e}"


def call_llm_json_content(
    messages: list,
    *,
    primary_profile,
    verbose: int,
    ollama_base_url: str,
    ollama_model: str,
    merge_stream_message_chunks: Callable[..., Tuple[dict, Optional[dict], bool]],
    ollama_usage_from_chat_response: Callable[[dict], Optional[dict]],
    set_last_ollama_usage: Callable[[Optional[dict]], None],
    num_ctx: Optional[int] = None,
) -> str:
    """
    One-shot model call: return assistant *content* as stored by the model.
    Does NOT run agent post-processing, so the reply can be arbitrary JSON.
    """
    prof = primary_profile
    if prof is not None and getattr(prof, "backend", "") == "hosted":
        set_last_ollama_usage(None)
        from agentlib.llm import openai_compat

        base = str(getattr(prof, "base_url", "") or "").rstrip("/")
        url = f"{base}/chat/completions"
        headers = openai_compat.headers(base, getattr(prof, "api_key", "") or "")
        body = {
            "model": getattr(prof, "model", ""),
            "messages": openai_compat.to_openai_messages(messages),
            "stream": False,
        }
        merge_hosted_request_options(
            body,
            getattr(prof, "request_options", None) or {},
            default_temperature=0.2,
        )
        _emit_full_llm_prompts_if_verbose(
            messages,
            verbose=verbose,
            backend="hosted",
            model=str(getattr(prof, "model", "") or ""),
            format_json=False,
        )
        try:
            r = requests.post(url, json=body, headers=headers, timeout=300)
            raise_for_status_with_reason(r)
            data = r.json()
            choice0 = (data.get("choices") or [{}])[0]
            msg = choice0.get("message") or {}
            text = (msg.get("content") or "").strip()
            if verbose >= 2 and text:
                sink_emit({"type": "output", "text": text})
            return text or ""
        except Exception as e:
            return json.dumps({"_call_error": f"Hosted JSON call error: {e}"})

    set_last_ollama_usage(None)
    base = (ollama_base_url or "").rstrip("/")
    url = f"{base}/api/chat"
    payload = {
        "model": ollama_model,
        "messages": _without_reasoning(messages),
        "stream": True,
        "format": "json",
        "think": False,
    }
    merge_ollama_options_payload(payload, getattr(prof, "request_options", None) or {})
    _apply_default_num_ctx(payload, num_ctx)
    _emit_full_llm_prompts_if_verbose(messages, verbose=verbose, backend="ollama", model=ollama_model, format_json=True)
    try:

        def run_once(streaming: bool) -> Tuple[str, Optional[dict]]:
            body = {**payload, "stream": streaming}
            if streaming:
                with requests.post(url, json=body, stream=True, timeout=300) as r:
                    raise_for_status_with_reason(r)
                    msg, usage, _ = merge_stream_message_chunks(
                        llm_streaming.iter_ollama_ndjson_lines_from_response(r),
                        stream_chunks=verbose >= 2,
                    )
            else:
                r = requests.post(url, json=body, timeout=300)
                raise_for_status_with_reason(r)
                data = r.json()
                msg = data.get("message") or {}
                usage = ollama_usage_from_chat_response(data)
            return ((msg.get("content") or "").strip(), usage)

        text, usage = run_once(streaming=True)
        if not text:
            text, usage = run_once(streaming=False)
        if usage:
            set_last_ollama_usage(usage)
        if verbose >= 2 and text:
            sink_emit({"type": "output", "text": "", "end": "\n"})
        return text
    except Exception as e:
        return json.dumps({"_call_error": f"Ollama JSON call error: {e}"})


# A server that no longer has the response a request names answers with one of these.
_RESPONSE_STATE_GONE = (400, 404, 409, 410, 422)


def _hosted_responses_round(
    messages: list,
    *,
    base: str,
    model: str,
    headers: dict,
    native_tools: Optional[list],
    request_options: Optional[dict],
    think_value: object,
    merge_fn: Callable[..., Tuple[dict, Optional[dict], bool]],
    stream_debug: bool,
    verbose: int,
) -> Tuple[dict, Optional[dict]]:
    """One model call over ``/responses``: ``(message, usage)``.

    Sends only what the server does not already hold when an earlier response covers the
    start of the conversation, and the whole conversation when none does or when the server
    has lost that response.
    """
    from agentlib.llm import responses_api

    tools = responses_api.to_tools(native_tools)
    sent = responses_api.plan(base, model, tools, responses_api.to_input_items(messages))
    options: dict = {}
    merge_hosted_request_options(options, request_options or {}, default_temperature=0.3)
    while True:
        body: dict = {"model": model, "input": sent.to_send, "stream": True, "store": True}
        if sent.previous_id:
            body["previous_response_id"] = sent.previous_id
        if tools:
            body["tools"] = tools
        for src, dst in (("temperature", "temperature"), ("top_p", "top_p"), ("max_tokens", "max_output_tokens")):
            if src in options:
                body[dst] = options[src]
        effort = responses_api.reasoning_effort(think_value)
        if effort is not None:
            body["reasoning"] = {"effort": effort}
        if verbose >= 2:
            sink_emit(
                {
                    "type": "debug",
                    "text": f"[DEBUG] /responses: sending {len(sent.to_send)} of {len(sent.items)} conversation items"
                    + (f" after {sent.previous_id}" if sent.previous_id else ""),
                }
            )
        info: dict = {}
        try:
            with requests.post(f"{base}/responses", json=body, headers=headers, stream=True, timeout=600) as r:
                raise_for_status_with_reason(r)
                msg, usage, _ = merge_fn(
                    responses_api.events_as_chat_chunks(llm_streaming.iter_openai_sse_data_objects(r), info),
                    stream_chunks=stream_debug,
                )
        except HTTPError as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if sent.previous_id and status in _RESPONSE_STATE_GONE:
                responses_api.forget(base, model, sent.previous_id)
                sent = sent.in_full()
                continue
            raise
        break
    msg = msg if isinstance(msg, dict) else {}
    if info.get("status") == "completed":
        responses_api.remember(base, model, sent, info.get("id") or "", msg)
    return msg, usage


_CIRCLING_NUDGE = (
    "(Note from the system: your reasoning on the last attempt went round in circles and was stopped "
    "before you did anything. Do not weigh the same points again. Take the most direct reading, "
    "act on it now, and correct it afterwards if a check shows it is wrong.)"
)


def call_hosted_agent_chat(
    messages: list,
    *,
    base_url: str,
    model: str,
    api_key: str,
    enabled_tools: Optional[AbstractSet[str]],
    verbose: int,
    message_to_agent_json_text: Callable[[dict, Optional[AbstractSet[str]]], str],
    verbose_emit_final_agent_readable: Callable[[str], None],
    request_options: Optional[dict] = None,
    merge_hosted_stream_chunks: Optional[
        Callable[..., Tuple[dict, Optional[dict], bool]]
    ] = None,
    native_tools: Optional[list] = None,
    set_last_usage: Optional[Callable[[Optional[dict]], None]] = None,
    think_value: object = None,
    api: str = "chat",
    return_reasoning: bool = False,
) -> str:
    """Agent chat with an OpenAI-compatible server (omlx, LM Studio, llama.cpp, hosted APIs).

    With ``native_tools`` the tools are sent as function definitions and the model's tool
    calls come back structured; without, the model writes its action as JSON text.

    ``api="responses"`` uses ``/responses`` and lets the server keep the conversation, so
    each call uploads only what was added since the last one (``agentlib.llm.responses_api``).
    """
    from agentlib.llm import openai_compat

    base = (base_url or "").rstrip("/")
    url = f"{base}/chat/completions"
    headers = openai_compat.headers(base, api_key)
    use_responses = str(api or "").strip().lower() == "responses"
    body = {
        "model": model,
        "messages": openai_compat.to_openai_messages(messages, return_reasoning),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if native_tools:
        body["tools"] = native_tools
    merge_hosted_request_options(body, request_options or {}, default_temperature=0.3)
    openai_compat.apply_thinking(body, base, think_value)
    _emit_full_llm_prompts_if_verbose(messages, verbose=verbose, backend="hosted", model=model, format_json=False)
    stream_debug = verbose >= 2
    if merge_hosted_stream_chunks is not None:
        merge_fn = merge_hosted_stream_chunks
    else:

        def merge_fn(sse_iter, *, stream_chunks: bool = False):
            return llm_streaming.merge_hosted_stream_chunks(
                sse_iter,
                stream_chunks=stream_chunks,
                stream_user_visible=False,
                show_thinking_enabled=lambda: False,
            )

    def one_round(think: object, nudge: str = "") -> Tuple[dict, Optional[dict]]:
        # ``nudge`` is one extra user message for this call only; it is not kept in the conversation.
        if use_responses:
            return _hosted_responses_round(
                messages + [{"role": "user", "content": nudge}] if nudge else messages,
                base=base,
                model=model,
                headers=headers,
                native_tools=native_tools,
                request_options=request_options,
                think_value=think,
                merge_fn=merge_fn,
                stream_debug=stream_debug,
                verbose=verbose,
            )
        round_body = dict(body)
        if nudge:
            round_body["messages"] = body["messages"] + [{"role": "user", "content": nudge}]
        if think is False and think_value is not False:
            round_body.pop("reasoning_effort", None)
            if openai_compat.is_private_server(base):
                round_body["chat_template_kwargs"] = {
                    **(round_body.get("chat_template_kwargs") or {}),
                    "enable_thinking": bool(think),
                }
        with requests.post(url, json=round_body, headers=headers, stream=True, timeout=600) as r:
            raise_for_status_with_reason(r)
            m, u, _ = merge_fn(llm_streaming.iter_openai_sse_data_objects(r), stream_chunks=stream_debug)
        return (m if isinstance(m, dict) else {}), u

    try:
        msg, usage = one_round(think_value)
        stopped = msg.pop("stopped", None)
        # Reasoning that goes round never ends by itself, but the same call asked again
        # usually takes another path. If it circles again, one last try goes without reasoning.
        for think, note in ((think_value, "Asking again."), (False, "Asking once more, with reasoning off.")):
            if stopped != llm_streaming.CIRCLING or msg.get("tool_calls"):
                break
            sink_emit({"type": "warning", "text": note})
            msg, usage = one_round(think, _CIRCLING_NUDGE)
            stopped = msg.pop("stopped", None)
        if stopped and not (msg.get("content") or "").strip() and not msg.get("tool_calls"):
            return json.dumps({"action": "error", "error": f"The model was stopped: {stopped}."})
        if set_last_usage is not None and usage:
            set_last_usage(usage)
        msg, cut_off = openai_compat.normalise_reply(msg if isinstance(msg, dict) else {})
        if cut_off:
            return json.dumps({"action": "error", "error": cut_off})
        if native_tools:
            _stash_ollama_raw_message(msg)
        text = message_to_agent_json_text(msg, enabled_tools).strip()
        if not text:
            return json.dumps({"action": "answer", "answer": "No response from model."})
        if verbose >= 2:
            sink_emit({"type": "output", "text": text})
            verbose_emit_final_agent_readable(text)
        return text
    except Exception as e:
        sink_emit({"type": "debug", "text": f"[DEBUG] Hosted chat error: {e}"})
        return json.dumps({"action": "error", "error": str(e)})


def call_ollama_chat(
    messages: list,
    *,
    primary_profile,
    enabled_tools: Optional[AbstractSet[str]],
    verbose: int,
    ollama_base_url: str,
    ollama_model: str,
    ollama_think_value: object,
    ollama_debug: bool,
    merge_stream_message_chunks: Callable[..., Tuple[dict, Optional[dict], bool]],
    ollama_usage_from_chat_response: Callable[[dict], Optional[dict]],
    message_to_agent_json_text: Callable[[dict, Optional[AbstractSet[str]]], str],
    verbose_emit_final_agent_readable: Callable[[str], None],
    format_ollama_usage_line: Callable[[dict], str],
    set_last_ollama_usage: Callable[[Optional[dict]], None],
    call_hosted_agent_chat_impl: Callable[..., str],
    merge_hosted_stream_chunks: Optional[
        Callable[..., Tuple[dict, Optional[dict], bool]]
    ] = None,
    ollama_tool_call_mode: str = DEFAULT_TOOL_CALL_MODE,
    for_agent_turn: bool = True,
    include_second_opinion: bool = False,
    num_ctx: Optional[int] = None,
    hosted_api: str = "chat",
    return_reasoning: bool = False,
) -> str:
    """
    Agent chat: local Ollama JSON /api/chat, or a hosted OpenAI-compatible server over
    chat.completions or (``hosted_api="responses"``) the Responses API.
    """
    prof = primary_profile
    if prof is not None and getattr(prof, "backend", "") == "hosted":
        set_last_ollama_usage(None)
        hosted_tools: list = []
        if for_agent_turn and normalize_tool_call_mode(ollama_tool_call_mode) == "native":
            from agentlib.llm.tool_schemas import ollama_tools_for_enabled as _tools_for

            hosted_tools = _tools_for(enabled_tools, include_second_opinion=include_second_opinion)
        return call_hosted_agent_chat_impl(
            messages,
            native_tools=hosted_tools,
            set_last_usage=set_last_ollama_usage,
            think_value=ollama_think_value,
            base_url=str(getattr(prof, "base_url", "") or ""),
            model=str(getattr(prof, "model", "") or ""),
            api_key=str(getattr(prof, "api_key", "") or ""),
            enabled_tools=enabled_tools,
            verbose=verbose,
            message_to_agent_json_text=message_to_agent_json_text,
            verbose_emit_final_agent_readable=verbose_emit_final_agent_readable,
            request_options=dict(getattr(prof, "request_options", None) or {}),
            merge_hosted_stream_chunks=merge_hosted_stream_chunks,
            api=hosted_api,
            return_reasoning=return_reasoning,
        )

    base = (ollama_base_url or "").rstrip("/")
    url = f"{base}/api/chat"
    from agentlib.llm.tool_schemas import ollama_tools_for_enabled

    tcm = normalize_tool_call_mode(ollama_tool_call_mode)
    use_native = for_agent_turn and tcm == "native"
    native_tools = ollama_tools_for_enabled(
        enabled_tools, include_second_opinion=include_second_opinion
    ) if use_native else []
    use_native = use_native and bool(native_tools)

    def _payload(*, native: bool) -> dict:
        from agentlib.llm import openai_compat

        return _build_ollama_agent_chat_payload(
            model=ollama_model,
            messages=openai_compat.without_old_reasoning(messages, return_reasoning),
            think_value=ollama_think_value,
            request_options=dict(getattr(prof, "request_options", None) or {}),
            native_tools=native_tools,
            use_native_tools=native,
            num_ctx=num_ctx,
        )

    payload = _payload(native=use_native)
    _emit_full_llm_prompts_if_verbose(
        messages,
        verbose=verbose,
        backend="ollama",
        model=ollama_model,
        format_json=not use_native,
    )
    stream_llm = verbose >= 2

    stopped: dict = {"why": None}  # why the last streamed reply was cut off, if it was

    def run_chat(payload_body: dict, *, streaming: bool) -> Tuple[str, Optional[dict], bool, dict]:
        body = {**payload_body, "stream": streaming}
        last_msg: dict = {}
        stopped["why"] = None
        for attempt in range(2):
            try:
                if streaming:
                    # Reasoning that circles is stopped by the merge. Ask again with a note
                    # that it circled, then once more without reasoning (as for hosted servers).
                    nudged = {**body, "messages": list(body.get("messages") or []) + [{"role": "user", "content": _CIRCLING_NUDGE}]}
                    retries = [("Asking again.", nudged), ("Asking once more, with reasoning off.", {**nudged, "think": False})]
                    send = body
                    while True:
                        with requests.post(url, json=send, stream=True, timeout=600) as r:
                            raise_for_status_with_reason(r)
                            msg, usage, streamed = merge_stream_message_chunks(
                                llm_streaming.iter_ollama_ndjson_lines_from_response(r),
                                stream_chunks=stream_llm,
                            )
                        stopped["why"] = msg.pop("stopped", None) if isinstance(msg, dict) else None
                        if stopped["why"] != llm_streaming.CIRCLING or msg.get("tool_calls") or not retries:
                            break
                        note, send = retries.pop(0)
                        sink_emit({"type": "warning", "text": note})
                    last_msg = msg if isinstance(msg, dict) else {}
                    _stash_ollama_raw_message(last_msg)
                    if ollama_debug:
                        sink_emit({"type": "debug", "text": f"[DEBUG] Ollama merged message: {msg!r}"})
                    text = message_to_agent_json_text(msg, enabled_tools)
                    return text, usage, streamed, last_msg
                r = requests.post(url, json=body, timeout=600)
                raise_for_status_with_reason(r)
                data = r.json()
                if ollama_debug:
                    sink_emit({"type": "debug", "text": f"[DEBUG] Ollama API response: {data!r}"})
                msg = data.get("message") or {}
                last_msg = msg if isinstance(msg, dict) else {}
                _stash_ollama_raw_message(last_msg)
                text = message_to_agent_json_text(msg, enabled_tools)
                usage = ollama_usage_from_chat_response(data)
                if stream_llm and text.strip():
                    sink_emit({"type": "output", "text": text})
                if stream_llm and text.strip():
                    return text, usage, True, last_msg
                return text, usage, False, last_msg
            except HTTPError as e:
                if attempt == 0 and _should_retry_ollama_chat_without_think(e, body):
                    sink_emit({"type": "warning", "text": _THINK_FALLBACK_WARNING})
                    body = {**body, "think": False}
                    continue
                if attempt == 0 and getattr(e.response, "status_code", 0) == 500:
                    # Ollama answers 500 when it cannot parse the tool call the model wrote.
                    # Output is sampled, so asking again usually produces a well-formed one.
                    continue
                raise
        return "", None, False, last_msg

    def _run_chat_with_optional_stream(payload_body: dict) -> Tuple[str, Optional[dict], bool, dict]:
        text, usage, streamed, msg = run_chat(payload_body, streaming=True)
        text = text.strip()
        if not text and stopped["why"] == llm_streaming.CIRCLING:
            # Three attempts circled. Asking again unstreamed, where nothing could stop it,
            # would only hang.
            raise RuntimeError(f"The model was stopped: {stopped['why']}.")
        if not text:
            text2, usage2, streamed2, msg2 = run_chat(payload_body, streaming=False)
            text = text2.strip()
            if usage2:
                usage = usage2
            streamed = streamed or streamed2
            msg = msg2
        return text, usage, streamed, msg

    try:
        text, usage, streamed, msg = _run_chat_with_optional_stream(payload)
        if use_native and not _agent_json_text_usable(text, msg):
            sink_emit({"type": "warning", "text": _NATIVE_JSON_FALLBACK_WARNING})
            json_payload = _payload(native=False)
            text, usage, streamed, _msg = run_chat(json_payload, streaming=True)
            text = text.strip()
            if not text:
                text2, usage2, streamed2, _ = run_chat(json_payload, streaming=False)
                text = text2.strip()
                if usage2:
                    usage = usage2
                streamed = streamed or streamed2
        if usage:
            set_last_ollama_usage(usage)
        if stream_llm:
            if streamed:
                sink_emit({"type": "output", "text": "", "end": "\n"})
            if text:
                verbose_emit_final_agent_readable(text)
        if stream_llm and usage:
            sink_emit({"type": "output", "text": format_ollama_usage_line(usage)})
        if not text:
            return json.dumps({"action": "answer", "answer": "No response from model."})
        return text
    except Exception as e:
        sink_emit({"type": "debug", "text": f"[DEBUG] Request error: {e}"})
        return json.dumps({"action": "error", "error": str(e)})
