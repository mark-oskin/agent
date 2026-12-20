"""Optional compaction of chat history when approaching context limits."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional, cast

from agentlib.llm.profile import LlmProfile
from agentlib.llm.token_estimate import CharsPerTokenEstimator, get_default_chars_per_token_estimator


def approx_message_tokens(
    messages: list,
    *,
    estimator: Optional[CharsPerTokenEstimator] = None,
) -> int:
    """A deliberately high estimate of what ``messages`` cost in the prompt.

    Counts what the model is sent, not only the text: the arguments of earlier tool calls
    (a ``write_file`` carries the whole file) are part of the prompt too. Code and JSON run
    near 3 characters a token, well under prose, so the divisor is capped there: an
    estimate that is low lets the window fill up, and the reply is then cut off.
    """
    est = estimator or get_default_chars_per_token_estimator()
    cpt = max(1.0, min(float(est.chars_per_token), _CAUTIOUS_CHARS_PER_TOKEN))
    total = 8 * max(1, len(messages))
    # Reasoning is sent back for the request being worked on: after the last user message.
    reasoning_from = 0
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], dict) and messages[i].get("role") == "user":
            reasoning_from = i + 1
            break
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            continue
        chars = 0
        c = m.get("content")
        if isinstance(c, str):
            chars += len(c)
        if i >= reasoning_from and m.get("role") == "assistant" and isinstance(m.get("thinking"), str):
            chars += len(m["thinking"])
        calls = m.get("tool_calls")
        if calls:
            try:
                chars += len(json.dumps(calls, ensure_ascii=False, default=str))
            except Exception:
                chars += len(str(calls))
        total += int(chars / cpt) + (1 if chars else 0)
    return total


_CAUTIOUS_CHARS_PER_TOKEN = 3.2
# With this little of the window left a reply cannot be trusted to fit.
_MIN_REPLY_ROOM_TOKENS = 1024
_SHORTENED_NOTE = "\n[... {n} characters removed to fit the context window ...]\n"


def _shorten_message(m: dict, keep_chars: int) -> dict:
    """``m`` with long text (and long tool-call arguments) cut to about ``keep_chars``."""
    out = dict(m)
    c = out.get("content")
    if isinstance(c, str) and len(c) > keep_chars:
        half = max(100, keep_chars // 2)
        out["content"] = c[:half] + _SHORTENED_NOTE.format(n=len(c) - 2 * half) + c[-half:]
    t = out.get("thinking")
    if isinstance(t, str) and len(t) > keep_chars:
        out["thinking"] = t[-keep_chars:]  # the end of the reasoning is where the plan was settled
    calls = out.get("tool_calls")
    if isinstance(calls, list):
        new_calls = []
        for call in calls:
            fn = call.get("function") if isinstance(call, dict) else None
            args = fn.get("arguments") if isinstance(fn, dict) else None
            if isinstance(args, dict) and len(json.dumps(args, default=str)) > keep_chars:
                short = {
                    k: (v[: keep_chars // 4] + _SHORTENED_NOTE.format(n=len(v) - keep_chars // 4) if isinstance(v, str) and len(v) > keep_chars // 2 else v)
                    for k, v in args.items()
                }
                call = {**call, "function": {**fn, "arguments": short}}
            new_calls.append(call)
        out["tool_calls"] = new_calls
    return out


def context_limit_tokens(
    profile: Optional[LlmProfile],
    *,
    settings_get_int: Callable[[tuple, int], int],
) -> int:
    lim = settings_get_int(("agent", "context_tokens"), 0)
    if lim > 0:
        return lim
    if profile is not None and getattr(profile, "backend", "") == "hosted":
        return settings_get_int(("agent", "hosted_context_tokens"), 131072)
    return settings_get_int(("agent", "ollama_context_tokens"), 131072)


def summarize_conversation_for_context(
    *,
    profile: Optional[LlmProfile],
    user_query: str,
    text: str,
    call_hosted_chat_plain: Callable,
    call_ollama_plaintext: Callable[[list, str], str],
    ollama_model: str,
    max_words: int = 400,
) -> str:
    prompt = (
        "Summarize the conversation so far so the assistant can carry on from the summary alone.\n"
        "Keep, word for word: every specific value that was found or decided (numbers, names, "
        "constants, versions, dates, file paths, URLs, commands and their outcomes), which tool or "
        "file each came from, the user's goals and constraints, decisions made, errors met, and the "
        "next steps.\n"
        "Write the facts as a list, one per line, each complete on its own "
        "(\"MAX_SHELLS is 8, in agentlib/shells.py\", not \"the value was found\").\n"
        "Omit: chit-chat, repeated content, and raw tool output that holds no fact worth keeping.\n"
        f"Output plain text only (NOT JSON), at most about {int(max_words)} words.\n\n"
        f"User's current request:\n{user_query}\n\n"
        "Conversation to summarize:\n"
        f"{text}\n"
    )
    msgs = [
        {"role": "system", "content": "You are a summarizer. Output plain text only."},
        {"role": "user", "content": prompt},
    ]
    if profile is not None and profile.backend == "hosted":
        return call_hosted_chat_plain(msgs, profile)
    return call_ollama_plaintext(msgs, ollama_model)


_SUMMARY_TOOL_RESULT_CHARS = 2000
_SUMMARY_TOOL_ARG_CHARS = 300


def summary_word_budget(tokens_to_summarise: int, window_tokens: int) -> int:
    """How long a summary may be: more for more material, within what the window can spare.

    A fixed few hundred words is fine for a short exchange and throws nearly everything away
    when the material is a hundred thousand tokens.
    """
    by_material = max(250, int(tokens_to_summarise) // 20)
    by_window = max(250, int(window_tokens) // 16)
    return int(min(by_material, by_window, 4000))


def format_messages_for_summary(messages: list) -> str:
    """The conversation as text for the summariser: what was said, which tools were called
    with what, and what they returned (long results cut in the middle)."""
    lines = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        content = m.get("content")
        content = content.strip() if isinstance(content, str) else ""
        if role == "tool":
            name = str(m.get("tool_name") or m.get("name") or "").strip()
            role = f"tool result ({name})" if name else "tool result"
            if len(content) > _SUMMARY_TOOL_RESULT_CHARS:
                half = _SUMMARY_TOOL_RESULT_CHARS // 2
                content = content[:half] + f"\n[... {len(content) - 2 * half} characters left out ...]\n" + content[-half:]
        calls = []
        for call in m.get("tool_calls") or []:
            fn = call.get("function") if isinstance(call, dict) else None
            if not isinstance(fn, dict):
                continue
            args = fn.get("arguments")
            if isinstance(args, dict):
                shown = ", ".join(
                    f"{k}={(v[:_SUMMARY_TOOL_ARG_CHARS] + '…' if isinstance(v, str) and len(v) > _SUMMARY_TOOL_ARG_CHARS else v)!r}"
                    for k, v in args.items()
                )
            else:
                shown = str(args or "")[:_SUMMARY_TOOL_ARG_CHARS]
            calls.append(f"called tool {fn.get('name')}({shown})")
        body = "\n".join(x for x in (content, "\n".join(calls)) if x)
        if body:
            lines.append(f"{role}:\n{body}\n")
    return "\n".join(lines).strip()


def maybe_compact_context_window(
    messages: list,
    *,
    user_query: str,
    primary_profile: Optional[LlmProfile],
    verbose: int,
    context_cfg: Optional[dict] = None,
    settings_get_bool: Callable[[tuple, bool], bool],
    settings_get_int: Callable[[tuple, int], int],
    call_hosted_chat_plain: Callable,
    call_ollama_plaintext: Callable[[list, str], str],
    ollama_model: str,
    summarize_conversation_fn: Optional[Callable[..., str]] = None,
    chars_per_token_estimator: Optional[CharsPerTokenEstimator] = None,
    overhead_tokens: int = 0,
    force: bool = False,
) -> list:
    """Summarise older messages when the prompt nears the context window.

    ``overhead_tokens`` is what is sent besides ``messages``: the system prompt and the tool
    definitions. ``force`` compacts now, whatever the estimate says (a reply was just cut off).
    """
    cfg = context_cfg if isinstance(context_cfg, dict) else {}
    enabled = bool(cfg.get("enabled", True))
    if not enabled and not force:
        return messages

    trigger_frac = float(cfg.get("trigger_frac", 0.75))
    target_frac = float(cfg.get("target_frac", 0.55))
    keep_tail = int(cfg.get("keep_tail_messages", 12))

    trigger_frac = max(0.05, min(0.95, trigger_frac))
    target_frac = max(0.05, min(trigger_frac, target_frac))
    keep_tail = max(4, keep_tail)

    limit = int(cfg.get("tokens", 0) or 0)
    if limit <= 0:
        limit = context_limit_tokens(primary_profile, settings_get_int=settings_get_int)
    if limit <= 0:
        return messages
    overhead = max(0, int(overhead_tokens or 0))
    # What the messages may use: the window less the fixed part of the prompt.
    budget = max(_MIN_REPLY_ROOM_TOKENS, limit - overhead)
    approx = approx_message_tokens(messages, estimator=chars_per_token_estimator)
    if not force and approx <= int(budget * trigger_frac):
        return messages
    target = int(budget * target_frac)
    est = chars_per_token_estimator or get_default_chars_per_token_estimator()
    cpt = max(1.0, min(float(est.chars_per_token), _CAUTIOUS_CHARS_PER_TOKEN))

    head: list = []
    rest = list(messages)
    if rest and isinstance(rest[0], dict) and rest[0].get("role") == "system":
        head.append(rest[0])
        rest = rest[1:]
    # A few very large messages (a big file read, a long write) fill a window as surely as
    # many small ones: keep fewer recent messages whole, down to the last two.
    while keep_tail > 2 and (
        len(rest) <= keep_tail + 2
        or approx_message_tokens(rest[-keep_tail:], estimator=chars_per_token_estimator) > target // 2
    ):
        keep_tail = max(2, keep_tail // 2)

    def _fitted(msgs: list) -> list:
        """Shorten the largest messages until the whole fits the target."""
        out = list(msgs)
        for share in (4, 8, 16, 32):
            if approx_message_tokens([*head, *out], estimator=chars_per_token_estimator) <= target:
                break
            keep_chars = max(400, int(target * cpt) // share)
            out = [_shorten_message(m, keep_chars) if isinstance(m, dict) else m for m in out]
        return out

    if len(rest) <= keep_tail:
        fitted = _fitted(rest)
        return [*head, *fitted] if fitted != rest else messages

    tail = rest[-keep_tail:]
    to_summarize = rest[:-keep_tail]
    # A tool result must not be left without the call it answers.
    while tail and isinstance(tail[0], dict) and tail[0].get("role") == "tool" and to_summarize:
        to_summarize.append(tail.pop(0))
    text = format_messages_for_summary(to_summarize)
    if not text.strip():
        fitted = _fitted(rest)
        return [*head, *fitted] if fitted != rest else messages
    # The summariser has the same window: give it no more than half of it.
    max_chars = int(limit * cpt * 0.5)
    if len(text) > max_chars:
        text = text[: max_chars // 3] + _SHORTENED_NOTE.format(n=len(text) - max_chars) + text[-(2 * max_chars) // 3 :]

    summarizer = summarize_conversation_fn or summarize_conversation_for_context
    kwargs = dict(
        profile=primary_profile,
        user_query=user_query,
        text=text,
        call_hosted_chat_plain=call_hosted_chat_plain,
        call_ollama_plaintext=call_ollama_plaintext,
        ollama_model=ollama_model,
    )
    if summarize_conversation_fn is None:
        kwargs["max_words"] = summary_word_budget(
            approx_message_tokens(to_summarize, estimator=chars_per_token_estimator), limit
        )
    summary = summarizer(**kwargs)
    summary = cast(str, summary).strip()
    if not summary:
        return messages

    summary_msg = {
        "role": "system",
        "content": (
            "Running conversation summary (auto-generated to fit context window):\n"
            f"{summary}"
        ),
    }
    new_messages = [*head, summary_msg, *_fitted(tail)]
    if verbose >= 3:
        from agentlib.sink import sink_emit

        sink_emit(
            {
                "type": "debug",
                "text": (
                    f"[DEBUG] context manager compacted messages: ~{approx} -> "
                    f"~{approx_message_tokens(new_messages, estimator=chars_per_token_estimator)} tokens"
                ),
            }
        )
    return new_messages


_RE_WORDS = re.compile(r"\S+")


def count_words(text: str) -> int:
    return len(_RE_WORDS.findall((text or "").strip()))


def _truncate_to_max_words(text: str, max_words: int) -> str:
    words = _RE_WORDS.findall((text or "").strip())
    if len(words) <= max_words:
        return (text or "").strip()
    return " ".join(words[:max_words]) + "\n…(truncated to word budget)\n"


def _truncate_to_approx_tokens(
    text: str,
    max_tokens: int,
    *,
    estimator: Optional[CharsPerTokenEstimator] = None,
) -> str:
    est = estimator or get_default_chars_per_token_estimator()
    cap = est.char_cap_for_token_budget(max_tokens)
    t = (text or "").strip()
    if len(t) <= cap:
        return t
    return t[: cap - 40].rstrip() + "\n…(truncated to token budget)\n"


def llm_compress_transcript_for_repl(
    *,
    profile: Optional[LlmProfile],
    transcript: str,
    constraint_kind: str,
    constraint_value: int,
    call_hosted_chat_plain: Callable[[list, Any], str],
    call_ollama_plaintext: Callable[[list, str], str],
    ollama_model: str,
    chars_per_token_estimator: Optional[CharsPerTokenEstimator] = None,
) -> str:
    """
    Ask the primary LLM to compress a transcript for continued conversation.

    ``constraint_kind`` is ``"approx_tokens"`` (aim under ~N heuristic tokens) or ``"max_words"``
    (hard cap on words in the model output).
    """
    t = (transcript or "").strip()
    if not t:
        return ""

    if constraint_kind == "max_words":
        n = max(1, int(constraint_value))
        constraint_line = (
            f"Your entire reply must be at most {n} words. "
            "Count words in the final text only; stay under the limit."
        )
        post_trim = lambda s: _truncate_to_max_words(s, n)
    elif constraint_kind == "approx_tokens":
        est = chars_per_token_estimator or get_default_chars_per_token_estimator()
        tok = max(32, int(constraint_value))
        approx_chars = est.char_cap_for_token_budget(tok)
        constraint_line = (
            f"Your entire reply must fit within approximately {tok} tokens "
            f"(aim well under ~{approx_chars} characters of body text; be concise)."
        )
        post_trim = lambda s: _truncate_to_approx_tokens(s, tok, estimator=est)
    else:
        raise ValueError(f"unknown constraint_kind: {constraint_kind!r}")

    prompt = (
        "You are compressing a prior chat transcript so the assistant can continue with less context.\n\n"
        "Preserve: user goals, constraints, decisions, file paths, commands run, errors, open questions, "
        "and technical facts the user cares about.\n"
        "Omit: chit-chat, repeated content, and raw tool dumps unless a short conclusion is impossible "
        "without them.\n\n"
        "Write plain text or light markdown as one cohesive summary of what matters for the next turns "
        "(not a screenplay unless necessary).\n\n"
        f"{constraint_line}\n\n"
        "Do not preface with phrases like 'Here is a summary'. Do not comment on these instructions.\n\n"
        "Transcript to compress:\n---\n"
        f"{t}\n---\n"
    )
    msgs = [
        {"role": "system", "content": "You compress conversation transcripts. Output only the compressed text."},
        {"role": "user", "content": prompt},
    ]
    if profile is not None and getattr(profile, "backend", "") == "hosted":
        raw = call_hosted_chat_plain(msgs, profile)
    else:
        raw = call_ollama_plaintext(msgs, ollama_model)
    out = cast(str, raw).strip()
    if not out:
        return ""
    return post_trim(out)
