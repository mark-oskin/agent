"""Merge Ollama /api/chat and hosted OpenAI-style SSE streams into one assistant message."""

from __future__ import annotations

import codecs
import json
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Tuple

from agentlib.agent_json import _extract_json_string_field
from agentlib.llm.gen_rate import GenRateTracker
from agentlib.llm.token_estimate import CharsPerTokenEstimator, estimate_tokens_from_text
from agentlib.sink import sink_emit

_assistant_answer_streamed: ContextVar[bool] = ContextVar("_assistant_answer_streamed", default=False)

_TOOL_ACTION_RE = re.compile(r'"action"\s*:\s*"tool_call"', re.IGNORECASE)
_ANSWER_ACTION_RE = re.compile(r'"action"\s*:\s*"answer"', re.IGNORECASE)
_BARE_TOOL_JSON_RE = re.compile(
    r'^\s*\{\s*"(query|url|urls|command|path|pattern|script|draft_answer)"\s*:',
    re.IGNORECASE,
)


def reset_assistant_answer_streamed() -> None:
    from agentlib.sink import reset_cli_answer_display

    _assistant_answer_streamed.set(False)
    reset_cli_answer_display()


def assistant_answer_was_streamed() -> bool:
    from agentlib.sink import cli_answer_display_nonempty

    return bool(_assistant_answer_streamed.get()) or cli_answer_display_nonempty()


class StreamStopped(BaseException):
    """The reply being read was stopped on purpose (see :func:`stoppable`). Not an error:
    it passes the handlers that retry or report a failed call."""


_stop_check: ContextVar[Optional[Callable[[], bool]]] = ContextVar("_stream_stop_check", default=None)


@contextmanager
def stoppable(check: Optional[Callable[[], bool]]):
    """While this is open, a reply being streamed on this thread is given up with
    :class:`StreamStopped` as soon as ``check()`` is true. Closing the connection is what
    makes the server stop generating."""
    token = _stop_check.set(check)
    try:
        yield
    finally:
        _stop_check.reset(token)


def _stop_if_asked() -> None:
    check = _stop_check.get()
    if check is not None and check():
        raise StreamStopped()


def iter_ollama_ndjson_lines_from_response(response) -> Iterator[str]:
    """
    Yield complete newline-delimited JSON lines from a streamed Ollama ``/api/chat`` body.

    Unlike ``Response.iter_lines``, this reassembles UTF-8 across arbitrary TCP chunk
    boundaries (multi-byte characters and NDJSON records are not split incorrectly)
    and yields the last record even when the server closes without a trailing newline.
    """
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    buf = ""
    for chunk in response.iter_content(chunk_size=65536, decode_unicode=False):
        _stop_if_asked()
        if not chunk:
            continue
        if not isinstance(chunk, bytes):
            chunk = bytes(chunk)
        buf += decoder.decode(chunk, final=False)
        while True:
            idx = buf.find("\n")
            if idx < 0:
                break
            raw_line = buf[:idx]
            buf = buf[idx + 1 :]
            line = raw_line.rstrip("\r").strip()
            if line:
                yield line
    buf += decoder.decode(b"", final=True)
    tail = buf.rstrip("\r\n").strip()
    if tail:
        yield tail


def iter_openai_sse_data_objects(response) -> Iterator[dict]:
    """Yield parsed JSON objects from an OpenAI-style ``data: {...}`` SSE body."""
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    buf = ""
    for chunk in response.iter_content(chunk_size=65536, decode_unicode=False):
        _stop_if_asked()
        if not chunk:
            continue
        if not isinstance(chunk, bytes):
            chunk = bytes(chunk)
        buf += decoder.decode(chunk, final=False)
        while True:
            idx = buf.find("\n")
            if idx < 0:
                break
            line = buf[:idx].rstrip("\r")
            buf = buf[idx + 1 :]
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                yield {"_sse_done": True}
                return
            if not payload:
                continue
            try:
                yield json.loads(payload)
            except json.JSONDecodeError:
                continue
    buf += decoder.decode(b"", final=True)
    for line in buf.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            yield {"_sse_done": True}
            return
        if not payload:
            continue
        try:
            yield json.loads(payload)
        except json.JSONDecodeError:
            continue


def merge_tool_arguments_delta(old_a, new_a):
    """Combine streamed `arguments` chunks without duplicating full JSON objects."""
    if old_a is None:
        return new_a
    if new_a is None:
        return old_a
    if isinstance(old_a, dict) and isinstance(new_a, dict):
        return {**old_a, **new_a}
    if isinstance(old_a, str) and isinstance(new_a, str):
        o, n = old_a.strip(), new_a.strip()
        if not o:
            return new_a
        if not n:
            return old_a
        merged = old_a + new_a
        for cand in (merged, new_a, old_a):
            try:
                json.loads(cand)
                return cand
            except json.JSONDecodeError:
                continue
        return merged
    if isinstance(new_a, dict):
        return new_a
    return old_a


def merge_partial_tool_calls(prev, new):
    """Merge streaming tool_call fragments (Ollama/OpenAI-style deltas)."""
    if not new:
        return prev or []
    if not prev:
        return new
    by_idx = {}
    for tc in prev:
        i = tc.get("index", 0)
        by_idx[i] = tc
    for tc in new:
        i = tc.get("index", 0)
        if i not in by_idx:
            by_idx[i] = tc
            continue
        old = by_idx[i]
        fn_old = (old.get("function") or {}) if isinstance(old.get("function"), dict) else {}
        fn_new = (tc.get("function") or {}) if isinstance(tc.get("function"), dict) else {}
        name = (fn_new.get("name") or fn_old.get("name") or "").strip()
        merged_args = merge_tool_arguments_delta(fn_old.get("arguments"), fn_new.get("arguments"))
        by_idx[i] = {
            **old,
            **tc,
            "function": {
                **fn_old,
                **fn_new,
                "name": name,
                "arguments": merged_args,
            },
        }
    return [by_idx[k] for k in sorted(by_idx.keys())]


def ollama_usage_from_chat_response(data: dict) -> Optional[dict]:
    """Extract token/duration stats Ollama includes on /api/chat (esp. final stream chunk)."""
    if not isinstance(data, dict):
        return None
    out: dict = {}
    for k in ("prompt_eval_count", "eval_count"):
        v = data.get(k)
        if isinstance(v, int) and v >= 0:
            out[k] = v
    for k in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration"):
        v = data.get(k)
        if isinstance(v, int) and v >= 0:
            out[k] = v
    return out or None


# A cumulative re-send only counts once the buffer is this long: shorter prefixes occur in
# ordinary token streams (the buffer ``{"`` followed by the token ``{"`` of a nested object).
_CUMULATIVE_MIN_CHARS = 8
_AGENT_OBJECT_START = re.compile(r'^\s*\{\s*"action"')


def merge_stream_content(acc: str, chunk: str) -> str:
    """
    Merge one streamed fragment into the accumulated message text.

    Streams are token deltas, so the default is plain concatenation. A chunk must never be
    dropped or allowed to replace the buffer just because it resembles the start of it: the
    token ``{"`` opening a nested object, a repeated word, or a second ``- `` bullet all do.

    Two exceptions, each needing strong evidence:

    - cumulative senders: the chunk repeats the whole buffer (at least
      ``_CUMULATIVE_MIN_CHARS`` long) and may extend it;
    - a restart: the chunk begins a new agent object (``{"action"...``) after earlier text.
    """
    if not chunk:
        return acc
    if not acc:
        return chunk
    if len(acc) >= _CUMULATIVE_MIN_CHARS and chunk.startswith(acc):
        return chunk
    if _stream_content_is_fresh_json_object(acc, chunk):
        return chunk
    return acc + chunk


def _stream_content_is_fresh_json_object(acc: str, chunk: str) -> bool:
    """True when ``chunk`` restarts the reply with a new agent object instead of continuing ``acc``."""
    if not acc or not chunk:
        return False
    if len(acc) >= _CUMULATIVE_MIN_CHARS and chunk.startswith(acc):
        return False
    return bool(_AGENT_OBJECT_START.match(chunk))


def _merge_stream_content(acc: str, chunk: str) -> str:
    return merge_stream_content(acc, chunk)


def _content_indicates_tool_call(content: str, tool_calls) -> bool:
    if tool_calls:
        return True
    head = (content or "")[:4096]
    if _TOOL_ACTION_RE.search(head):
        return True
    if re.search(r'"tool_calls"\s*:', head):
        return True
    return False


@dataclass
class _VisibleStreamState:
    answer_emitted_snapshot: str = ""
    thinking_open: bool = False
    tool_mode: Optional[bool] = None
    streamed_content: bool = False
    gen_rate: GenRateTracker = field(default_factory=GenRateTracker)
    last_eval_count: int = 0
    has_ollama_eval: bool = False
    cpt_estimator: Optional[CharsPerTokenEstimator] = None
    made_chars: int = 0  # everything this call has produced so far: reasoning, reply, tool-call arguments
    made_told_at: float = float("-inf")

    def reset_answer_stream(self, *, stream_user_visible: bool = False) -> None:
        """The model restarted its reply: what was shown so far is superseded."""
        had_text = bool(self.answer_emitted_snapshot)
        self.answer_emitted_snapshot = ""
        self.tool_mode = None
        if stream_user_visible and had_text:
            sink_emit({"type": "answer_reset"})

    def finish_answer_stream(self, *, stream_user_visible: bool = False) -> None:
        """The generation ended: the reply text shown for it is complete."""
        if stream_user_visible and self.answer_emitted_snapshot:
            sink_emit({"type": "answer_commit"})
        self.answer_emitted_snapshot = ""

    def show_thinking(self, chunk: str) -> None:
        self.thinking_open = True
        sink_emit({"type": "thinking", "text": chunk, "end": "", "partial": True})

    def finish_thinking(self) -> None:
        if self.thinking_open:
            self.thinking_open = False
            sink_emit({"type": "thinking_done"})


def _emit_gen_rate(state: _VisibleStreamState, *, stream_user_visible: bool) -> None:
    if not stream_user_visible:
        return
    rate = state.gen_rate.sample_interval(min_elapsed=0.2)
    if rate is not None:
        sink_emit({"type": "gen_rate", "tok_per_sec": rate})


def _note_generated(state: _VisibleStreamState, text: object, *, stream_user_visible: bool) -> None:
    """Tell the front end, about once a second, roughly how many tokens this call has produced.

    It lets a page show that work is going on while nothing else can be shown: during
    reasoning that is hidden, and while the arguments of a tool call (a whole file, say) are
    being written. The event is ``gen_rate`` with ``tokens`` and no ``tok_per_sec``.
    """
    if not stream_user_visible or not text:
        return
    state.made_chars += len(str(text))
    now = time.monotonic()
    if now - state.made_told_at >= 1.0:
        state.made_told_at = now
        sink_emit({"type": "gen_rate", "tokens": max(1, state.made_chars // 4)})


def _tool_call_delta_text(delta_calls: object) -> str:
    out = []
    for tc in delta_calls if isinstance(delta_calls, list) else []:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict):
            out.append(str(fn.get("name") or ""))
            args = fn.get("arguments")
            out.append(args if isinstance(args, str) else ("" if args is None else json.dumps(args)))
    return "".join(out)


def _record_gen_tokens(
    state: _VisibleStreamState, n: int, *, stream_user_visible: bool
) -> None:
    if not stream_user_visible or n <= 0:
        return
    state.gen_rate.add_tokens(n)


def _record_thinking_chunk_tokens(
    tchunk: str, state: _VisibleStreamState, *, stream_user_visible: bool
) -> None:
    """Count streamed reasoning tokens toward gen rate (Ollama eval_count already tracks)."""
    if not tchunk or state.has_ollama_eval:
        return
    _record_gen_tokens(
        state,
        estimate_tokens_from_text(tchunk, estimator=state.cpt_estimator),
        stream_user_visible=stream_user_visible,
    )


def _record_ollama_eval_from_chunk(
    data: dict,
    state: _VisibleStreamState,
    *,
    stream_user_visible: bool,
    ollama_usage_from_chat_response_fn: Callable[[dict], Optional[dict]],
) -> None:
    if not stream_user_visible:
        return
    usage = ollama_usage_from_chat_response_fn(data)
    if not usage or "eval_count" not in usage:
        return
    ec = usage["eval_count"]
    if not isinstance(ec, int) or ec < state.last_eval_count:
        return
    delta = ec - state.last_eval_count
    state.last_eval_count = ec
    state.has_ollama_eval = True
    _record_gen_tokens(state, delta, stream_user_visible=stream_user_visible)


def _content_should_stream_as_plain_answer(content: str) -> bool:
    """True when accumulated content is user-facing prose, not JSON tool/agent protocol."""
    text = (content or "").strip()
    if not text:
        return False
    head = text[:4096]
    if _TOOL_ACTION_RE.search(head):
        return False
    if not text.lstrip().startswith("{"):
        return True
    if _ANSWER_ACTION_RE.search(head):
        return False
    if _BARE_TOOL_JSON_RE.match(text):
        return False
    return False


def _emit_visible_answer_text(
    answer: str,
    state: _VisibleStreamState,
    *,
    stream_user_visible: bool,
) -> None:
    if not answer or answer == state.answer_emitted_snapshot:
        return
    prev = state.answer_emitted_snapshot
    if prev and not answer.startswith(prev):
        state.reset_answer_stream(stream_user_visible=stream_user_visible)
        prev = ""
    delta = answer[len(prev) :]
    state.answer_emitted_snapshot = answer
    sink_emit({"type": "answer", "text": answer, "end": "", "partial": True, "flush": True})
    _assistant_answer_streamed.set(True)
    state.streamed_content = True
    if not state.has_ollama_eval and not state.tool_mode:
        _record_gen_tokens(
            state,
            estimate_tokens_from_text(delta, estimator=state.cpt_estimator),
            stream_user_visible=stream_user_visible,
        )


def _emit_visible_answer_delta(
    content: str, state: _VisibleStreamState, *, stream_user_visible: bool
) -> None:
    answer = _extract_json_string_field(
        content, "answer", allow_unterminated=True, use_last=True
    )
    if answer is not None:
        _emit_visible_answer_text(answer, state, stream_user_visible=stream_user_visible)
        return
    if _content_should_stream_as_plain_answer(content):
        _emit_visible_answer_text(content, state, stream_user_visible=stream_user_visible)


def _apply_content_chunk(
    acc_content: str,
    chunk: str,
    *,
    stream_chunks: bool,
    stream_user_visible: bool,
    state: _VisibleStreamState,
    tool_calls,
) -> None:
    if stream_chunks:
        sink_emit({"type": "output", "text": chunk, "end": "", "partial": True})
        state.streamed_content = True
    if not stream_user_visible or not chunk:
        return
    if state.tool_mode is None and _content_indicates_tool_call(acc_content, tool_calls):
        state.tool_mode = True
    if state.tool_mode:
        return
    state.tool_mode = False
    _emit_visible_answer_delta(acc_content, state, stream_user_visible=stream_user_visible)


# Chat-template control tokens. A model whose stop token is not honoured (usually a wrong
# template in the model package) prints these as text and then keeps going, inventing the
# user's next message and answering it. The reply ends where the first one appears.
_TURN_MARKER_RE = re.compile(
    r"<\|(?:im_end|im_start|eot_id|start_header_id|end_header_id|endoftext|end_of_text|end|"
    r"user|assistant|system)\|>|<end_of_turn>|<start_of_turn>"
)
_PARTIAL_TURN_MARKER_RE = re.compile(r"<(?:\|[a-z_]*\|?|[a-z_]*)$")


def leaked_turn_marker_index(content: str) -> Optional[int]:
    """Where a leaked chat-template token starts in a prose reply, or None."""
    if not content or content.lstrip().startswith("{"):
        # JSON replies are grammar-constrained, and may quote such tokens inside file content.
        return None
    m = _TURN_MARKER_RE.search(content)
    return m.start() if m else None


def _without_partial_turn_marker(content: str) -> str:
    """Hold back a trailing ``<|im_`` so a marker split across chunks never reaches the screen."""
    if content.lstrip().startswith("{"):
        return content
    return _PARTIAL_TURN_MARKER_RE.sub("", content)


_RUNAWAY_CHECK_EVERY = 64
_RUNAWAY_BLANK_CHARS = 400
_RUNAWAY_REPEAT_CHARS = 1500
_RUNAWAY_UNIT_MAX = 80


def runaway_generation_reason(text: str) -> Optional[str]:
    """Why ``text`` looks like a generation that will never finish, or None.

    Two patterns: a long tail of nothing but whitespace (seen with ``format: json``), and a
    tail made of one short unit repeated over and over.
    """
    t = text or ""
    if len(t) - len(t.rstrip()) >= _RUNAWAY_BLANK_CHARS:
        return "it was producing only blank output"
    if len(t) < _RUNAWAY_REPEAT_CHARS:
        return None
    tail = t[-_RUNAWAY_REPEAT_CHARS:]
    for unit in range(1, _RUNAWAY_UNIT_MAX + 1):
        piece = tail[-unit:]
        if not piece.strip():
            continue
        reps = _RUNAWAY_REPEAT_CHARS // unit
        if tail.endswith(piece * reps):
            return "it was repeating the same text over and over"
    return None


_CIRCLING_MIN_CHARS = 8000
_CIRCLING_WINDOW = 40
_CIRCLING_SHARE = 0.8
_CIRCLING_UNIT_MIN = 25
_CIRCLING_SPLIT_RE = re.compile(r"(?<=[.!?:])\s+|\n+")

CIRCLING = "its reasoning was going in circles"


def circling_reason(thinking: str) -> Optional[str]:
    """Why ``thinking`` looks like reasoning that will never reach a decision, or None.

    A model can restate the same few points in a long cycle ("let me just write the code.
    Actually, ...") for minutes. That is not the exact repetition
    :func:`runaway_generation_reason` finds, so this looks at sentences: when most of the
    recent ones have each been written at least twice before, the reasoning is going round.
    Writing something a second time (a redraft) does not count.
    """
    t = thinking or ""
    if len(t) < _CIRCLING_MIN_CHARS:
        return None
    seen: Dict[str, int] = {}
    again: List[bool] = []
    for raw in _CIRCLING_SPLIT_RE.split(t):
        unit = " ".join(raw.split()).lower()
        if len(unit) < _CIRCLING_UNIT_MIN:
            continue
        n = seen.get(unit, 0)
        again.append(n >= 2)
        seen[unit] = n + 1
    recent = again[-_CIRCLING_WINDOW:]
    if len(recent) == _CIRCLING_WINDOW and sum(recent) >= _CIRCLING_SHARE * _CIRCLING_WINDOW:
        return CIRCLING
    return None


def stop_reason_for_stream(content: str, thinking: str) -> Optional[str]:
    """Why a stream should be cut off now, or None: runaway output or circling reasoning."""
    return runaway_generation_reason(content) or runaway_generation_reason(thinking) or circling_reason(thinking)


def merge_stream_message_chunks(
    lines_iter,
    *,
    stream_chunks: bool = False,
    stream_user_visible: bool = False,
    show_thinking_enabled: Callable[[], bool],
    ollama_usage_from_chat_response_fn: Callable[[dict], Optional[dict]] = ollama_usage_from_chat_response,
    chars_per_token_estimator: Optional[CharsPerTokenEstimator] = None,
) -> Tuple[dict, Optional[dict], bool]:
    """Merge streaming /api/chat chunks into one assistant message dict + final usage dict."""
    acc = {"role": "assistant", "content": "", "thinking": ""}
    tool_calls = None
    usage: Optional[dict] = None
    show_thinking = show_thinking_enabled()
    saw_done = False
    stopped_runaway = False
    chunks_seen = 0
    vis = _VisibleStreamState(cpt_estimator=chars_per_token_estimator)
    for line in lines_iter:
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            preview = line if len(line) <= 240 else line[:240] + "…"
            sink_emit(
                {
                    "type": "warning",
                    "text": f"Ollama stream line ignored (invalid JSON): {e}; line ({len(line)} chars): {preview}",
                }
            )
            continue
        _record_ollama_eval_from_chunk(
            data,
            vis,
            stream_user_visible=stream_user_visible,
            ollama_usage_from_chat_response_fn=ollama_usage_from_chat_response_fn,
        )
        msg = data.get("message") or {}
        if msg.get("content"):
            chunk = msg["content"]
            _note_generated(vis, chunk, stream_user_visible=stream_user_visible)
            vis.finish_thinking()
            prev_content = acc["content"]
            merged_content = _merge_stream_content(prev_content, chunk)
            if _stream_content_is_fresh_json_object(prev_content, chunk) and merged_content == chunk:
                vis.reset_answer_stream(stream_user_visible=stream_user_visible)
            acc["content"] = merged_content
            marker_at = leaked_turn_marker_index(merged_content)
            if marker_at is not None:
                acc["content"] = merged_content[:marker_at].rstrip()
            _apply_content_chunk(
                _without_partial_turn_marker(acc["content"]),
                chunk,
                stream_chunks=stream_chunks,
                stream_user_visible=stream_user_visible,
                state=vis,
                tool_calls=tool_calls,
            )
            if marker_at is not None:
                # Leaving the loop closes the HTTP response, which stops the generation.
                stopped_runaway = True
                break
        if msg.get("thinking"):
            tchunk = msg["thinking"]
            acc["thinking"] = _merge_stream_content(acc["thinking"], tchunk)
            if show_thinking:
                vis.show_thinking(tchunk)
            _record_thinking_chunk_tokens(tchunk, vis, stream_user_visible=stream_user_visible)
            _note_generated(vis, tchunk, stream_user_visible=stream_user_visible)
        if msg.get("tool_calls"):
            tool_calls = merge_partial_tool_calls(tool_calls, msg["tool_calls"])
            if stream_user_visible and vis.tool_mode is not False:
                vis.tool_mode = True
        if data.get("done"):
            saw_done = True
            u = ollama_usage_from_chat_response_fn(data)
            if u:
                usage = u
            _emit_gen_rate(vis, stream_user_visible=stream_user_visible)
            break
        chunks_seen += 1
        if chunks_seen % _RUNAWAY_CHECK_EVERY == 0:
            why = stop_reason_for_stream(acc["content"], acc["thinking"])
            if why:
                acc["stopped"] = why
                # Leaving the loop closes the HTTP response, which stops the generation. Without
                # this the model keeps going until its context is full, which takes minutes and
                # holds up every other request to the Ollama server.
                sink_emit({"type": "warning", "text": f"Stopped the model: {why}."})
                acc["content"] = acc["content"].rstrip()
                stopped_runaway = True
                break
    vis.finish_thinking()
    vis.finish_answer_stream(stream_user_visible=stream_user_visible)
    if not saw_done and not stopped_runaway:
        sink_emit(
            {
                "type": "warning",
                "text": "Ollama stream ended without a terminal chunk with done:true; "
                "the HTTP body was fully read but the protocol sequence may be incomplete.",
            }
        )
    if tool_calls is not None:
        acc["tool_calls"] = tool_calls
    if chars_per_token_estimator is not None:
        CharsPerTokenEstimator.observe_from_assistant_message(
            chars_per_token_estimator, acc, usage
        )
    return acc, usage, vis.streamed_content


def merge_hosted_stream_chunks(
    sse_iter,
    *,
    stream_chunks: bool = False,
    stream_user_visible: bool = False,
    show_thinking_enabled: Callable[[], bool],
    chars_per_token_estimator: Optional[CharsPerTokenEstimator] = None,
) -> Tuple[dict, Optional[dict], bool]:
    """Merge OpenAI-style chat completion SSE into one assistant message dict."""
    acc = {"role": "assistant", "content": "", "thinking": ""}
    tool_calls = None
    usage = None
    finished = False
    chunks_seen = 0
    show_thinking = show_thinking_enabled()
    vis = _VisibleStreamState(cpt_estimator=chars_per_token_estimator)
    for data in sse_iter:
        if not isinstance(data, dict):
            continue
        if data.get("_sse_done"):
            break
        chunks_seen += 1
        if not finished and chunks_seen % _RUNAWAY_CHECK_EVERY == 0:
            why = stop_reason_for_stream(acc["content"], acc["thinking"])
            if why:
                # Returning lets the caller close the HTTP response, which stops the generation.
                sink_emit({"type": "warning", "text": f"Stopped the model: {why}."})
                acc["content"] = acc["content"].rstrip()
                acc["stopped"] = why
                break
        if isinstance(data.get("usage"), dict):
            usage = data["usage"]  # its own last chunk, or riding on the final one
        choices = data.get("choices") or []
        if not choices:
            continue
        if finished:
            continue
        choice0 = choices[0] if isinstance(choices[0], dict) else {}
        delta = choice0.get("delta") or {}
        if not isinstance(delta, dict):
            delta = {}
        chunk = delta.get("content") or ""
        if chunk:
            _note_generated(vis, chunk, stream_user_visible=stream_user_visible)
            vis.finish_thinking()
            prev_content = acc["content"]
            merged_content = _merge_stream_content(prev_content, chunk)
            if _stream_content_is_fresh_json_object(prev_content, chunk) and merged_content == chunk:
                vis.reset_answer_stream(stream_user_visible=stream_user_visible)
            acc["content"] = merged_content
            _apply_content_chunk(
                acc["content"],
                chunk,
                stream_chunks=stream_chunks,
                stream_user_visible=stream_user_visible,
                state=vis,
                tool_calls=tool_calls,
            )
        for think_key in ("reasoning_content", "thinking"):
            tchunk = delta.get(think_key) or ""
            if tchunk:
                acc["thinking"] = _merge_stream_content(acc["thinking"], tchunk)
                if show_thinking:
                    vis.show_thinking(tchunk)
                _record_thinking_chunk_tokens(tchunk, vis, stream_user_visible=stream_user_visible)
                _note_generated(vis, tchunk, stream_user_visible=stream_user_visible)
        if delta.get("tool_calls"):
            _note_generated(vis, _tool_call_delta_text(delta["tool_calls"]), stream_user_visible=stream_user_visible)
            tool_calls = merge_partial_tool_calls(tool_calls, delta["tool_calls"])
            if stream_user_visible:
                vis.tool_mode = True
        if choice0.get("finish_reason") is not None:
            _emit_gen_rate(vis, stream_user_visible=stream_user_visible)
            acc["finish_reason"] = choice0.get("finish_reason")
            finished = True  # keep reading: the usage chunk comes after this one
    vis.finish_thinking()
    vis.finish_answer_stream(stream_user_visible=stream_user_visible)
    if tool_calls is not None:
        acc["tool_calls"] = tool_calls
    from agentlib.llm.openai_compat import usage_in_agent_shape

    return acc, usage_in_agent_shape(usage), vis.streamed_content
