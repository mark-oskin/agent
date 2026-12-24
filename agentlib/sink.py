"""Central output routing: optional typed emit callback (streaming) or stdout/stderr.

Reply text reaches the display through four event types:

- ``answer`` with ``partial``: the reply being generated, as the whole text so far (never a
  delta). Each model generation is one block.
- ``answer_commit``: the current block is complete and stays on screen. Anything shown next
  (a tool line, the next reply) comes after it.
- ``answer_reset``: the current block was a false start and is superseded.
- ``final_answer``: the answer for the turn. It is not shown again when it matches the block
  already on screen.

Model reasoning arrives as ``thinking`` text chunks followed by one ``thinking_done``.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator, List, Optional

EmitCallable = Callable[[dict], None]

_emit_cv: ContextVar[Optional[EmitCallable]] = ContextVar("_agent_emit_sink", default=None)
# Plain-terminal state: the reply block being printed, the last finished block, and whether a
# "[Thinking]" section is open.
_cli_block: ContextVar[str] = ContextVar("_cli_block", default="")
_cli_last_block: ContextVar[str] = ContextVar("_cli_last_block", default="")
_cli_thinking_open: ContextVar[bool] = ContextVar("_cli_thinking_open", default=False)

_TEXTLESS_EVENTS = ("answer_reset", "answer_commit", "thinking_done")
_STDERR_EVENTS = ("progress", "stderr", "warning", "debug", "error", "thinking")


def reset_cli_answer_display() -> None:
    """Forget terminal reply state (call at the start of each agent turn)."""
    _cli_block.set("")
    _cli_last_block.set("")
    _cli_thinking_open.set(False)


def cli_answer_display_nonempty() -> bool:
    return bool((_cli_block.get() or _cli_last_block.get() or "").strip())


def _cli_finish_block(*, keep: bool) -> None:
    """End the reply block being printed; ``keep`` records it as the last block shown."""
    buf = _cli_block.get()
    if buf and not buf.endswith("\n"):
        print(file=sys.stdout, flush=True)
    if buf.strip() or not keep:
        _cli_last_block.set(buf if keep else "")
    _cli_block.set("")


def _cli_finish_thinking() -> None:
    if _cli_thinking_open.get():
        print("\n[Done thinking]", file=sys.stderr, flush=True)
        _cli_thinking_open.set(False)


def emit_sink_active() -> bool:
    return _emit_cv.get() is not None


@contextmanager
def emit_sink_scope(emit: Optional[EmitCallable]) -> Iterator[None]:
    """When `emit` is set, nested code should call `sink_emit` instead of `print`, for live streaming."""
    if emit is None:
        yield
        return
    token = _emit_cv.set(emit)
    try:
        yield
    finally:
        _emit_cv.reset(token)


@contextmanager
def sink_capture_scope(*, tee: bool = False) -> Iterator[List[str]]:
    """
    Collect REPL/tool text emitted via ``sink_emit`` / ``sink_print_compat``.

    When ``tee`` is true and a parent emit sink is active, events are forwarded after capture
  (TUI/CLI still update live). When ``tee`` is false, captured text is not printed unless a
    parent sink handles it.
    """
    buf: List[str] = []
    parent = _emit_cv.get()

    def _capture_emit(ev: dict) -> None:
        sink_delegate_capture_append(ev, buf)
        if tee and parent is not None:
            parent(ev)

    token = _emit_cv.set(_capture_emit)
    try:
        yield buf
    finally:
        _emit_cv.reset(token)


def sink_print_compat(*args, sep: str = " ", end: str = "\n", flush: bool = True, file=None) -> None:
    """Behaves like ``print()`` but routes through ``sink_emit`` when an emit sink is active."""
    typ = "stderr" if file is sys.stderr else "output"
    text = sep.join(str(a) for a in args)
    sink_emit({"type": typ, "text": text, "end": end, "flush": flush})


def print_turn_final_answer(text: str) -> None:
    """Show the answer for the turn, unless the reply already on screen is that answer."""
    body = (text or "").strip()
    if not body:
        return
    fn = _emit_cv.get()
    if fn is not None:
        fn({"type": "final_answer", "text": body})
        return
    _cli_finish_thinking()
    shown = (_cli_block.get() or _cli_last_block.get()).strip()
    _cli_finish_block(keep=False)
    if body != shown:
        print(body, file=sys.stdout, flush=True)


def sink_emit(ev: dict) -> None:
    """Deliver one structured event to the active emit sink, or print it on a plain terminal."""
    fn = _emit_cv.get()
    typ = ev.get("type") or "output"
    text = ev.get("text")
    if text is None:
        text = ""
    elif not isinstance(text, str):
        text = str(text)
    end = ev.get("end", "\n")
    flush = bool(ev.get("flush", True))

    if typ == "final_answer":
        print_turn_final_answer(text)
        return

    if fn is not None:
        if typ in _TEXTLESS_EVENTS:
            fn({"type": typ})
            return
        if typ == "gen_rate":
            fn(dict(ev))  # numbers, not text: ``tok_per_sec`` or ``tokens``
            return
        payload = {"type": typ, "text": text}
        if end != "\n":
            payload["end"] = end
        if ev.get("partial"):
            payload["partial"] = True
        fn(payload)
        return

    if typ == "gen_rate":
        return  # tokens per second: a status readout for UIs, nothing to print
    if typ == "answer_commit":
        _cli_finish_block(keep=True)
        return
    if typ == "answer_reset":
        _cli_finish_block(keep=False)
        return
    if typ == "thinking_done":
        _cli_finish_thinking()
        return

    if typ == "steer":
        print(f"[Note added for the model] {text}", file=sys.stderr, flush=flush)
        return

    if typ == "thinking":
        if not _cli_thinking_open.get():
            print("[Thinking]", file=sys.stderr, flush=flush)
            _cli_thinking_open.set(True)
        print(text, end="", file=sys.stderr, flush=flush)
        return

    if typ == "answer" and ev.get("partial"):
        _cli_finish_thinking()
        # Trailing blank space is held back until text follows it, so a reply that ends in
        # newlines does not leave a gap before whatever is shown next.
        text = text.rstrip()
        buf = _cli_block.get()
        if text == buf:
            return
        if not text.startswith(buf):
            # The reply changed under us; a terminal cannot take text back, so start a new line.
            _cli_finish_block(keep=False)
            buf = ""
        print(text[len(buf) :], end="", file=sys.stdout, flush=flush)
        _cli_block.set(text)
        return

    fil = sys.stderr if typ in _STDERR_EVENTS else sys.stdout
    print(text, end=end, file=fil, flush=flush)


def sink_delegate_capture_append(ev: dict, buf: list[str]) -> None:
    """
    Append sink event text so delegated ``execute_line`` can return it in ``output`` (e.g. the ``agent_ask`` tool).

    Skips reply and reasoning events (assistant turns expose ``answer`` on the result dict).
    """
    t = ev.get("type") or "output"
    if t in ("thinking", "thinking_done", "answer", "final_answer", "answer_reset", "answer_commit"):
        return
    text = ev.get("text")
    if text is None:
        text = ""
    elif not isinstance(text, str):
        text = str(text)
    end = ev.get("end", "\n")
    if not isinstance(end, str):
        end = "\n"
    buf.append(text + end)
