#!/usr/bin/env python3
r"""
Terminal UI for multiple embedded agents: **Ctrl+S** toggles the agent list (hidden by
default). Each lane has a main transcript plus an optional thinking panel (shown only
while reasoning). Input sits at the bottom; output fills the rest with simple divider lines.
Tool and status lines go to the transcript.

Requires: ``uv sync --extra tui`` then::

    uv run --extra tui python agent_tui.py

Repeat ``--agent`` for multiple tabs::

    uv run --extra tui python agent_tui.py --agent Planner:llama3.2:latest --agent Coder:qwen2.5-coder:latest

``LABEL:MODEL`` uses that Ollama model; ``LABEL`` alone uses your default model from prefs.

Fork the current agent's history into a new lane (same shared app wiring)::

    /fork Reviewer "Short task one,Short task two"
    /fork Experiment
    /fork_background Worker "queued task"

``/fork_background`` creates the lane but keeps the current agent focused; comma-separated
requests still run on the new lane when quoted as with ``/fork``.

Close an agent by display name (must be unique among lanes)::

    /kill Coder
    /kill "Agent 2"

At least one agent must remain.

Run Python in-process (same helpers as CLI): ``/call_python help`` — ``ai()`` targets this lane;
``ai(cmd, name)`` and ``fork_agent()`` target other lanes when using multi-agent hooks.

Inspect or jump lanes without running the model::

    /list
    /switch Planner
    /send Coder /help                    # async on Coder (queues if that lane is busy)
    /turn self What is 2+2?              # blocking on this lane; returns the answer
    /send self follow-up question        # async after the current turn on this lane finishes
    /send Worker "/help,/show model"     # comma-separated list in "…"; use '…' or \, inside for literal commas (/fork rules)

    /last answer|question [NAME]   (aliases: /last_answer, /last_question)

``list_agents()``, ``switch_agent(...)``, ``send(...)``, ``last_answer(...)``, ``last_question(...)`` inside ``/call_python``
mirror those behaviors for Telegram bridges and scripts.

Run a shell command locally like the agent ``run_command`` tool: ``/run_command help`` or ``! ls``.

Clipboard: ``/clipboard copy|copy all|paste`` (`paste` loads the clipboard into your prompt so you can edit before Enter). Session JSON: ``/context load|save|start_log FILE`` (``/save_context`` is a one-shot snapshot; ``start_log`` enables auto-save after each turn). Extensions: ``/load FILE.py`` (``register_repl``), ``/unload``, ``/extensions``.

**Mouse:** two-finger scroll in the chat or thinking log to move through output; drag to select text (within that pane only); releasing the button copies to the clipboard (macOS Terminal usually does not pass **Cmd+C** through). **Ctrl+C** clears the prompt when it has text; when empty and idle, **Ctrl+C** or **Ctrl+Shift+C** copy a selection; **Cmd+C** works in terminals that forward it (iTerm, Ghostty, WezTerm). The prompt uses normal editor copy/paste (**Ctrl+V** / **Cmd+V** to paste).

Prompt history is **per lane**: **↑** / **↓** when the cursor is on the **first / last** line recall prior messages (like the CLI);
otherwise they move inside the editor. **Ctrl+↑** / **Ctrl+↓** always recall (even mid‑multiline). **Enter** sends the message (same idea as the single-line input).
**Tab** completes slash commands and common subcommands. For an extra line inside the box use **Shift+Enter** or **Ctrl+J**, or paste multiline text; content scrolls vertically
when it does not fit.

The **first startup agent** (the initial ``Agent 1`` label unless you passed ``--agent``) loads and appends to the same
``~/.agent_repl_history`` file as the CLI; other agents/forks only keep in-memory recall for that lane.

While a turn is running, **Ctrl+C** opens a short prompt (**not** the old toast): press **Ctrl+C** again to send an
interrupt to the worker (best-effort cancel), or press **any other key** to close the prompt and keep waiting.
**Ctrl+T** shows the thinking panel and keeps it open, or hides it (sets ``thinking_panel`` and ``show_thinking``).

While a turn is running the prompt stays open: **Enter** sends the text to the model as a note it reads at
its next step, **Ctrl+R** makes it read the note now (a reply being written is started again), **Ctrl+N** keeps
the text as the next request, and **Esc** takes back a note not yet read. A ``/command`` waits for the turn to end.

**Ctrl+Q** quits the app when no modal is open.
"""

from __future__ import annotations

import _bootstrap

_bootstrap.ensure_runtime(__file__, uv_extra="tui")

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from agentlib.llm.gen_rate import GenRateTracker, estimate_tokens_from_text
from agentlib.tui_widgets import (
    AgentScreen,
    NoSelectStatic,
    SelectableRichLog,
    is_copy_selection_key,
)
from agentlib.tui_parse import (
    parse_fork_background_command,
    parse_fork_command,
    parse_kill_command,
    parse_send_command,
    parse_turn_command,
)


def _die_need_tui_extra() -> None:
    sys.stderr.write(
        "Missing Textual (TUI). Install with:\n"
        "  uv sync --extra tui\n"
        "then run:\n"
        "  uv run --extra tui python agent_tui.py\n"
    )
    raise SystemExit(1)


try:
    from rich.markup import escape
    from rich.text import Text
    from textual import events, on
    from textual.actions import SkipAction
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Horizontal, Vertical
    from textual.screen import Screen
    from textual.widgets import Header, OptionList, RichLog, Static, TextArea
    from textual.widgets._header import HeaderIcon
    from textual.widgets.option_list import Option
except ImportError:
    _die_need_tui_extra()


# Readline hooks the controlling tty when used in-process and breaks Textual key decoding (^[[A leaks as text).


def _decode_readline_history_line(raw: str) -> str:
    """Decode one `_HiStOrY_V2_` line (GNU readline backslash + octal escapes)."""

    out: List[str] = []
    i = 0
    while i < len(raw):
        if raw[i] == "\\" and i + 1 < len(raw):
            c = raw[i + 1]
            if c == "n":
                out.append("\n")
                i += 2
                continue
            if c == "r":
                out.append("\r")
                i += 2
                continue
            if c == "t":
                out.append("\t")
                i += 2
                continue
            if c == "\\":
                out.append("\\")
                i += 2
                continue
            if c in "01234567":
                j = i + 1
                oct_digits = ""
                while j < len(raw) and len(oct_digits) < 3 and raw[j] in "01234567":
                    oct_digits += raw[j]
                    j += 1
                if oct_digits:
                    out.append(chr(int(oct_digits, 8)))
                    i = j
                    continue
        out.append(raw[i])
        i += 1
    return "".join(out)


_REPL_HIST_READ_PY = r"""import readline, sys
p = sys.argv[1]
try:
    readline.read_history_file(p)
except FileNotFoundError:
    pass
for i in range(1, readline.get_history_length() + 1):
    print(readline.get_history_item(i))
"""
_REPL_HIST_APPEND_PY = r"""import json, readline, sys
path, line = json.loads(sys.stdin.buffer.read().decode("utf-8"))
if not line:
    raise SystemExit(0)
try:
    readline.read_history_file(path)
except FileNotFoundError:
    pass
readline.add_history(line)
readline.write_history_file(path)
"""
_REPL_HIST_FLUSH_PY = r"""import readline, sys
p = sys.argv[1]
try:
    readline.read_history_file(p)
except FileNotFoundError:
    pass
readline.write_history_file(p)
"""


def _repl_history_read_lines_subprocess(path: str) -> List[str]:
    """Fallback: load via subprocess readline (often fails on macOS libedit + `_HiStOrY_V2_` files)."""
    path = os.path.abspath(os.path.expanduser(path))
    try:
        out = subprocess.check_output(
            [sys.executable, "-c", _REPL_HIST_READ_PY, path],
            text=True,
            timeout=120,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    return [ln for ln in out.splitlines()]


def _repl_history_read_lines(path: str) -> List[str]:
    """Load `~/.agent_repl_history` without importing readline in the TUI process.

    GNU ``_HiStOrY_V2_`` files are used by the CLI; macOS libedit often cannot parse them
    (`read_history_file` leaves length -1), so we decode the text format directly.
    """
    p = Path(path).expanduser()
    if not p.is_file():
        return []
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    lines = text.splitlines()
    if not lines:
        return []
    if lines[0].startswith("_HiStOrY_V2"):
        decoded = [_decode_readline_history_line(raw) for raw in lines[1:] if raw.strip()]
        if decoded:
            return decoded
    # Older/plain files: one entry per line; skip timestamp-only meta lines.
    ts_line = re.compile(r"^#\d+\s*$")
    plain: List[str] = []
    for raw in lines:
        s = raw.strip("\r\n")
        if not s.strip():
            continue
        if ts_line.match(s.strip()):
            continue
        plain.append(s)
    if plain:
        return plain
    return _repl_history_read_lines_subprocess(str(p))


def _repl_history_append_line(path: str, line: str) -> None:
    try:
        subprocess.run(
            [sys.executable, "-c", _REPL_HIST_APPEND_PY],
            input=json.dumps([path, line]).encode("utf-8"),
            timeout=120,
            stderr=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            check=False,
        )
    except Exception:
        pass


def _repl_history_flush_file(path: str) -> None:
    try:
        subprocess.run(
            [sys.executable, "-c", _REPL_HIST_FLUSH_PY, path],
            timeout=120,
            stderr=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            check=False,
        )
    except Exception:
        pass


def _set_prompt_text(pr: TextArea, s: str) -> None:
    """Replace prompt text and move the cursor to the end (or home when empty)."""
    pr.text = s
    if not s:
        pr.move_cursor((0, 0))
        return
    li = pr.document.line_count - 1
    pr.move_cursor((li, len(pr.document[li])))


class _TypedLine(str):
    """A queued line that the user typed (not one sent by an agent or a schedule), so it is
    run as typing it would be when its turn comes."""


class PromptTextArea(TextArea):
    """Multiline prompt with **Enter to send** (like ``Input``).

    Textual's ``Input`` widget draws only one terminal row—extra CSS height stays blank—so
    a taller box has to be ``TextArea``. We handle **Enter** here instead of inserting ``\\n``.
    """

    _NEWLINE_KEYS = frozenset({"shift+enter", "ctrl+j"})
    # While the agent works: Enter adds the text at its next step, Ctrl+R makes it read the
    # text now, Ctrl+N keeps it for after, Esc takes back a note not yet read.
    _WORKING_KEYS = {
        "ctrl+r": "action_steer_now",
        "ctrl+n": "action_queue_after",
        "escape": "action_retract_note",
    }

    async def _on_key(self, event: events.Key) -> None:
        key = event.key
        if key in self._WORKING_KEYS:
            try:
                getattr(self.app, self._WORKING_KEYS[key])()
            except SkipAction:
                await super()._on_key(event)
            else:
                event.stop()
                event.prevent_default()
            return
        if is_copy_selection_key(key):
            event.stop()
            event.prevent_default()
            try:
                self.app.action_copy_mouse_selection()
            except SkipAction:
                pass
            return
        if key == "enter":
            event.stop()
            event.prevent_default()
            try:
                self.app.action_submit_prompt_message()
            except SkipAction:
                pass
            return
        if key in self._NEWLINE_KEYS:
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        if key == "tab":
            event.stop()
            event.prevent_default()
            try:
                self.app.repl_tab_complete_prompt(self)
            except (AttributeError, SkipAction):
                pass
            return
        # Readline-style history when cursor is on the first/last document line.
        if key == "up" and self.cursor_at_first_line:
            try:
                self.app.action_prompt_hist_prev()
            except SkipAction:
                await super()._on_key(event)
            else:
                event.stop()
                event.prevent_default()
            return
        if key == "down" and self.cursor_at_last_line:
            try:
                self.app.action_prompt_hist_next()
            except SkipAction:
                await super()._on_key(event)
            else:
                event.stop()
                event.prevent_default()
            return
        await super()._on_key(event)


def _inject_keyboard_interrupt(thread: threading.Thread) -> bool:
    """Raise KeyboardInterrupt inside ``thread`` (best-effort cooperative cancel)."""
    tid = thread.ident
    if tid is None or not thread.is_alive():
        return False
    n = ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(tid), ctypes.py_object(KeyboardInterrupt))
    if n == 0:
        return False
    if n != 1:
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(tid), None)
        return False
    return True


class _BusyInterruptScreen(Screen[Optional[bool]]):
    """First Ctrl+C opens this; Ctrl+C again confirms cancel; any other key dismisses."""

    CSS = """
    _BusyInterruptScreen {
        align: center middle;
    }
    #busy_interrupt_box {
        width: 72;
        max-width: 95%;
        height: auto;
        border: heavy $accent;
        padding: 1 2;
        background: $surface;
    }
    """

    def __init__(self, lane_index: int) -> None:
        super().__init__()
        self._lane_index = lane_index

    def compose(self) -> ComposeResult:
        yield Vertical(
            Static(
                "[bold]Request still running on this lane[/bold]\n\n"
                "[cyan]Ctrl+C[/cyan] again — interrupt / cancel this turn\n"
                "Any other key — close this prompt and keep waiting\n\n"
                "[dim]Ctrl+Q[/dim] — quit the app when not in this prompt",
                id="busy_interrupt_msg",
            ),
            id="busy_interrupt_box",
        )

    def on_mount(self) -> None:
        self.focus()

    def on_key(self, event: events.Key) -> None:
        key = event.key or ""
        if key == "ctrl+c":
            # Cancel is handled by MainApp.action_interrupt_prompt (same binding, higher dispatch).
            return
        self.dismiss(False)
        event.stop()
        event.prevent_default()


def _is_activity_output_line(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    if s.startswith("[*]"):
        return True
    if s.startswith("→ ") or s.startswith("→\t"):
        return True
    if s.startswith("Runner:"):
        return True
    if "[skills:" in s:
        return True
    if s.startswith("Tool `") and "finished." in s:
        return True
    return False


def _parse_agent_spec(spec: str) -> Tuple[str, str]:
    """Return (label, ollama_model_or_empty)."""
    s = (spec or "").strip()
    if not s:
        return "Agent", ""
    if ":" in s:
        label, model = s.split(":", 1)
        return label.strip() or "Agent", model.strip()
    return s, ""


class AgentTuiApp(App[None]):
    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit", show=True),
        Binding("ctrl+c", "interrupt_prompt", "", show=False, priority=True),
        Binding(
            "ctrl+shift+c,super+c,meta+c",
            "copy_mouse_selection",
            "Copy",
            show=False,
            priority=True,
        ),
        # Up/Down are used by the multiline prompt; use Ctrl+arrows for per-lane history.
        Binding("ctrl+up", "prompt_hist_prev", "", show=False, priority=True),
        Binding("ctrl+down", "prompt_hist_next", "", show=False, priority=True),
        Binding("ctrl+s", "toggle_sidebar", "Agents", show=True),
        Binding("ctrl+t", "toggle_thinking", "Thinking", show=True, priority=True),
        Binding("tab", "repl_tab_complete", "", show=False, priority=True),
    ]

    CSS = """
    /* Textual HeaderIcon defaults to width 8 + horizontal padding; tok/s was clipped ("/" visible, "s" gone). */
    #app_header HeaderIcon {
        width: auto;
        min-width: 11;
        padding: 0 1;
    }
    #app_header HeaderIcon.lane-busy {
        color: yellow;
        text-style: bold;
    }
    #app_header HeaderIcon.lane-idle {
        color: $text-muted;
    }
    Header {
        border: none;
    }
    Screen {
        layout: vertical;
    }
    #main_row {
        height: 1fr;
        layout: horizontal;
        min-height: 12;
    }
    #lanes_container {
        width: 1fr;
        height: 100%;
    }
    .lane-pane {
        layout: vertical;
        height: 100%;
    }
    .lane-pane.hidden {
        display: none;
    }
    .thinking_panel {
        display: none;
        height: 0;
        min-height: 0;
        layout: vertical;
        border: none;
        background: $background;
    }
    .lane-pane.thinking_open .thinking_panel {
        display: block;
        height: 67%;
        min-height: 10;
        border-bottom: solid $border;
    }
    .thinking_title {
        height: 1;
        padding: 0 1;
        text-style: bold dim;
    }
    .thinking_log {
        height: 1fr;
        min-height: 6;
        border: none;
        background: $background;
    }
    .chat_lane {
        height: 1fr;
        layout: vertical;
        min-height: 8;
    }
    .lane-pane.thinking_open .chat_lane {
        height: 33%;
        min-height: 6;
    }
    .lane-pane.thinking_open.thinking_pinned .thinking_panel {
        height: 35%;
        min-height: 6;
    }
    .lane-pane.thinking_open.thinking_pinned .chat_lane {
        height: 65%;
        min-height: 8;
    }
    .chat_log {
        height: 1fr;
        border: none;
        background: $background;
    }
    #sidebar {
        display: none;
        width: 0;
        height: 100%;
        border: none;
        layout: vertical;
        padding: 0 1;
        background: $background;
    }
    #sidebar.sidebar-visible {
        display: block;
        width: 28;
        border-left: solid $border;
    }
    #sidebar_title {
        height: auto;
        padding: 1 0;
        text-style: bold;
    }
    #agent_list {
        height: 1fr;
        overflow-x: hidden;
        border: none;
        background: $background;
    }
    #agent_list > .option-list--option {
        text-overflow: ellipsis;
    }
    /* TextArea draws a tall border (~2 rows); outer height must include it or only ~1 text row fits. */
    #prompt {
        height: 5;
        min-height: 5;
        max-height: 5;
        border: none;
        border-top: solid $border;
        background: $background;
    }
    """

    def __init__(
        self,
        *,
        verbose: int = 0,
        agent_specs: Optional[List[str]] = None,
        resume: bool = False,
        debug_llm_log_path: Optional[str] = None,
        theme: str = "terminal",
        terminal_colors: Optional[dict] = None,
    ) -> None:
        super().__init__()
        self._theme_choice = theme
        self._terminal_colors = terminal_colors or {}
        from agentlib.debug_llm_log import set_debug_llm_log_path

        set_debug_llm_log_path(debug_llm_log_path)
        self._verbose = verbose
        raw = agent_specs if agent_specs else []
        self._specs: List[Tuple[str, str]] = [_parse_agent_spec(x) for x in raw]
        if not self._specs:
            self._specs = [("Agent 1", "")]
        self._n = len(self._specs)
        self._busy_lanes: Set[int] = set()
        # Agents stopped by the agent_stop / agent_end tools that wait to be removed once that
        # is safe (id(session) -> the name they had), and the final answers of removed agents,
        # so whoever started one can still read what it said.
        self._stopping: List[Any] = []
        self._stopping_names: Dict[int, str] = {}
        self._ended_answers: Dict[str, str] = {}
        self._lane_turn_queues: Dict[int, List[str]] = {}
        self._widget_serial = 0
        self._auto_save_queue = None
        self._resume_on_start = bool(resume)
        # id(session) -> turn number of the line the user last typed into that agent's prompt.
        self._typed_turn: Dict[int, int] = {}
        self._active_lane = 0
        self._sessions: List = []
        self._embed_app = None
        # ask_user questions waiting for the user's reply: id(session) -> (reply event, reply box).
        self._pending_questions: Dict[int, Tuple[threading.Event, List[str]]] = {}
        # "[mcp] …" status lines that arrived before the lane logs were mounted.
        self._pending_mcp_notices: List[str] = []

        self._chat_live_buf: Dict[int, str] = {}
        self._chat_stream_open: Dict[int, bool] = {}
        # RichLog.lines index where the in-progress assistant block starts (one write() may add many lines).
        self._chat_stream_line_start: Dict[int, int] = {}
        self._chat_block_end: Dict[int, int] = {}
        # lane -> index, among the writes a never-shown pane is holding, of its last reply block
        self._chat_held_block: Dict[int, int] = {}
        # Monotonic per-lane turn id; stale workers must not finalize or reset a newer turn's stream.
        self._lane_turn_seq: Dict[int, int] = {}
        self._lane_gen_tok_s: Dict[int, float] = {}
        self._lane_rate_tracker: Dict[int, GenRateTracker] = {}
        self._lane_stream_gen_rate: Set[int] = set()
        self._lane_gen_rate_paint_at: Dict[int, float] = {}
        self._header_gen_rate_interval_s = 1.0
        self._thinking_buf: Dict[int, str] = {}
        self._thinking_follow: Dict[int, bool] = {}
        self._lane_labels: List[str] = [label for label, _ in self._specs]
        # Parallel per-lane widgets (compose mounts synchronously; dynamic fork mounts are deferred).
        self._lane_verticals: List[Vertical] = []
        self._thinking_logs: List[SelectableRichLog] = []
        self._chat_logs: List[SelectableRichLog] = []
        self._prompt_hist_lines: Dict[int, List[str]] = {}
        self._prompt_hist_idx: Dict[int, Optional[int]] = {}
        # The thread running each agent's turn, by id(session): a lane's position can change
        # when another agent closes, the agent it belongs to cannot.
        self._lane_worker_threads: Dict[int, threading.Thread] = {}
        # Case-folded label of the first `--agent` slot (default "Agent 1"): shares ~/.agent_repl_history with the CLI.
        self._startup_agent_label_key: str = self._lane_labels[0].casefold().strip()

    def get_default_screen(self) -> Screen:
        return AgentScreen(id="_default")

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True, icon="", id="app_header")
        with Horizontal(id="main_row"):
            with Vertical(id="lanes_container"):
                for i in range(self._n):
                    hidden = "" if i == 0 else " hidden"
                    with Vertical(classes=f"lane-pane{hidden}", id=f"lane-{i}"):
                        with Vertical(classes="thinking_panel", id=f"thinking-panel-{i}"):
                            yield NoSelectStatic("Thinking", classes="thinking_title")
                            yield SelectableRichLog(
                                classes="thinking_log",
                                id=f"thinking-{i}",
                                highlight=False,
                                markup=True,
                                wrap=True,
                                auto_scroll=True,
                            )
                        with Vertical(classes="chat_lane", id=f"chat-lane-{i}"):
                            yield SelectableRichLog(
                                classes="chat_log",
                                id=f"chat-{i}",
                                highlight=False,
                                markup=True,
                                wrap=True,
                                auto_scroll=True,
                            )
            with Vertical(id="sidebar"):
                yield NoSelectStatic("Agents", id="sidebar_title")
                opts = [
                    Option(self._sidebar_line_for_lane(i), id=f"agent-{i}")
                    for i in range(self._n)
                ]
                yield OptionList(*opts, id="agent_list", compact=True)
        yield PromptTextArea(
            "",
            id="prompt",
            placeholder=(
                "Message · Enter send · Shift+Enter or Ctrl+J newline · ↑/↓ history (first/last line) · Ctrl+↑/↓ · "
                "/list · /switch · /send · /fork · /kill · /call_python · ! …"
            ),
            show_line_numbers=False,
            soft_wrap=True,
            tab_behavior="indent",
        )

    def _apply_theme_choice(self) -> None:
        """Use the terminal's own colours ("terminal"), or a named Textual theme."""
        choice = self._theme_choice
        if choice != "terminal":
            if choice in self.available_themes:
                self.theme = choice
            return
        from agentlib import terminal_colors

        theme = terminal_colors.textual_theme_from_colors(self._terminal_colors)
        if theme is None:
            return  # the terminal did not say; keep Textual's default
        self.register_theme(theme)
        rich_theme = terminal_colors.rich_terminal_theme_from_colors(self._terminal_colors)
        if rich_theme is not None:
            if theme.dark:
                self.ansi_theme_dark = rich_theme
            else:
                self.ansi_theme_light = rich_theme
        self.theme = theme.name

    def on_mount(self) -> None:
        self._apply_theme_choice()
        # /set, a loaded settings file or a loaded session can change this at any time.
        self.set_interval(0.5, self._apply_thinking_pin)
        from agentlib import build_embedded_session
        from agentlib.llm.profile import LlmProfile
        from tools import agents as agents_tools

        self.title = "Agent TUI"
        self.sub_title = ""
        header_icon = self.query_one("#app_header", Header).query_one(HeaderIcon)
        header_icon.disabled = True
        self.query_one("#app_header", Header).ALLOW_SELECT = False
        for node in self.query(OptionList):
            node.ALLOW_SELECT = False
        ol = self.query_one("#agent_list", OptionList)
        ol.highlighted = 0

        # The agent_* tools (tools/agents.py) start, message and stop the lanes through this app.
        agents_tools.set_agents_host(self)
        for i, (label, model_part) in enumerate(self._specs):
            prof = LlmProfile(backend="ollama", model=model_part) if model_part.strip() else None
            py_kw = dict(
                python_delegate_line=self._python_delegate_bridge,
                python_enqueue_line=self._python_enqueue_bridge,
                python_host_command=self._python_host_bridge,
            )
            if i == 0:
                app, sess = build_embedded_session(
                    verbose=int(self._verbose),
                    primary_profile=prof,
                    app=None,
                    mcp_notify=self._mcp_notice,
                    **py_kw,
                )
                self._embed_app = app
            else:
                _, sess = build_embedded_session(
                    verbose=int(self._verbose),
                    primary_profile=prof,
                    app=self._embed_app,
                    **py_kw,
                )
            self._sessions.append(sess)
            sess.set_ask_user(lambda q, s=sess: self._ask_user_bridge(s, q))
            sess.deliver_scheduled = lambda line, s=sess: self._deliver_scheduled(s, line)
            self._bind_fork_hooks(sess)
            # The agent_* tools are on in every TUI session (a fork inherits them).
            sess.enabled_toolsets.add("agents")
            sess.enabled_tools.update(t["id"] for t in agents_tools.TOOLSET["tools"])
            self._chat_live_buf[i] = ""
            self._chat_stream_open[i] = False
            self._lane_turn_seq[i] = 0
            self._thinking_buf[i] = ""
            self._thinking_follow[i] = False
            self._lane_verticals.append(self.query_one(f"#lane-{i}", Vertical))
            self._thinking_logs.append(self.query_one(f"#thinking-{i}", SelectableRichLog))
            self._chat_logs.append(self.query_one(f"#chat-{i}", SelectableRichLog))
            chat = self._chat_logs[-1]
            hint = (
                f"[bold]{escape(label)}[/bold]"
                + (
                    f" — [dim]{escape(model_part)}[/dim]"
                    if model_part.strip()
                    else " — [dim]default model[/dim]"
                )
                + "\n[dim]Ctrl+Q quit · Ctrl+S agents · Ctrl+T thinking · /help[/dim]"
            )
            chat.write(Text.from_markup(hint))

        pending, self._pending_mcp_notices = self._pending_mcp_notices, []
        for msg in pending:
            self._write_mcp_notice(msg)
        self._hydrate_startup_prompt_history_from_disk()
        self._sync_prompt_enabled()
        for i in range(self._n):
            self._refresh_sidebar_lane(i)
        self._refresh_header_gen_rate()
        if self._resume_on_start:
            self.call_later(self._resume_autosave)

    def _lane_matches_startup_disk_sync(self, lane: int) -> bool:
        if lane < 0 or lane >= len(self._lane_labels):
            return False
        return self._lane_labels[lane].casefold().strip() == self._startup_agent_label_key

    def _hydrate_startup_prompt_history_from_disk(self) -> None:
        """Load CLI ``~/.agent_repl_history`` into recall lists for lanes whose label matches startup."""
        app = self._embed_app
        if app is None:
            return
        lines = _repl_history_read_lines(app.repl_history_path())
        if not lines:
            return
        for lane in range(self._n):
            if self._lane_matches_startup_disk_sync(lane):
                self._prompt_hist_lines[lane] = list(lines)

    @staticmethod
    def _repl_history_one_line(text: str) -> str:
        """Normalize for GNU readline history (single line)."""
        return " ".join((text or "").splitlines()).strip()

    def _append_startup_lane_submission_to_disk(self, lane: int, text: str) -> None:
        if not self._lane_matches_startup_disk_sync(lane):
            return
        app = self._embed_app
        if app is None:
            return
        line = self._repl_history_one_line(text)
        if not line:
            return
        _repl_history_append_line(app.repl_history_path(), line)

    def _flush_disk_repl_history(self) -> None:
        app = self._embed_app
        if app is None:
            return
        _repl_history_flush_file(app.repl_history_path())

    def exit(self, result=None, return_code: int = 0, message=None) -> None:
        self._auto_save(wait=True)
        self._flush_disk_repl_history()
        if self._embed_app is not None:
            # The UI is going away: late MCP status lines go back to stderr.
            self._embed_app.set_mcp_notifier(None)
        super().exit(result, return_code=return_code, message=message)

    def action_interrupt_prompt(self) -> None:
        """Ctrl+C: cancel busy turn, clear prompt input, or copy selection when idle."""
        # App-level ctrl+c binding runs before the modal's on_key; do not no-op here or the
        # second Ctrl+C never reaches dismiss(True).
        if isinstance(self.screen, _BusyInterruptScreen):
            self.screen.dismiss(True)
            return
        lane = self._active_lane
        if lane in self._busy_lanes:
            self.push_screen(
                _BusyInterruptScreen(lane),
                callback=lambda r, ln=lane: self._on_busy_interrupt_result(ln, r),
            )
            return
        pr = self.query_one("#prompt", TextArea)
        if self.screen.focused is pr and pr.text:
            self._prompt_hist_idx[lane] = None
            _set_prompt_text(pr, "")
            return
        self.action_copy_mouse_selection()

    async def on_event(self, event: events.Event) -> None:
        if isinstance(event, events.Key) and not event.is_forwarded:
            if is_copy_selection_key(event.key):
                for log in self.query(SelectableRichLog):
                    if log.has_text_selection() and log.copy_selection_to_clipboard():
                        return
        await super().on_event(event)

    def action_copy_mouse_selection(self) -> None:
        """Copy log selection or prompt selection to the OS clipboard."""
        from agentlib.clipboard_io import ClipboardError, clipboard_write_text

        for log in self.query(SelectableRichLog):
            if log.copy_selection_to_clipboard():
                return
        pr = self.query_one("#prompt", TextArea)
        if self.screen.focused is pr:
            text = pr.selected_text
            if text:
                try:
                    clipboard_write_text(text)
                except ClipboardError as e:
                    self.notify(str(e), title="Clipboard", severity="error", timeout=4)
                return
        raise SkipAction()

    def _on_busy_interrupt_result(self, lane: int, result: Optional[bool]) -> None:
        if result is not True:
            return
        th = self._worker_thread(lane)
        if th is None or not th.is_alive():
            self._feedback_chat(
                lane,
                "[yellow](Nothing to interrupt — turn may have finished.)[/yellow]",
            )
            return
        if not _inject_keyboard_interrupt(th):
            self._feedback_chat(lane, "[yellow]Could not interrupt worker thread.[/yellow]")

    def action_quit(self) -> None:
        self.exit()

    def action_toggle_sidebar(self) -> None:
        sidebar = self.query_one("#sidebar")
        if "sidebar-visible" in sidebar.classes:
            sidebar.remove_class("sidebar-visible")
        else:
            sidebar.add_class("sidebar-visible")

    def action_toggle_thinking(self) -> None:
        """Ctrl+T: show the reasoning panel and keep it open, or put it away.

        This sets ``thinking_panel`` and ``show_thinking`` together (shown: ``always`` and on;
        hidden: ``auto`` and off). Whether the model reasons at all is the ``thinking`` setting.
        """
        app = self._embed_app
        if app is None:
            return
        show = not self._thinking_pinned()
        app.settings.set(("agent", "thinking_panel"), "always" if show else "auto")
        app.settings.set(("agent", "show_thinking"), show)
        self._apply_thinking_pin()

    def repl_tab_complete_prompt(self, pr: TextArea) -> None:
        """Tab-complete slash commands in the prompt (same engine as CLI readline)."""
        if self.screen.focused is not pr or pr.disabled:
            raise SkipAction()
        lane = self._active_lane
        if lane < 0 or lane >= len(self._sessions):
            raise SkipAction()
        from agentlib.repl.command_registry import ReplCompletionContext
        from agentlib.repl.complete import (
            apply_repl_completion,
            complete_repl_candidates,
            format_completion_choices,
            offset_to_location,
            text_area_cursor_offset,
        )

        offset = text_area_cursor_offset(pr)
        ctx = ReplCompletionContext(agent_labels=tuple(self._lane_labels))
        candidates = complete_repl_candidates(
            self._sessions[lane], pr.text, offset, ctx=ctx
        )
        result = apply_repl_completion(pr.text, offset, candidates)
        if result.list_candidates:
            body = escape(format_completion_choices(result.list_candidates))
            self._feedback_chat(lane, f"[dim]{body}[/dim]")
            raise SkipAction()
        if result.line == pr.text and result.cursor == offset:
            raise SkipAction()
        pr.text = result.line
        pr.move_cursor(offset_to_location(result.line, result.cursor))

    def action_repl_tab_complete(self) -> None:
        """App-level Tab binding (runs before focus navigation when prompt is focused)."""
        self.repl_tab_complete_prompt(self.query_one("#prompt", TextArea))

    def action_prompt_hist_prev(self) -> None:
        pr = self.query_one("#prompt", TextArea)
        if self.screen.focused is not pr or pr.disabled:
            raise SkipAction()
        lane = self._active_lane
        hist = self._prompt_hist_lines.setdefault(lane, [])
        if not hist:
            raise SkipAction()
        pos = self._prompt_hist_idx.get(lane)
        if pos is None:
            pos = len(hist) - 1
        else:
            pos = max(0, pos - 1)
        self._prompt_hist_idx[lane] = pos
        _set_prompt_text(pr, hist[pos])

    def action_prompt_hist_next(self) -> None:
        pr = self.query_one("#prompt", TextArea)
        if self.screen.focused is not pr or pr.disabled:
            raise SkipAction()
        lane = self._active_lane
        hist = self._prompt_hist_lines.setdefault(lane, [])
        pos = self._prompt_hist_idx.get(lane)
        if pos is None:
            raise SkipAction()
        nxt = pos + 1
        if nxt >= len(hist):
            self._prompt_hist_idx[lane] = None
            _set_prompt_text(pr, "")
        else:
            self._prompt_hist_idx[lane] = nxt
            _set_prompt_text(pr, hist[nxt])

    _SIDEBAR_IDLE_ICON = "○"
    _SIDEBAR_BUSY_ICON = "●"
    _SIDEBAR_MAX_CHARS = 24

    def _sidebar_line_for_lane(self, lane: int, *, label: Optional[str] = None) -> str:
        """One-line sidebar label: status icon + agent name (no model, no wrap)."""
        label = label if label is not None else self._lane_labels[lane]
        busy = lane in self._busy_lanes
        icon = self._SIDEBAR_BUSY_ICON if busy else self._SIDEBAR_IDLE_ICON
        prefix = f"{icon} "
        max_label = max(1, self._SIDEBAR_MAX_CHARS - len(prefix))
        if len(label) > max_label:
            label = label[: max_label - 1] + "…"
        if self._lane_question(lane) is not None:
            # The lane's turn is waiting for the user to answer a question.
            return f"[bold yellow]?[/bold yellow] {escape(label)}"
        if busy:
            return f"[bold yellow]{icon}[/bold yellow] {escape(label)}"
        return f"[dim]{icon}[/dim] {escape(label)}"

    def _refresh_sidebar_lane(self, lane: int) -> None:
        """Update sidebar option text (agent name + idle/busy icon)."""
        if lane < 0 or lane >= self._n:
            return
        try:
            ol = self.query_one("#agent_list", OptionList)
            ol.replace_option_prompt_at_index(lane, self._sidebar_line_for_lane(lane))
        except Exception:
            pass

    def _mount_lane_widgets(self, idx: object, *, hidden: bool) -> SelectableRichLog:
        # Keep direct refs — query_one on an unmounted Vertical fails in Textual (dynamic /fork).
        # Widget ids come from a counter, not the lane's position: positions are reused.
        self._widget_serial += 1
        idx = f"f{self._widget_serial}"
        thinking_log = SelectableRichLog(
            classes="thinking_log",
            id=f"thinking-{idx}",
            highlight=False,
            markup=True,
            wrap=True,
            auto_scroll=True,
        )
        thinking_panel = Vertical(
            NoSelectStatic("Thinking", classes="thinking_title"),
            thinking_log,
            classes="thinking_panel",
            id=f"thinking-panel-{idx}",
        )
        chat = SelectableRichLog(
            classes="chat_log",
            id=f"chat-{idx}",
            highlight=False,
            markup=True,
            wrap=True,
            auto_scroll=True,
        )
        chat_lane = Vertical(chat, classes="chat_lane", id=f"chat-lane-{idx}")
        lane_cls = "lane-pane hidden" if hidden else "lane-pane"
        lane = Vertical(thinking_panel, chat_lane, classes=lane_cls, id=f"lane-{idx}")
        self._lane_verticals.append(lane)
        self._thinking_logs.append(thinking_log)
        self._chat_logs.append(chat)
        container = self.query_one("#lanes_container", Vertical)
        container.mount(lane)
        return chat

    def _sync_thinking_log(self, lane: int) -> None:
        log = self._thinking_logs[lane]
        text = self._thinking_buf.get(lane, "").strip()
        log.clear()
        if text:
            log.write(Text.from_markup(f"[dim]{escape(text)}[/dim]"))

    def _scroll_chat_to_end(self, lane: int) -> None:
        """Keep chat pinned to latest line after lane layout height changes."""
        chat = self._chat_logs[lane]

        def _scroll() -> None:
            chat.scroll_end(animate=False, immediate=True, x_axis=False)

        self.call_after_refresh(_scroll)

    def _show_thinking_panel(self, lane: int) -> None:
        lane_node = self._lane_verticals[lane]
        if "thinking_open" not in lane_node.classes:
            lane_node.add_class("thinking_open")
            self._scroll_chat_to_end(lane)

    def _thinking_pinned(self) -> bool:
        """``/set thinking_panel always``: the panel stays open and keeps the last reasoning."""
        app = self._embed_app
        if app is None:
            return False
        try:
            return app.settings.get_str(("agent", "thinking_panel"), default="auto") == "always"
        except Exception:
            return False

    def _apply_thinking_pin(self) -> None:
        """Bring every pane in line with the ``thinking_panel`` setting (it can change at any time)."""
        pinned = self._thinking_pinned()
        for lane, node in enumerate(self._lane_verticals):
            if pinned == ("thinking_pinned" in node.classes):
                continue
            if pinned:
                node.add_class("thinking_pinned", "thinking_open")
                self._scroll_chat_to_end(lane)
            else:
                node.remove_class("thinking_pinned")
                if not self._thinking_follow.get(lane):
                    self._hide_thinking_panel(lane)

    def _hide_thinking_panel(self, lane: int, *, new_turn: bool = False) -> None:
        """Close the panel. When it is pinned open it stays, and is emptied only for a new turn."""
        lane_node = self._lane_verticals[lane]
        if "thinking_pinned" in lane_node.classes and self._thinking_pinned():
            if new_turn:
                self._thinking_logs[lane].clear()
            return
        was_open = "thinking_open" in lane_node.classes
        lane_node.remove_class("thinking_open")
        self._thinking_logs[lane].clear()
        if was_open:
            self._scroll_chat_to_end(lane)

    def _fork_new_lane(
        self,
        name: str,
        cmds: List[str],
        parent_lane: int,
        *,
        switch_to_new: bool,
        clean: bool = False,
    ) -> Optional[int]:
        """
        Create a lane or reuse an existing label. Returns lane index, or ``None`` on failure.

        ``clean``: the new agent keeps the parent's settings, tools and directory but starts
        with an empty conversation (the ``agent_start`` tool).
        """
        from agentlib import fork_embedded_session

        nm = (name or "").strip()
        if not nm:
            return None
        matches = self._lanes_matching_name(nm)
        if len(matches) > 1:
            lanes_s = ", ".join(str(i + 1) for i in matches)
            self._feedback_chat(
                parent_lane,
                f"[yellow]Cannot fork {nm!r}: ambiguous name (lanes {lanes_s}).[/yellow]",
            )
            return None
        if len(matches) == 1:
            lane_idx = matches[0]
            ol = self.query_one("#agent_list", OptionList)
            if switch_to_new:
                self._show_lane(lane_idx)
                ol.highlighted = lane_idx
            self._chat_logs[parent_lane].write(
                Text.from_markup(
                    f"[dim]Reused existing lane [bold]{escape(nm)}[/bold] (no duplicate fork).[/dim]\n"
                )
            )
            filtered = [c.strip() for c in cmds if c.strip()]
            if filtered:
                self._execute_lines_chain(lane_idx, filtered)
            self._sync_prompt_enabled()
            return lane_idx

        parent_sess = self._sessions[parent_lane]
        new_idx = self._n
        new_sess = fork_embedded_session(parent_sess, app=self._embed_app)
        if clean:
            new_sess.messages = []
            new_sess.repl_last_user_query = None
            new_sess.repl_last_assistant_answer = None
        new_sess.set_ask_user(lambda q, s=new_sess: self._ask_user_bridge(s, q))
        new_sess.deliver_scheduled = lambda line, s=new_sess: self._deliver_scheduled(s, line)
        self._bind_fork_hooks(new_sess)

        chat = self._mount_lane_widgets(new_idx, hidden=not switch_to_new)
        ol = self.query_one("#agent_list", OptionList)
        self._lane_labels.append(nm)
        ol.add_option(Option(self._sidebar_line_for_lane(new_idx), id=f"agent-f{self._widget_serial}"))
        self._sessions.append(new_sess)
        self._chat_live_buf[new_idx] = ""
        self._chat_stream_open[new_idx] = False
        self._lane_turn_seq[new_idx] = 0
        self._thinking_buf[new_idx] = ""
        self._thinking_follow[new_idx] = False
        self._n += 1

        self._sync_lane_visual_from(parent_lane, new_idx)

        if switch_to_new:
            hint = (
                f"[bold]{escape(nm)}[/bold] — [dim]forked from lane {parent_lane + 1}[/dim]\n"
                f"[dim]Ctrl+Q quit · /help · /fork …[/dim]"
            )
            parent_note = f"[dim]Fork → [bold]{escape(nm)}[/bold][/dim]\n"
        else:
            how = "started clean by" if clean else "background fork from"
            hint = (
                f"[bold]{escape(nm)}[/bold] — [dim]{how} lane {parent_lane + 1}[/dim]\n"
                f"[dim]Ctrl+S agents · /fork · /fork_background …[/dim]"
            )
            what = "Started agent" if clean else "Fork (background)"
            parent_note = f"[dim]{what} → [bold]{escape(nm)}[/bold][/dim]\n"
        chat.write(Text.from_markup(hint))
        self._chat_logs[parent_lane].write(Text.from_markup(parent_note))

        if switch_to_new:
            self._show_lane(new_idx)
            ol.highlighted = new_idx
        self._sync_prompt_enabled()

        filtered = [c.strip() for c in cmds if c.strip()]
        self._prompt_hist_lines[new_idx] = list(self._prompt_hist_lines.get(parent_lane, []))
        self._prompt_hist_idx.pop(new_idx, None)
        if filtered:
            self._execute_lines_chain(new_idx, filtered)
        return new_idx

    def _handle_fork(self, line: str) -> None:
        parent_lane = self._active_lane
        parsed = parse_fork_command(line)
        if parsed is None:
            self._feedback_chat(
                parent_lane,
                '[yellow]/fork NAME[/yellow] or [yellow]/fork NAME "cmd1,cmd2"[/yellow]',
            )
            return
        name, cmds = parsed
        self._fork_new_lane(name, cmds, parent_lane, switch_to_new=True)

    def _handle_fork_background(self, line: str) -> None:
        parent_lane = self._active_lane
        parsed = parse_fork_background_command(line)
        if parsed is None:
            self._feedback_chat(
                parent_lane,
                '[yellow]/fork_background NAME[/yellow] or '
                '[yellow]/fork_background NAME "cmd1,cmd2"[/yellow]',
            )
            return
        name, cmds = parsed
        self._fork_new_lane(name, cmds, parent_lane, switch_to_new=False)

    def _record_prompt_submission(self, lane: int, text: str) -> None:
        """Append a submitted line to this lane's recall list (dedupe consecutive repeats)."""
        self._prompt_hist_idx[lane] = None
        if not text:
            return
        hist = self._prompt_hist_lines.setdefault(lane, [])
        if hist and hist[-1] == text:
            return
        hist.append(text)
        self._append_startup_lane_submission_to_disk(lane, text)

    def _lanes_matching_name(self, name: str) -> List[int]:
        key = name.casefold().strip()
        if key == "self":
            if 0 <= self._active_lane < len(self._lane_labels):
                return [self._active_lane]
            return []
        return [i for i, lab in enumerate(self._lane_labels) if lab.casefold().strip() == key]

    def _run_on_ui_thread(self, fn: Callable[[], None], *, timeout_s: float = 300.0) -> None:
        """Run ``fn`` on the Textual UI thread and block until it finishes (fork/send hooks)."""
        done = threading.Event()
        err_box: List[BaseException] = []

        def wrapper() -> None:
            try:
                fn()
            except BaseException as e:
                err_box.append(e)
            finally:
                done.set()

        self.call_from_thread(wrapper)
        if not done.wait(timeout=timeout_s):
            raise TimeoutError("Timed out waiting for UI thread")
        if err_box:
            raise err_box[0]

    def _resolve_lane_for_agent(self, agent_name: str) -> tuple[Optional[int], Optional[str]]:
        matches = self._lanes_matching_name(agent_name)
        if not matches:
            return None, f"No agent named {agent_name!r}."
        if len(matches) > 1:
            lanes_s = ", ".join(str(i + 1) for i in matches)
            return None, f"Ambiguous name {agent_name!r} (lanes {lanes_s})."
        return matches[0], None

    def _bind_fork_hooks(self, sess) -> None:
        """``fork_agent()`` in ``/call_python``: fork from the lane this session is in when called."""
        sess.python_fork_agent = lambda name, cmds=None, s=sess: self._fork_lane_hook(s, name, cmds, background=False)
        sess.python_fork_background_agent = lambda name, cmds=None, s=sess: self._fork_lane_hook(
            s, name, cmds, background=True
        )

    def _worker_thread(self, lane: int) -> Optional[threading.Thread]:
        if 0 <= lane < len(self._sessions):
            return self._lane_worker_threads.get(id(self._sessions[lane]))
        return None

    def _is_worker_thread_of(self, sess) -> bool:
        th = self._lane_worker_threads.get(id(sess))
        return th is not None and th is threading.current_thread()

    def _ui_for(self, sess, fn: Callable[..., None], *args) -> None:
        """From a worker thread: run ``fn(lane, *args)`` on the UI thread for the lane ``sess`` is in
        *then*. Dropped when the agent has been closed. Never capture a lane index across a turn."""

        def run() -> None:
            k = self._lane_of_session(sess)
            if k is not None:
                fn(k, *args)

        self._call_ui(run)

    def _call_ui(self, fn: Callable[..., None], *args) -> None:
        """``call_from_thread`` that is quiet when the app has already shut down."""
        try:
            self.call_from_thread(fn, *args)
        except RuntimeError:
            pass

    def _emit_for_session(self, sess, ev: dict, turn_seq: Optional[int] = None) -> None:
        self._ui_for(sess, self._dispatch_emit, dict(ev), turn_seq)

    def _wait_until_session_idle(self, sess, poll: float = 0.05) -> None:
        """Block until the agent is not busy (``/turn`` semantics). No-op on its own worker thread."""
        if self._is_worker_thread_of(sess):
            return
        while True:
            k = self._lane_of_session(sess)
            if k is None or k not in self._busy_lanes:
                return
            time.sleep(poll)

    def _run_turn_for_lane_sync(self, agent_name: str, cmd: str) -> dict:
        """Blocking turn on a lane: wait until idle, run with emit + transcript, return full result."""
        lane_idx, err = self._resolve_lane_for_agent(agent_name)
        if err:
            return {"ok": False, "error": err}
        box: List[dict] = []

        def worker() -> None:
            try:
                box.append(self._python_delegate_bridge(agent_name, cmd.strip()))
            except BaseException as e:
                box.append({"type": "command", "quit": False, "output": f"{type(e).__name__}: {e}"})

        th = threading.Thread(target=worker, name=f"agent-turn-sync-{lane_idx}", daemon=True)
        th.start()
        th.join()
        return {"ok": True, "result": box[0] if box else {"type": "command", "quit": False, "output": ""}}

    def _fork_lane_hook(
        self,
        parent,
        name: str,
        commands=None,
        *,
        background: bool = False,
    ) -> dict:
        """Run fork UI on the Textual thread; parent lane is the session's lane index (not sidebar focus)."""
        cmds = [str(c).strip() for c in (commands or []) if str(c).strip()]
        nm = (name or "").strip()
        if not nm:
            return {"type": "fork", "ok": False, "error": "fork requires a non-empty name"}
        box: List[dict] = []

        def ui() -> None:
            try:
                before_n = self._n
                parent_lane = parent if isinstance(parent, int) else self._lane_of_session(parent)
                if parent_lane is None:
                    parent_lane = self._active_lane
                lane_idx = self._fork_new_lane(nm, cmds, parent_lane, switch_to_new=not background)
                if lane_idx is None:
                    box.append({"type": "fork", "ok": False, "error": f"fork {nm!r} failed"})
                elif self._n == before_n:
                    box.append(
                        {
                            "type": "fork",
                            "ok": True,
                            "reused": True,
                            "lane": lane_idx,
                            "label": nm,
                        }
                    )
                else:
                    box.append(
                        {
                            "type": "fork",
                            "ok": True,
                            "lane": lane_idx,
                            "label": nm,
                        }
                    )
            except Exception as e:
                box.append({"type": "fork", "ok": False, "error": str(e)})

        try:
            self._run_on_ui_thread(ui)
        except Exception as e:
            return {"type": "fork", "ok": False, "error": str(e)}
        return box[0] if box else {"type": "fork", "ok": False, "error": "no result"}

    def _python_delegate_bridge(self, agent_name: str, cmd: str) -> dict:
        """Host hook for ``ai(cmd, agent_name)`` inside ``/call_python``."""
        from agentlib.sink import emit_sink_scope, sink_delegate_capture_append

        matches = self._lanes_matching_name((agent_name or "").strip())
        if not matches:
            return {"type": "command", "quit": False, "output": f"No agent named {agent_name!r}."}
        if len(matches) > 1:
            lanes_s = ", ".join(str(i + 1) for i in matches)
            return {
                "type": "command",
                "quit": False,
                "output": f"Ambiguous agent {agent_name!r} (lanes {lanes_s}).",
            }
        sess = self._sessions[matches[0]]
        cmd_stripped = (cmd or "").strip()
        self._wait_until_session_idle(sess)
        # Match _run_line: show the user message in this lane's chat before the model runs.
        turn_box: List[int] = []

        def prep() -> None:
            k = self._lane_of_session(sess)
            if k is not None:
                turn_box.append(self._prepare_turn_ui(k, cmd_stripped))

        self.call_from_thread(prep)
        if not turn_box:
            return {"type": "command", "quit": False, "output": f"Agent {agent_name!r} has been closed."}
        turn_seq = turn_box[0]
        nested_worker = self._is_worker_thread_of(sess)
        if not nested_worker:
            self._ui_for(sess, self._set_lane_busy, True)
        captured: List[str] = []

        def emit_fn(ev, ts=turn_seq):
            self._emit_for_session(sess, ev, ts)
            sink_delegate_capture_append(ev, captured)

        try:
            with emit_sink_scope(emit_fn):
                res = sess.execute_line(cmd_stripped)
        finally:
            if not nested_worker:
                self._ui_for(sess, self._set_lane_busy, False)

        cap = "".join(captured).rstrip()
        if isinstance(res, dict) and cap:
            from agentlib.tools.session_control import merge_command_transcript_output

            if res.get("type") == "command":
                cur = (res.get("output") or "").strip()
                merged = merge_command_transcript_output(cur, cap)
                if merged != cur:
                    res = {**res, "output": merged}
            elif res.get("type") == "turn":
                ans = (res.get("answer") or "").strip()
                merged = merge_command_transcript_output(ans, cap)
                if merged:
                    res = {**res, "answer": merged}

        # Delegate bypasses _run_line → _turn_done; still append final assistant / command
        # output to this lane's transcript (same as _apply_turn_result after a normal turn).
        self._ui_for(
            sess, lambda k, r=res, ts=turn_seq: self._apply_turn_result(k, r, finalize_busy=False, turn_seq=ts)
        )
        return res

    def _python_enqueue_bridge(self, agent_name: str, cmd: str) -> dict:
        """Schedule ``execute_line`` on another lane (main thread); same semantics as ``/send``."""
        box: List[dict] = []

        def ui() -> None:
            try:
                box.append(self._enqueue_turn_for_lane(agent_name.strip(), cmd.strip()))
            except Exception as e:
                box.append({"ok": False, "error": str(e)})

        try:
            self._run_on_ui_thread(ui)
        except Exception as e:
            return {"ok": False, "error": str(e)}
        return box[0] if box else {"ok": False, "error": "no result"}

    def _enqueue_turn_for_lane(self, agent_name: str, cmd: str) -> dict:
        """Must run on the Textual UI thread. Starts ``cmd`` on ``lane`` or appends to its queue."""
        lane_idx, err = self._resolve_lane_for_agent(agent_name)
        if err:
            return {"ok": False, "error": err}
        label = self._lane_labels[lane_idx]
        if lane_idx in self._busy_lanes:
            self._lane_turn_queues.setdefault(lane_idx, []).append(cmd)
            return {"ok": True, "queued": True, "lane": lane_idx, "label": label}
        self._run_line(lane_idx, cmd)
        return {"ok": True, "queued": False, "lane": lane_idx, "label": label}

    def _drain_lane_queue(self, lane: int) -> None:
        # A typed command may be one that does not occupy the lane (/send): carry on after it.
        while 0 <= lane < len(self._sessions) and lane not in self._busy_lanes:
            sess = self._sessions[lane]
            q = self._lane_turn_queues.get(lane)
            if not q:
                return
            nxt = q.pop(0)
            if not q:
                self._lane_turn_queues.pop(lane, None)
            if not isinstance(nxt, _TypedLine):
                self._run_line(lane, nxt)
                return
            self._dispatch_typed(lane, str(nxt))
            if lane >= len(self._sessions) or self._sessions[lane] is not sess:
                return  # the command closed or moved the agent

    def _handle_turn(self, line: str) -> None:
        lane = self._active_lane
        parsed = parse_turn_command(line)
        if parsed is None:
            self._feedback_chat(
                lane,
                "[yellow]Usage:[/yellow] /turn AGENT COMMAND…  ·  "
                '/turn self "cmd1,cmd2,…" (blocking; waits if agent is busy)',
            )
            return
        agent_name, cmds = parsed
        for cmd in cmds:
            r = self._run_turn_for_lane_sync(agent_name, cmd)
            if not r.get("ok"):
                self._feedback_chat(
                    lane,
                    f"[yellow]{escape(str(r.get('error', '/turn failed')))}[/yellow]",
                )
                return
            # Transcript + streaming: _python_delegate_bridge → _apply_turn_result on target lane.

    def _handle_send(self, line: str) -> None:
        lane = self._active_lane
        parsed = parse_send_command(line)
        if parsed is None:
            self._feedback_chat(
                lane,
                "[yellow]Usage:[/yellow] /send AGENT COMMAND…  ·  "
                '/send AGENT "cmd1,cmd2,…" (quotes and commas like /fork)',
            )
            return
        agent_name, cmds = parsed
        for cmd in cmds:
            r = self._enqueue_turn_for_lane(agent_name, cmd)
            if not r.get("ok"):
                self._feedback_chat(
                    lane,
                    f"[yellow]{escape(str(r.get('error', '/send failed')))}[/yellow]",
                )
                return
            lab = escape(str(r.get("label", agent_name)))
            preview = cmd if len(cmd) <= 200 else cmd[:197] + "…"
            preview_esc = escape(preview)
            if r.get("queued"):
                self._feedback_chat(
                    lane,
                    f"[dim]Queued for[/dim] [bold]{lab}[/bold]: [dim]{preview_esc}[/dim]",
                )
            else:
                self._feedback_chat(
                    lane,
                    f"[dim]Started on[/dim] [bold]{lab}[/bold]: [dim]{preview_esc}[/dim]",
                )

    def _python_host_bridge(self, payload: dict) -> dict:
        """Host hook for ``session.host_ctl(...)`` inside ``/call_python`` (main thread)."""
        box: List[dict] = []

        def ui() -> None:
            try:
                box.append(self._host_ctl_dispatch(payload))
            except Exception as e:
                box.append({"ok": False, "error": str(e)})

        try:
            self._run_on_ui_thread(ui)
        except Exception as e:
            return {"ok": False, "error": str(e)}
        return box[0] if box else {"ok": False, "error": "no result"}

    def _host_ctl_dispatch(self, payload: dict) -> dict:
        op = str(payload.get("op") or "")
        raw_arg = payload.get("arg")
        arg_s = str(raw_arg).strip() if raw_arg is not None and str(raw_arg).strip() else ""
        sess = payload.get("session")

        if op == "list_agents":
            lines: List[str] = []
            for i, lab in enumerate(self._lane_labels):
                star = "*" if i == self._active_lane else " "
                lines.append(f"{star} {i + 1}. {lab}")
            return {"ok": True, "text": "\n".join(lines) if lines else "(no agents)"}

        if op == "switch":
            if not arg_s:
                return {"ok": False, "error": "missing agent name"}
            matches = self._lanes_matching_name(arg_s)
            if not matches:
                return {"ok": False, "error": f"No agent named {arg_s!r}"}
            if len(matches) > 1:
                lanes_s = ", ".join(str(i + 1) for i in matches)
                return {"ok": False, "error": f"Ambiguous name {arg_s!r} (lanes {lanes_s})"}
            lane = matches[0]
            ol = self.query_one("#agent_list", OptionList)
            self._active_lane = lane
            self._show_lane(lane)
            ol.highlighted = lane
            self._sync_prompt_enabled()
            return {"ok": True, "text": f"Switched to {self._lane_labels[lane]!r}."}

        if op == "session_save":
            return self._session_save(arg_s, sess)
        if op == "session_load":
            return self._session_load(arg_s, sess)
        if op == "last_answer":
            return self._host_ctl_snapshot(sess, arg_s if arg_s else None, kind="answer")
        if op == "last_question":
            return self._host_ctl_snapshot(sess, arg_s if arg_s else None, kind="question")

        return {"ok": False, "error": f"unknown op {op!r}"}

    def _host_ctl_snapshot(self, source_session, name: Optional[str], *, kind: str) -> dict:
        lane_idx: Optional[int] = None
        if name:
            matches = self._lanes_matching_name(name)
            if not matches:
                return {"ok": False, "error": f"No agent named {name!r}"}
            if len(matches) > 1:
                lanes_s = ", ".join(str(i + 1) for i in matches)
                return {"ok": False, "error": f"Ambiguous name {name!r} (lanes {lanes_s})"}
            lane_idx = matches[0]
        else:
            for i, s in enumerate(self._sessions):
                if s is source_session:
                    lane_idx = i
                    break
            if lane_idx is None:
                return {"ok": False, "error": "Session is not attached to a TUI lane"}
        ts = self._sessions[lane_idx]
        if kind == "answer":
            v = ts.repl_last_assistant_answer
            hint = "(no last assistant answer yet)"
        else:
            v = ts.repl_last_user_query
            hint = "(no last user question yet)"
        text = v.strip() if isinstance(v, str) and v.strip() else hint
        return {"ok": True, "text": text}

    # --- /session save and /session load (agentlib/session_file.py). UI thread. ---

    def _session_save_args(self) -> tuple:
        """``(agents, keyword arguments)`` for the session file functions: every open agent."""
        agents = [
            (sess, self._lane_labels[i]) for i, sess in enumerate(self._sessions) if sess not in self._stopping
        ]
        active = self._lane_labels[self._active_lane] if 0 <= self._active_lane < self._n else ""
        return agents, {"active": active, "extra": {"ended_answers": dict(self._ended_answers)}}

    def _auto_save(self, *, wait: bool = False) -> None:
        """With the ``auto_save`` setting on: save every agent now (after a turn, and on quit).

        What changed is gathered here, on the UI thread, and written by one writer thread in
        order. Only new history is appended; nothing large is rewritten (see session_file).
        """
        from agentlib import session_file as SF

        app = self._embed_app
        if app is None or not SF.auto_save_on(app.settings):
            return
        if not any(sess.messages for sess in self._sessions):
            return  # nothing said yet: do not replace the last run's save with an empty one
        try:
            SF.rotate_autosave_once()
            agents, kw = self._session_save_args()
            busy = [self._sessions[i] for i in self._busy_lanes if 0 <= i < self._n]
            state, ops = SF.prepare_save(
                SF.autosave_path(), "tui", app.settings, agents, skip_conversation_of=busy, **kw
            )
        except Exception:
            return
        if self._auto_save_queue is None:
            import queue

            self._auto_save_queue = queue.Queue()

            def writer(q=self._auto_save_queue) -> None:
                while True:
                    job = q.get()
                    try:
                        SF.run_ops(job[1])
                        SF.write_file(SF.autosave_path(), job[0])
                    except Exception:
                        pass
                    finally:
                        q.task_done()

            threading.Thread(target=writer, name="agent-autosave", daemon=True).start()
        self._auto_save_queue.put((state, ops))
        if wait:
            self._auto_save_queue.join()

    def _resume_autosave(self) -> None:
        """``--resume``: load what auto_save last wrote, as ``/session load autosave`` would."""
        from agentlib import session_file as SF

        chat = self._chat_logs[0]
        if not SF.latest_autosave():
            chat.write(
                Text.from_markup(
                    "[yellow]--resume: no automatic save for this directory. /set auto_save on keeps one.[/yellow]"
                )
            )
            return
        self._run_line(0, f"/session load {SF.AUTOSAVE_NAME}")

    def _session_save(self, path: str, caller) -> dict:
        from agentlib import session_file as SF

        parts, mid_reply = [], []
        for i, sess in enumerate(self._sessions):
            if sess in self._stopping:
                continue
            label = self._lane_labels[i]
            n = len(sess.messages)
            parts.append(f"{label} ({n} message{'' if n == 1 else 's'})")
            if i in self._busy_lanes and sess is not caller:
                mid_reply.append(label)
        agents, kw = self._session_save_args()
        try:
            SF.save_session(path, "tui", self._embed_app.settings, agents, **kw)
        except OSError as e:
            return {"ok": False, "error": f"/session save: {e}", "text": f"/session save: {e}"}
        text = f"Saved {len(agents)} agent{'' if len(agents) == 1 else 's'} to {path}: " + ", ".join(parts) + "."
        if mid_reply:
            text += (
                "\nStill writing a reply when saved, so the file has their conversation up to that point: "
                + ", ".join(mid_reply)
                + "."
            )
        return {"ok": True, "text": text}

    def _session_load(self, path: str, caller) -> dict:
        from agentlib import session_file as SF

        data, err = SF.read_file(path)
        if data is None:
            return {"ok": False, "error": err}
        k = self._lane_of_session(caller)
        if k is None:
            k = self._active_lane
            caller = self._sessions[k]
        # Everything open goes, except the lane running this command, which becomes the first
        # saved agent.
        closed = 0
        while self._n > 1:
            victim = next(i for i in range(self._n) if self._sessions[i] is not caller)
            self._kill_lane_at(victim)
            closed += 1
        k = self._lane_of_session(caller) or 0
        self._stopping.clear()
        self._stopping_names.clear()
        ended = data.get("ended_answers")
        self._ended_answers = {str(a): str(b) for a, b in ended.items()} if isinstance(ended, dict) else {}
        unknown = SF.restore_settings(self._embed_app.settings, data.get("settings"))

        lines = [f"Loaded {os.path.basename(path)} (saved {data.get('saved_at') or '?'})."]
        if closed:
            lines.append(f"Closed {closed} agent{'' if closed == 1 else 's'} that were open.")
        shells: List[tuple] = []
        taken: Set[str] = set()
        for n, agent in enumerate(data["agents"]):
            name = " ".join(str(agent.get("name") or f"Agent {n + 1}").split())[:40] or f"Agent {n + 1}"
            while name.casefold() in taken:
                name += "'"
            taken.add(name.casefold())
            if n == 0:
                lane, sess = k, caller
                self._lane_labels[lane] = name
                self._lane_turn_queues.pop(lane, None)
            else:
                made = self._fork_new_lane(name, [], k, switch_to_new=False, clean=True)
                if made is None:
                    lines.append(f"{name}: could not be opened")
                    continue
                lane, sess = made, self._sessions[made]
            notes = SF.restore_agent(sess, agent, path)
            self._redraw_restored_lane(lane, name, agent)
            self._refresh_sidebar_lane(lane)
            lines.append(SF.summary_line(name, agent, notes, len(sess.messages)))
            shells.append((sess, agent, name))
        want = str(data.get("active") or "").casefold()
        show = next((i for i, lab in enumerate(self._lane_labels) if lab.casefold() == want), k)
        self._show_lane(show)
        self.query_one("#agent_list", OptionList).highlighted = show
        self._sync_prompt_enabled()
        if unknown:
            lines.append("Settings this version does not have were skipped: " + ", ".join(unknown))
        return {"ok": True, "text": "\n".join(lines), "shells": shells}

    _RESTORE_SHOW_MESSAGES = 200

    def _redraw_restored_lane(self, lane: int, name: str, agent: dict) -> None:
        """Replace a pane's contents with the end of the restored conversation."""
        chat = self._chat_logs[lane]
        chat.clear()
        self._chat_live_buf[lane] = ""
        self._chat_stream_open[lane] = False
        self._chat_stream_line_start.pop(lane, None)
        self._chat_block_end.pop(lane, None)
        self._thinking_buf[lane] = ""
        self._thinking_follow[lane] = False
        self._hide_thinking_panel(lane, new_turn=True)
        # From the history, so what was said before a compaction is shown as well.
        said = [
            (m.get("role"), m.get("content"))
            for m in self._sessions[lane].history
            if isinstance(m, dict)
            and m.get("role") in ("user", "assistant", "note")
            and isinstance(m.get("content"), str)
            and m["content"].strip()
        ]
        chat.write(Text.from_markup(f"[bold]{escape(name)}[/bold] — [dim]restored from a saved session[/dim]\n"))
        if len(said) > self._RESTORE_SHOW_MESSAGES:
            hidden = len(said) - self._RESTORE_SHOW_MESSAGES
            chat.write(Text.from_markup(f"[dim]({hidden} earlier messages are in the history but not shown)[/dim]\n"))
            said = said[-self._RESTORE_SHOW_MESSAGES :]
        for role, content in said:
            if role == "note":
                chat.write(Text.from_markup(f"[dim]{escape(content.strip())}[/dim]\n"))
                continue
            who = "[bold green]You[/bold green]" if role == "user" else "[bold cyan]Assistant[/bold cyan]"
            chat.write(Text.from_markup(f"{who}\n{escape(content.strip())}\n"))

    def _deliver_scheduled(self, sess, line: str) -> None:
        """A scheduled line is due for ``sess``: run it in its lane, behind anything it is doing."""

        def ui() -> None:
            k = self._lane_of_session(sess)
            if k is None or sess in self._stopping:
                return
            if k in self._busy_lanes:
                self._lane_turn_queues.setdefault(k, []).append(line)
            else:
                self._run_line(k, line)

        self.call_from_thread(ui)

    # --- Host side of the agent_* tools (tools/agents.py). Called from lane worker threads. ---

    MAX_AGENTS = 1024
    _STOPPING_SUFFIX = " (stopping)"

    def _lane_of_session(self, sess) -> Optional[int]:
        for i, s in enumerate(self._sessions):
            if s is sess:
                return i
        return None

    def _on_ui(self, fn: Callable[[], dict]) -> dict:
        """Run ``fn`` on the UI thread and return its result (or an error dict)."""
        box: List[dict] = []
        try:
            self._run_on_ui_thread(lambda: box.append(fn()))
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return box[0] if box else {"ok": False, "error": "no result"}

    def agents_name_of(self, caller) -> str:
        k = self._lane_of_session(caller)
        return self._lane_labels[k] if k is not None and k < len(self._lane_labels) else ""

    def _agents_find(self, caller, name: str) -> dict:
        """Resolve another agent by name: ``{"ok", "lane", "name", "session"}`` or an error."""
        key = (name or "").casefold().strip()
        matches = [i for i, lab in enumerate(self._lane_labels) if lab.casefold().strip() == key]
        if not matches:
            return {"ok": False, "error": "unknown"}
        if len(matches) > 1:
            return {"ok": False, "error": f'More than one agent is named "{name}".'}
        k = matches[0]
        if self._sessions[k] is caller:
            return {"ok": False, "error": "self"}
        return {"ok": True, "lane": k, "name": self._lane_labels[k], "session": self._sessions[k]}

    def agents_resolve(self, caller, name: str) -> dict:
        res = self._on_ui(lambda: self._agents_find(caller, name))
        return {k: v for k, v in res.items() if k != "session"}

    def agents_list(self, caller) -> List[dict]:
        def ui() -> dict:
            rows = []
            for i, lab in enumerate(self._lane_labels):
                sess = self._sessions[i]
                if sess in self._stopping:
                    continue
                last = sess.repl_last_assistant_answer
                rows.append(
                    {
                        "name": lab,
                        "you": sess is caller,
                        "busy": i in self._busy_lanes or bool(self._lane_turn_queues.get(i)),
                        "last": last if isinstance(last, str) else "",
                    }
                )
            return {"ok": True, "rows": rows}

        return self._on_ui(ui).get("rows") or []

    def agents_start(self, caller, name: str, *, copy: bool) -> dict:
        nm = " ".join((name or "").split())[:40]

        def ui() -> dict:
            if not nm or nm.casefold() == "self" or nm.endswith(self._STOPPING_SUFFIX):
                return {"ok": False, "error": "give the new agent a short name of its own."}
            if self._lanes_matching_name(nm):
                return {
                    "ok": False,
                    "error": f'an agent named "{nm}" already exists. agent_ask sends it a message.',
                }
            if self._n >= self.MAX_AGENTS:
                return {
                    "ok": False,
                    "error": f"{self._n} agents are open already, which is the limit. Stop one with agent_stop first.",
                }
            parent = self._lane_of_session(caller)
            if parent is None:
                parent = self._active_lane
            k = self._fork_new_lane(nm, [], parent, switch_to_new=False, clean=not copy)
            if k is None:
                return {"ok": False, "error": f'could not start "{nm}".'}
            # Only an agent another agent started may close itself (agent_end).
            self._sessions[k].started_by_agent = True
            self._ended_answers.pop(nm.casefold(), None)
            return {"ok": True, "name": nm}

        return self._on_ui(ui)

    def agents_tell(self, caller, name: str, message: str) -> dict:

        def ui() -> dict:
            found = self._agents_find(caller, name)
            if not found.get("ok"):
                return found
            res = self._enqueue_turn_for_lane(found["name"], message.strip())
            if not res.get("ok"):
                return {"ok": False, "error": str(res.get("error") or "could not send")}
            return {"ok": True, "name": found["name"], "queued": bool(res.get("queued"))}

        return self._on_ui(ui)

    def agents_ask(self, caller, name: str, message: str, timeout_s: float) -> dict:
        found = self.agents_resolve(caller, name)
        if not found.get("ok"):
            return found
        box: List[dict] = []

        def worker() -> None:
            try:
                box.append(self._python_delegate_bridge(found["name"], message.strip()))
            except BaseException as e:
                box.append({"type": "error", "output": f"{type(e).__name__}: {e}"})

        th = threading.Thread(target=worker, name="agent-ask", daemon=True)
        th.start()
        th.join(timeout_s)
        if th.is_alive():
            return {"ok": True, "timeout": True, "name": found["name"]}
        res = box[0] if box else {}
        if res.get("type") == "error":
            return {"ok": False, "error": str(res.get("output") or "the agent failed")}
        answer = res.get("output")
        if res.get("type") == "turn":
            # The reply alone: the bridge's "answer" also carries the progress lines of the turn.
            k = self._lanes_matching_name(found["name"])
            last = self._sessions[k[0]].repl_last_assistant_answer if len(k) == 1 else None
            answer = last if isinstance(last, str) and last.strip() else res.get("answer")
        return {"ok": True, "name": found["name"], "answer": answer if isinstance(answer, str) else ""}

    def agents_wait(self, caller, name: str, timeout_s: float) -> dict:
        def find() -> dict:
            found = self._agents_find(caller, name)
            if found.get("ok") or found.get("error") != "unknown":
                return found
            # An agent that is closing, or has closed: its last answer can still be read.
            key = (name or "").casefold().strip()
            for sess in self._stopping:
                if self._stopping_names.get(id(sess), "").casefold() == key and sess is not caller:
                    return {"ok": True, "name": self._stopping_names[id(sess)], "session": sess}
            if key in self._ended_answers:
                return {"ok": True, "name": name.strip(), "ended": True, "answer": self._ended_answers[key]}
            return found

        found = self._on_ui(find)
        if not found.get("ok") or found.get("ended"):
            return found
        sess = found["session"]
        deadline = time.monotonic() + timeout_s
        busy = True
        while True:
            k = self._lane_of_session(sess)
            if k is None:
                last = sess.repl_last_assistant_answer
                return {"ok": True, "name": found["name"], "ended": True, "answer": last if isinstance(last, str) else ""}
            busy = k in self._busy_lanes or bool(self._lane_turn_queues.get(k))
            if not busy or time.monotonic() >= deadline:
                break
            time.sleep(0.1)
        last = sess.repl_last_assistant_answer
        out = {"ok": True, "name": found["name"], "busy": busy, "answer": last if isinstance(last, str) else ""}
        if not busy and sess in self._stopping:
            out["ended"] = True  # closed; only its pane is still waiting to be removed
        return out

    def agents_stop(self, caller, name: str) -> dict:
        def ui() -> dict:
            found = self._agents_find(caller, name)
            if not found.get("ok"):
                return found
            k, sess, label = found["lane"], found["session"], found["name"]
            was_busy = k in self._busy_lanes
            self._kill_lane_at(k)
            return {"ok": True, "name": label, "was_busy": was_busy}

        return self._on_ui(ui)

    def _mark_stopping(self, k: int) -> None:
        """Out of the way at once: the name is free again and the tools no longer list it."""
        sess, label = self._sessions[k], self._lane_labels[k]
        self._stopping.append(sess)
        self._stopping_names[id(sess)] = label
        self._lane_labels[k] = label + self._STOPPING_SUFFIX
        self._refresh_sidebar_lane(k)

    def agents_end(self, caller) -> dict:
        """The calling agent closes itself: its pane goes when the reply it is writing is done."""

        def ui() -> dict:
            k = self._lane_of_session(caller)
            if k is None or caller in self._stopping:
                return {"ok": False, "error": "this agent is already closing."}
            if self._n - len(self._stopping) <= 1:
                return {"ok": False, "error": "you are the only agent, so there is nothing to hand back to. Just answer."}
            if not getattr(caller, "started_by_agent", False):
                return {
                    "ok": False,
                    "error": "no agent started you: the user is talking to you, and closes agents themselves. Just answer.",
                }
            label = self._lane_labels[k]
            self._lane_turn_queues.pop(k, None)
            self._mark_stopping(k)
            return {"ok": True, "name": label}

        return self._on_ui(ui)

    def _reap_stopped(self) -> None:
        """Remove agents that ended themselves (``agent_end``) once their reply is finished. UI thread."""
        for sess in list(self._stopping):
            k = self._lane_of_session(sess)
            if k is None:
                self._stopping.remove(sess)
            elif k not in self._busy_lanes and self._n > 1:
                self._kill_lane_at(k)

    def _sync_lane_visual_from(self, src: int, dst: int) -> None:
        """Copy transcript/UI state from lane ``src`` onto widgets at lane ``dst``."""
        schat = self._chat_logs[src]
        dchat = self._chat_logs[dst]
        dchat.clear()
        dchat.lines.extend(list(schat.lines))
        dchat._widest_line_width = schat._widest_line_width
        dchat._start_line = schat._start_line
        dchat.virtual_size = schat.virtual_size
        dchat._line_cache.clear()
        dchat.refresh()

        st = self._thinking_logs[src]
        dt = self._thinking_logs[dst]
        dt.clear()
        dt.lines.extend(list(st.lines))
        dt._widest_line_width = st._widest_line_width
        dt._start_line = st._start_line
        dt.virtual_size = st.virtual_size
        dt._line_cache.clear()
        dt.refresh()
        if "thinking_open" in self._lane_verticals[src].classes:
            self._lane_verticals[dst].add_class("thinking_open")
        else:
            self._lane_verticals[dst].remove_class("thinking_open")

        self._chat_live_buf[dst] = self._chat_live_buf.get(src, "")
        self._chat_stream_open[dst] = self._chat_stream_open.get(src, False)
        self._lane_turn_seq[dst] = self._lane_turn_seq.get(src, 0)
        for marks in (self._chat_stream_line_start, self._chat_block_end):
            if src in marks:
                marks[dst] = marks[src]
            else:
                marks.pop(dst, None)

    def _kill_lane_at(self, k: int) -> None:
        """Remove lane index ``k``; compact indices by swapping last lane into ``k`` when needed."""
        victim = self._sessions[k]
        if victim in self._stopping:
            self._stopping.remove(victim)
        was_called = self._stopping_names.pop(id(victim), None) or self._lane_labels[k]
        last_said = victim.repl_last_assistant_answer
        self._ended_answers.pop(was_called.casefold(), None)
        self._ended_answers[was_called.casefold()] = last_said if isinstance(last_said, str) else ""
        while len(self._ended_answers) > 256:
            self._ended_answers.pop(next(iter(self._ended_answers)))
        try:
            victim.shells.close_all()  # its shells (and any ssh connection) go with it
        except Exception:
            pass
        from agentlib.scheduler import SCHEDULER

        SCHEDULER.cancel_session(victim)
        # Stop what it was doing. Anything its turn still reports is dropped: it is looked up
        # by session and finds no lane.
        th = self._lane_worker_threads.pop(id(victim), None)
        if th is not None:
            _inject_keyboard_interrupt(th)
        asked = self._pending_questions.pop(id(victim), None)
        if asked is not None:
            asked[0].set()

        last = self._n - 1
        prev_active = self._active_lane
        ol = self.query_one("#agent_list", OptionList)
        victim_widget = self._lane_verticals[k]

        # The last lane takes the freed position. Its widgets and all its per-lane state move
        # with it untouched, so a turn it is in the middle of carries on.
        if k != last:
            for seq in (self._sessions, self._lane_labels, self._lane_verticals, self._thinking_logs, self._chat_logs):
                seq[k] = seq[last]
        for d in (
            self._chat_live_buf, self._chat_stream_open, self._chat_stream_line_start, self._chat_block_end,
            self._chat_held_block,
            self._lane_turn_seq, self._lane_gen_tok_s, self._lane_rate_tracker, self._lane_gen_rate_paint_at,
            self._thinking_buf, self._thinking_follow, self._prompt_hist_lines, self._prompt_hist_idx,
            self._lane_turn_queues,
        ):  # fmt: skip
            d.pop(k, None)
            if k != last and last in d:
                d[k] = d.pop(last)
        for flags in (self._busy_lanes, self._lane_stream_gen_rate):
            flags.discard(k)
            if k != last and last in flags:
                flags.discard(last)
                flags.add(k)
        for seq in (self._sessions, self._lane_labels, self._lane_verticals, self._thinking_logs, self._chat_logs):
            seq.pop()

        victim_widget.remove()
        ol.remove_option_at_index(last)
        self._n -= 1
        if k != last:
            ol.replace_option_prompt_at_index(k, self._sidebar_line_for_lane(k))

        if prev_active == last:
            self._active_lane = k if k != last else max(0, last - 1)
        else:
            self._active_lane = prev_active
        self._active_lane = max(0, min(self._active_lane, self._n - 1))

        ol.highlighted = self._active_lane
        self._show_lane(self._active_lane)
        self._sync_prompt_enabled()

    def _handle_kill(self, line: str) -> None:
        fb = self._active_lane

        name = parse_kill_command(line)
        if name is None:
            self._feedback_chat(
                fb,
                '[yellow]/kill NAME[/yellow] or [yellow]/kill "Long Name"[/yellow]',
            )
            return
        matches = self._lanes_matching_name(name)
        if not matches:
            self._feedback_chat(
                fb,
                f"[yellow]No agent named[/yellow] [bold]{escape(name)}[/bold]",
            )
            return
        if len(matches) > 1:
            lanes_s = ", ".join(str(i + 1) for i in matches)
            self._feedback_chat(
                fb,
                f"[yellow]Ambiguous name[/yellow] [bold]{escape(name)}[/bold] "
                f"[dim](lanes {lanes_s}); give forks distinct names[/dim]",
            )
            return
        k = matches[0]
        if self._n <= 1:
            self._feedback_chat(fb, "[yellow]Cannot remove the last agent.[/yellow]")
            return

        victim_label = self._lane_labels[k]
        self._kill_lane_at(k)

        ack_lane = self._active_lane
        self._feedback_chat(ack_lane, f"[dim]Killed[/dim] [bold]{escape(victim_label)}[/bold]")

    def _execute_lines_chain(self, lane: int, lines: List[str]) -> None:
        if not lines:
            return
        self._set_lane_busy(lane, True)
        session = self._sessions[lane]

        def worker() -> None:
            try:
                for i, ln in enumerate(lines):
                    last = i == len(lines) - 1
                    turn_box: List[int] = []

                    def prep(l=ln) -> None:
                        k = self._lane_of_session(session)
                        if k is not None:
                            turn_box.append(self._prepare_turn_ui(k, l))

                    self.call_from_thread(prep)
                    if not turn_box:
                        return  # the agent was closed
                    turn_seq = turn_box[0]
                    try:
                        res = session.execute_line(
                            ln, emit=lambda ev, ts=turn_seq: self._emit_for_session(session, ev, ts)
                        )
                    except KeyboardInterrupt:
                        self._ui_for(session, self._turn_cancelled)
                        return
                    self._ui_for(
                        session,
                        lambda k, r=res, ts=turn_seq, fin=last: self._apply_turn_result(
                            k, r, finalize_busy=fin, turn_seq=ts
                        ),
                    )
            except BaseException:
                self._ui_for(session, self._turn_error, traceback.format_exc())
            finally:
                self._call_ui(self._clear_worker_ref, session, threading.current_thread())

        th = threading.Thread(target=worker, name="agent-chain", daemon=True)
        self._lane_worker_threads[id(session)] = th
        th.start()

    def _clear_worker_ref(self, session, thread: threading.Thread) -> None:
        if self._lane_worker_threads.get(id(session)) is thread:
            self._lane_worker_threads.pop(id(session), None)

    def _turn_seq_current(self, lane: int) -> int:
        return int(self._lane_turn_seq.get(lane, 0))

    def _turn_seq_is_current(self, lane: int, turn_seq: int) -> bool:
        return self._turn_seq_current(lane) == int(turn_seq)

    # --- Reply blocks -------------------------------------------------------------------
    # Each model generation that produces visible text is one "Assistant" block in the chat
    # log. While it streams, the block is rewritten in place. Once committed it is left alone:
    # tool lines and later replies are written after it, never into it.
    #
    #   _chat_stream_open        the block is still being streamed
    #   _chat_live_buf           text of the current block, or of the last committed one
    #   _chat_stream_line_start  first log line of that block
    #   _chat_block_end          log length just after that block was committed

    def _chat_last_line_blank(self, lane: int) -> bool:
        chat = self._chat_logs[lane]
        held = getattr(chat, "_deferred_renders", None)
        if held:  # a pane not shown yet keeps its writes here, not in ``lines``
            last = held[-1].content
            return isinstance(last, Text) and not last.plain.strip()
        lines = chat.lines
        return not lines or not lines[-1].text.strip()

    @staticmethod
    def _pane_can_rewrite(chat) -> bool:
        """False for a pane that has never been on screen: the log holds its writes back until
        it has a size, so nothing written to it can be taken out again."""
        return bool(getattr(chat, "_size_known", True))

    def _chat_write_live_block(self, lane: int, text: str) -> None:
        """Show ``text`` as the reply being streamed (replacing what was streamed so far)."""
        chat = self._chat_logs[lane]
        if not self._chat_stream_open.get(lane):
            self._chat_stream_line_start.pop(lane, None)
            self._chat_block_end.pop(lane, None)
            self._chat_held_block.pop(lane, None)
            self._chat_stream_open[lane] = True
        self._chat_live_buf[lane] = text
        if not self._pane_can_rewrite(chat):
            # Streaming chunk by chunk here would leave one block per chunk. The reply is
            # written once, whole, when it is complete (_commit_chat_live_answer).
            return
        if lane in self._chat_stream_line_start:
            self._chat_truncate_live_block(lane)
        else:
            if not self._chat_last_line_blank(lane):
                chat.write(Text(""))
            self._chat_stream_line_start[lane] = len(chat.lines)
        chat.write(
            Text.from_markup(f"[bold cyan]Assistant[/bold cyan]\n{escape(text)}"),
            scroll_end=True,
        )
        chat.refresh()

    def _commit_chat_live_answer(self, lane: int) -> None:
        """The streamed reply is complete: leave it in the log and stop rewriting it."""
        if not self._chat_stream_open.get(lane):
            return
        chat = self._chat_logs[lane]
        text = self._chat_live_buf.get(lane, "")
        if not text.strip():
            self._discard_chat_live_answer(lane)
            return
        if lane not in self._chat_stream_line_start:
            # Not written while it streamed (the pane was never on screen): write it now.
            if not self._chat_last_line_blank(lane):
                chat.write(Text(""))
            held = getattr(chat, "_deferred_renders", None)
            if not self._pane_can_rewrite(chat) and held is not None:
                self._chat_held_block[lane] = len(held)
            else:
                self._chat_stream_line_start[lane] = len(chat.lines)
            chat.write(Text.from_markup(f"[bold cyan]Assistant[/bold cyan]\n{escape(text)}"), scroll_end=True)
        chat.write(Text(""), scroll_end=True)
        self._chat_stream_open[lane] = False
        if lane in self._chat_stream_line_start:
            self._chat_block_end[lane] = len(chat.lines)

    def _discard_chat_live_answer(self, lane: int) -> None:
        """Drop the in-progress reply from the log (the model started over)."""
        if self._chat_stream_open.get(lane):
            self._chat_truncate_live_block(lane)
        self._reset_chat_live_answer(lane)

    def _reset_chat_live_answer(self, lane: int) -> None:
        """Forget the current block (its text stays in the log)."""
        self._chat_live_buf[lane] = ""
        self._chat_stream_open[lane] = False
        self._chat_stream_line_start.pop(lane, None)
        self._chat_block_end.pop(lane, None)
        self._chat_held_block.pop(lane, None)

    def _chat_truncate_live_block(self, lane: int) -> None:
        """Remove the log lines of the current block."""
        chat = self._chat_logs[lane]
        start = self._chat_stream_line_start.get(lane)
        if start is None or start >= len(chat.lines):
            return
        del chat.lines[start:]
        chat._line_cache.clear()
        chat.refresh()

    def _write_final_answer_block(self, lane: int, text: str) -> None:
        """Show the answer for the turn, without repeating a reply that already shows it."""
        body = (text or "").strip()
        if not body:
            return
        self._commit_chat_live_answer(lane)
        chat = self._chat_logs[lane]
        shown = self._chat_live_buf.get(lane, "").strip()
        start = self._chat_stream_line_start.get(lane)
        if shown == body:
            self._reset_chat_live_answer(lane)
            return
        held = getattr(chat, "_deferred_renders", None)
        held_at = self._chat_held_block.get(lane)
        if start is not None and self._chat_block_end.get(lane) == len(chat.lines):
            # The streamed reply is still the newest thing in the log and the answer differs
            # from it: the answer takes its place.
            self._chat_truncate_live_block(lane)
        elif held_at is not None and held is not None and len(held) == held_at + 2:
            # The same, in a pane that has not been shown yet: its reply and the blank line
            # after it are the last two writes still held back.
            held.pop()
            held.pop()
        elif not self._chat_last_line_blank(lane):
            chat.write(Text(""))
        chat.write(
            Text.from_markup(f"[bold cyan]Assistant[/bold cyan]\n{escape(body)}\n"),
            scroll_end=True,
        )
        self._reset_chat_live_answer(lane)

    def _reset_lane_gen_rate_tracker(self, lane: int) -> None:
        """Drop in-flight sampling state; keep last measured tok/s for display."""
        self._lane_rate_tracker.pop(lane, None)
        self._lane_gen_rate_paint_at.pop(lane, None)

    def _maybe_paint_header_gen_rate(self, lane: int, *, force: bool = False) -> None:
        """Sample tok/s while busy; refresh header icon at most once per second."""
        if lane != self._active_lane:
            return
        measuring = lane not in self._lane_gen_tok_s
        if lane in self._busy_lanes:
            now = time.monotonic()
            last = self._lane_gen_rate_paint_at.get(lane, 0.0)
            if force or (now - last) >= self._header_gen_rate_interval_s:
                self._lane_gen_rate_paint_at[lane] = now
                tr = self._lane_rate_tracker.get(lane)
                if tr is not None:
                    rate = tr.sample_interval(
                        min_elapsed=0.2 if force else self._header_gen_rate_interval_s * 0.9
                    )
                    if rate is not None:
                        self._lane_gen_tok_s[lane] = rate
                measuring = lane not in self._lane_gen_tok_s
            elif not force:
                return
        self._refresh_header_gen_rate(lane, measuring=measuring)

    def _track_gen_rate_delta(self, lane: int, delta_text: str) -> None:
        """Accumulate streamed answer tokens (rate sampled on header refresh cadence)."""
        if not delta_text or lane not in self._busy_lanes:
            return
        if lane in self._lane_stream_gen_rate:
            return
        tr = self._lane_rate_tracker.get(lane)
        if tr is None:
            tr = GenRateTracker()
            self._lane_rate_tracker[lane] = tr
        tr.add_tokens(estimate_tokens_from_text(delta_text))
        self._maybe_paint_header_gen_rate(lane)

    def _apply_stream_gen_rate(self, lane: int, rate: float) -> None:
        """Use Ollama eval_count-based rate from the streaming layer (preferred over text estimate)."""
        if rate < 0:
            return
        self._lane_stream_gen_rate.add(lane)
        tr = self._lane_rate_tracker.get(lane)
        if tr is not None:
            tr.clear_period()
        self._lane_gen_tok_s[lane] = float(rate)
        if lane == self._active_lane:
            self._refresh_header_gen_rate(lane)

    @staticmethod
    def _short_tokens(n: int) -> str:
        if n < 1000:
            return str(n)
        if n < 100_000:
            return f"{n / 1000:.1f}k"
        if n < 1_000_000:
            return f"{n / 1000:.0f}k"
        return f"{n / 1_000_000:.2f}M".replace(".00M", "M")

    def _context_usage_text(self, lane: int) -> str:
        """How full the agent's context window is: ``context 12.4k / 262k (5%)``. ``~`` marks an estimate."""
        try:
            used, window, measured = self._sessions[lane].context_usage()
        except Exception:
            return ""
        mark = "" if measured else "~"
        if not window:
            return f"context {mark}{self._short_tokens(used)}" if used else ""
        pct = min(999, round(100 * used / window))
        return f"context {mark}{self._short_tokens(used)} / {self._short_tokens(window)} ({pct}%)"

    def _header_status_icon(self, lane: int, *, measuring: bool = False) -> str:
        """Status dot + optional tok/s for the header (matches sidebar icons)."""
        busy = lane in self._busy_lanes
        dot = self._SIDEBAR_BUSY_ICON if busy else self._SIDEBAR_IDLE_ICON
        if not busy:
            return dot
        if lane in self._lane_gen_tok_s:
            rate = self._lane_gen_tok_s[lane]
            rate_s = f"{rate:.0f}/s" if rate >= 100 else f"{rate:.1f}/s"
            return f"{dot} {rate_s}"
        if measuring:
            return f"{dot} …/s"
        return dot

    def _refresh_header_gen_rate(self, lane: Optional[int] = None, *, measuring: bool = False) -> None:
        """Show active-lane status (●/○) and tok/s in the header icon slot."""
        ln = self._active_lane if lane is None else lane
        if ln != self._active_lane:
            return
        self.title = "Agent TUI"
        bits = [self._context_usage_text(ln)]
        try:
            sess = self._sessions[ln]
            host = sess.shells.remote_host() if sess._shells_in_use() else ""
        except Exception:
            host = ""
        if host:
            bits.append(f"shell on {host}")
        from agentlib import sandbox

        if sandbox.active():
            bits.append("sandbox")
        self.sub_title = " · ".join(b for b in bits if b)
        try:
            header = self.query_one("#app_header", Header)
            header_icon = header.query_one(HeaderIcon)
        except Exception:
            return
        busy = ln in self._busy_lanes
        if busy:
            header_icon.add_class("lane-busy")
            header_icon.remove_class("lane-idle")
        else:
            header_icon.add_class("lane-idle")
            header_icon.remove_class("lane-busy")
        header.icon = self._header_status_icon(ln, measuring=measuring)

    def _prepare_turn_ui(self, lane: int, line: str) -> int:
        self._commit_chat_live_answer(lane)
        self._reset_chat_live_answer(lane)
        seq = self._turn_seq_current(lane) + 1
        self._lane_turn_seq[lane] = seq
        chat = self._chat_logs[lane]
        if not self._chat_last_line_blank(lane):
            chat.write(Text(""))
        chat.write(Text.from_markup(f"[bold green]You[/bold green]\n{escape(line)}\n"))
        self._reset_lane_gen_rate_tracker(lane)
        self._lane_stream_gen_rate.discard(lane)
        self._lane_gen_tok_s.pop(lane, None)
        self._thinking_buf[lane] = ""
        self._thinking_follow[lane] = False
        self._hide_thinking_panel(lane, new_turn=True)
        return seq

    def _show_lane(self, index: int) -> None:
        index = max(0, min(index, self._n - 1))
        self._active_lane = index
        for i in range(self._n):
            lane_node = self._lane_verticals[i]
            if i != index:
                lane_node.add_class("hidden")
            else:
                lane_node.remove_class("hidden")
        self._refresh_header_gen_rate(
            measuring=self._active_lane in self._busy_lanes
            and self._active_lane not in self._lane_gen_tok_s
        )

    def _write_mcp_notice(self, text: str) -> None:
        """UI thread: show an MCP status line in the focused lane's transcript."""
        if not self._chat_logs:
            self._pending_mcp_notices.append(text)
            return
        lane = min(max(self._active_lane, 0), len(self._chat_logs) - 1)
        self._feedback_chat(lane, f"[dim]{escape(text)}[/dim]")

    def _mcp_notice(self, text: str) -> None:
        """``AgentApp`` MCP notifier: called from the UI thread, a lane worker, or the resync thread."""
        if threading.get_ident() == self._thread_id:
            self._write_mcp_notice(text)
            return
        self.call_from_thread(self._write_mcp_notice, text)

    def _feedback_chat(self, lane: int, markup: str) -> None:
        """Transient slash / REPL command text in the chat log (same band as ``/show`` via sink)."""
        self._chat_logs[lane].write(Text.from_markup(markup))

    @on(OptionList.OptionSelected, "#agent_list")
    def agent_selected(self, event: OptionList.OptionSelected) -> None:
        self._show_lane(event.option_index)
        self._prompt_hist_idx[self._active_lane] = None
        pr = self.query_one("#prompt", TextArea)
        _set_prompt_text(pr, "")
        self._sync_prompt_enabled()

    def _emit_for(self, lane: int, ev: dict, turn_seq: Optional[int] = None) -> None:
        payload = dict(ev)
        self.call_from_thread(self._dispatch_emit, lane, payload, turn_seq)

    def _dispatch_emit(self, lane: int, ev: dict, turn_seq: Optional[int] = None) -> None:
        if turn_seq is not None and not self._turn_seq_is_current(lane, turn_seq):
            return
        t = ev.get("type") or "output"

        text = ev.get("text")
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        end = ev.get("end", "\n")
        partial = bool(ev.get("partial"))

        chat = self._chat_logs[lane]

        if t == "answer_commit":
            self._commit_chat_live_answer(lane)
            return

        if t == "answer_reset":
            self._discard_chat_live_answer(lane)
            return

        if t == "steer":
            # The model has the note now: it is part of the conversation from here.
            self._commit_chat_live_answer(lane)
            self._thinking_buf[lane] = ""
            chat.write(Text.from_markup(f"[bold green]You[/bold green] [dim](added while it worked)[/dim]\n{escape(text)}\n"))
            return

        if t == "thinking_done":
            self._thinking_follow[lane] = False
            return

        if not text and end == "\n" and not partial:
            return

        if t == "gen_rate":
            rate = ev.get("tok_per_sec")
            if isinstance(rate, (int, float)):
                self._apply_stream_gen_rate(lane, float(rate))
            return

        if t == "thinking":
            if not self._thinking_follow.get(lane):
                self._thinking_follow[lane] = True
                self._thinking_buf[lane] = ""
            self._thinking_buf[lane] += text
            self._track_gen_rate_delta(lane, text)
            if self._thinking_buf[lane].strip():
                self._show_thinking_panel(lane)
                self._sync_thinking_log(lane)
            return

        if t in ("progress", "warning", "stderr", "debug", "error"):
            style = "yellow" if t == "warning" else "red" if t == "error" else "dim"
            chat.write(Text.from_markup(f"[{style}]{escape(text)}[/{style}]"))
            return

        if t == "final_answer" or (t == "answer" and not partial):
            self._hide_thinking_panel(lane)
            self._write_final_answer_block(lane, text)
            return

        if t == "answer":
            # The whole reply so far, not a delta.
            self._hide_thinking_panel(lane)
            text = text.rstrip()
            prev = self._chat_live_buf.get(lane, "") if self._chat_stream_open.get(lane) else ""
            if text == prev:
                return
            if text.startswith(prev):
                self._track_gen_rate_delta(lane, text[len(prev) :])
            self._chat_write_live_block(lane, text)
            return

        if t == "output":
            if partial:
                return
            if _is_activity_output_line(text):
                chat.write(Text(escape(text)))
            else:
                chat.write(Text.from_markup(f"[dim]{escape(text)}[/dim]"))
            return

        chat.write(Text.from_markup(f"[magenta]{t}[/magenta] {escape(text)}"))

    def _lane_question(self, lane: int) -> Optional[Tuple[threading.Event, List[str]]]:
        """The pending ``ask_user`` question for ``lane``, if its turn is waiting on the user."""
        if 0 <= lane < len(self._sessions):
            return self._pending_questions.get(id(self._sessions[lane]))
        return None

    def _ask_user_bridge(self, session, question: str) -> str:
        """``ask_user`` tool for a lane (runs on that lane's worker thread).

        Shows the question in the lane's chat, unlocks the prompt for that lane, and blocks
        until the user submits a reply there. The turn stays busy meanwhile; Ctrl+C cancels it.
        """
        ev = threading.Event()
        box: List[str] = []
        key = id(session)

        def show() -> None:
            if session not in self._sessions:
                ev.set()
                return
            lane = self._sessions.index(session)
            self._pending_questions[key] = (ev, box)
            if self._chat_stream_open.get(lane):
                self._commit_chat_live_answer(lane)
            self._chat_logs[lane].write(
                Text.from_markup(
                    f"[bold yellow]Question[/bold yellow]\n{escape(question)}\n"
                    "[dim]Type your answer below and press Enter.[/dim]\n"
                )
            )
            self._scroll_chat_to_end(lane)
            self._refresh_sidebar_lane(lane)
            self._sync_prompt_enabled()

        def clear() -> None:
            if self._pending_questions.get(key, (None,))[0] is ev:
                self._pending_questions.pop(key, None)
            self._sync_prompt_enabled()

        self.call_from_thread(show)
        try:
            # Short waits so a cancel (KeyboardInterrupt injected into this thread) gets through.
            while not ev.wait(0.2):
                pass
        finally:
            try:
                self.call_from_thread(clear)
            except Exception:
                pass
        return box[0] if box else ""

    def _answer_lane_question(self, lane: int, line: str) -> bool:
        """Deliver ``line`` as the reply to the lane's pending question. False if none is pending."""
        pending = self._lane_question(lane)
        if pending is None:
            return False
        ev, box = pending
        self._pending_questions.pop(id(self._sessions[lane]), None)
        self._chat_logs[lane].write(Text.from_markup(f"[bold green]You[/bold green]\n{escape(line)}\n"))
        box.append(line)
        ev.set()
        self._sync_prompt_enabled()
        return True

    def _sync_prompt_enabled(self) -> None:
        pr = self.query_one("#prompt", TextArea)
        # Never disabled: what is typed while the agent works is a note for it (Enter, Ctrl+R)
        # or its next request (Ctrl+N).
        pr.disabled = False
        pr.focus()

    def _set_lane_busy(self, lane: int, busy: bool) -> None:
        if busy:
            self._busy_lanes.add(lane)
            if lane == self._active_lane:
                self._lane_gen_rate_paint_at.pop(lane, None)
                self._maybe_paint_header_gen_rate(lane, force=True)
        else:
            if lane == self._active_lane:
                self._maybe_paint_header_gen_rate(lane, force=True)
            self._busy_lanes.discard(lane)
            if lane == self._active_lane:
                self._refresh_header_gen_rate(lane)
            if self._stopping:
                # After this handler: its caller still uses the lane index.
                self.call_later(self._reap_stopped)
            self.call_later(self._auto_save)
        self._refresh_sidebar_lane(lane)
        self._sync_prompt_enabled()

    def action_submit_prompt_message(self, how: str = "step") -> None:
        """Send the prompt (invoked when Enter is pressed in ``PromptTextArea``).

        ``how`` matters only while the agent works: see ``_typed_while_working``."""
        pr = self.query_one("#prompt", TextArea)
        if self.screen.focused is not pr or pr.disabled:
            raise SkipAction()
        line = (pr.text or "").strip()
        _set_prompt_text(pr, "")
        lane = self._active_lane
        if not line or lane >= len(self._sessions):
            return
        if self._answer_lane_question(lane, line):
            return
        self._record_prompt_submission(lane, line)
        if lane in self._busy_lanes:
            self._typed_while_working(lane, line, how)
            return
        self._dispatch_typed(lane, line)

    def _dispatch_typed(self, lane: int, line: str) -> None:
        """Run a line the user typed for ``lane``, which is idle."""
        if lane == self._active_lane:
            if line.startswith("/send"):
                self._handle_send(line)
                return
            if line.startswith("/turn"):
                self._handle_turn(line)
                return
            if line.startswith("/kill"):
                self._handle_kill(line)
                return
            if line.startswith("/fork_background"):
                self._handle_fork_background(line)
                return
            if line.startswith("/fork"):
                self._handle_fork(line)
                return
        self._run_line(lane, line, typed=True)

    def _typed_while_working(self, lane: int, line: str, how: str) -> None:
        """A line typed while ``lane`` works on a request.

        Plain text is a note for the model: read at its next step (``step``) or at once, by
        stopping the reply it is writing (``now``). A command, and anything sent with
        ``after``, runs when the request is finished.
        """
        if line.startswith(("/send", "/kill")) and lane == self._active_lane:
            # These act on agents, not on this conversation: no reason to wait.
            (self._handle_send if line.startswith("/send") else self._handle_kill)(line)
            return
        shown = escape(line if len(line) <= 200 else line[:200] + "…")
        if how == "after" or line.startswith("/"):
            self._lane_turn_queues.setdefault(lane, []).append(_TypedLine(line))
            self._feedback_chat(lane, f"[dim]Next, when this is finished: {shown}[/dim]")
            return
        self._sessions[lane].steer(line, now=(how == "now"))
        when = "now" if how == "now" else "at the model's next step"
        self._feedback_chat(lane, f"[dim]Note, to be read {when} (Esc takes it back): {shown}[/dim]")

    def action_steer_now(self) -> None:
        """Ctrl+R: the model reads the typed note now, or the notes that are waiting."""
        pr = self.query_one("#prompt", TextArea)
        lane = self._active_lane
        if self.screen.focused is not pr or lane >= len(self._sessions):
            raise SkipAction()
        if lane not in self._busy_lanes or self._lane_question(lane) is not None:
            self.action_submit_prompt_message()
            return
        if (pr.text or "").strip():
            self.action_submit_prompt_message(how="now")
            return
        sess = self._sessions[lane]
        if sess.steer_pending():
            sess.steer("", now=True)
            self._feedback_chat(lane, "[dim]The waiting note is being read now.[/dim]")
        else:
            self._feedback_chat(lane, "[dim]Nothing to add: type a note first.[/dim]")

    def action_queue_after(self) -> None:
        """Ctrl+N: keep the typed line for when the request in hand is finished."""
        pr = self.query_one("#prompt", TextArea)
        if self.screen.focused is not pr:
            raise SkipAction()
        self.action_submit_prompt_message(how="after")

    def action_retract_note(self) -> None:
        """Esc: take back the notes the model has not read yet, into the prompt."""
        pr = self.query_one("#prompt", TextArea)
        lane = self._active_lane
        if self.screen.focused is not pr or lane >= len(self._sessions) or lane not in self._busy_lanes:
            raise SkipAction()
        notes = self._sessions[lane].take_steer_notes()
        if not notes:
            raise SkipAction()
        typed = (pr.text or "").strip()
        _set_prompt_text(pr, "\n\n".join(notes + ([typed] if typed else [])))
        self._feedback_chat(lane, "[dim]Note taken back.[/dim]")

    def _run_line(self, lane: int, line: str, *, typed: bool = False) -> None:
        turn_seq = self._prepare_turn_ui(lane, line)
        self._set_lane_busy(lane, True)

        session = self._sessions[lane]
        if typed:
            # What the user typed here may quit the program; /quit arriving any other way
            # (sent by another agent, a schedule) only closes the agent it reached.
            self._typed_turn[id(session)] = turn_seq

        def worker() -> None:
            # Everything below goes through the session: by the time the turn ends, another
            # agent may have closed and this one may sit at a different position.
            try:
                res = session.execute_line(line, emit=lambda ev: self._emit_for_session(session, ev, turn_seq))
                self._ui_for(session, self._turn_done, res, turn_seq)
            except KeyboardInterrupt:
                self._ui_for(session, self._turn_cancelled)
            except BaseException:
                self._ui_for(session, self._turn_error, traceback.format_exc())
            finally:
                self._call_ui(self._clear_worker_ref, session, threading.current_thread())

        th = threading.Thread(target=worker, name="agent-turn", daemon=True)
        self._lane_worker_threads[id(session)] = th
        th.start()

    def _turn_error(self, lane: int, tb: str) -> None:
        self._set_lane_busy(lane, False)
        if 0 <= lane < len(self._sessions):
            self._sessions[lane].take_steer_notes()  # they were about the request that failed
        self._chat_logs[lane].write(Text.from_markup(f"[bold red]Turn error[/bold red]\n{escape(tb)}"))
        self._reset_chat_live_answer(lane)
        self._thinking_buf[lane] = ""
        self._thinking_follow[lane] = False
        self._hide_thinking_panel(lane)

    def _late_notes_become_next(self, lane: int) -> None:
        """Notes that came too late for the request (it had no further step) are asked next."""
        if not 0 <= lane < len(self._sessions):
            return
        notes = self._sessions[lane].take_steer_notes()
        if notes:
            self._lane_turn_queues.setdefault(lane, []).insert(0, _TypedLine("\n\n".join(notes)))

    def _turn_cancelled(self, lane: int) -> None:
        """Worker raised KeyboardInterrupt (user confirmed cancel on the interrupt prompt)."""
        self._lane_turn_queues.pop(lane, None)
        if 0 <= lane < len(self._sessions):
            self._sessions[lane].take_steer_notes()  # they were about the cancelled request
        self._feedback_chat(lane, "[yellow][Cancelled][/yellow]")
        self._reset_chat_live_answer(lane)
        self._thinking_buf[lane] = ""
        self._thinking_follow[lane] = False
        self._hide_thinking_panel(lane)
        self._set_lane_busy(lane, False)

    def _turn_done(self, lane: int, res: dict, turn_seq: int) -> None:
        self._apply_turn_result(lane, res, finalize_busy=True, turn_seq=turn_seq)

    def _apply_turn_result(
        self, lane: int, res: dict, *, finalize_busy: bool, turn_seq: int
    ) -> None:
        if not self._turn_seq_is_current(lane, turn_seq):
            return
        try:
            if res.get("quit"):
                sess = self._sessions[lane]
                if self._typed_turn.get(id(sess)) == turn_seq or self._n <= 1:
                    self.exit()
                    return
                # Sent here by another agent or a schedule: this agent closes, the rest carry on.
                res = {**res, "quit": False}
                if sess not in self._stopping:
                    self._mark_stopping(lane)
                return
            chat = self._chat_logs[lane]

            if res.get("type") == "command":
                out = res.get("output") or ""
                if str(out).strip():
                    chat.write(Text.from_markup(f"[yellow]{escape(str(out))}[/yellow]"))
                pre = res.get("prefill_prompt")
                if (
                    isinstance(pre, str)
                    and pre
                    and lane == self._active_lane
                ):
                    pr = self.query_one("#prompt", TextArea)
                    _set_prompt_text(pr, pre)
                    pr.focus()
                return

            if res.get("type") == "turn":
                ans = res.get("answer")
                if isinstance(ans, str) and ans.strip():
                    self._write_final_answer_block(lane, ans)
        finally:
            if not self._turn_seq_is_current(lane, turn_seq):
                return
            self._reset_chat_live_answer(lane)
            self._thinking_buf[lane] = ""
            self._thinking_follow[lane] = False
            self._hide_thinking_panel(lane)
            if finalize_busy:
                self._set_lane_busy(lane, False)
                self._late_notes_become_next(lane)
                self._drain_lane_queue(lane)
            if not res.get("quit") and 0 <= lane < self._n:
                self._refresh_sidebar_lane(lane)


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Multi-agent TUI (embedded sessions + streaming emit).")
    p.add_argument("-v", "--verbose", action="count", default=0)
    p.add_argument(
        "--debug_log",
        "--debug-log",
        dest="debug_llm_log",
        metavar="FILE",
        default=None,
        help="Append full LLM request JSON (verbose-3 style) to FILE; no extra TUI output.",
    )
    p.add_argument(
        "--agent",
        action="append",
        dest="agents",
        metavar="LABEL[:MODEL]",
        help="Agent slot (repeat). Examples: Planner:llama3.2:latest or Research",
    )
    p.add_argument(
        "--theme",
        default="terminal",
        metavar="NAME",
        help="Colours: 'terminal' (default) matches the terminal's colour scheme; "
        "or a Textual theme name such as textual-dark, nord, gruvbox, ansi-dark.",
    )
    p.add_argument(
        "--config",
        metavar="PATH",
        default=None,
        help="Use PATH as the settings file instead of ~/.agent.json (read at start, written by /save).",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Start from the session that the auto_save setting last saved (same as /session load autosave).",
    )
    p.add_argument(
        "--sandbox",
        action="store_true",
        help="Run inside a macOS sandbox: files can be changed only in this directory and in "
        "temporary directories. The network stays open. (Also: /set sandbox on.)",
    )
    p.add_argument("--no-sandbox", action="store_true", help="Do not use the sandbox even if the sandbox setting is on.")
    p.add_argument(
        "--sandbox-allow",
        action="append",
        default=[],
        metavar="DIR",
        help="With the sandbox: one more directory the agent may change (repeatable).",
    )
    args = p.parse_args(argv)
    if args.config is not None:
        if not str(args.config).strip():
            p.error("--config requires a file path.")
        from agentlib.prefs import set_agent_prefs_path_override

        set_agent_prefs_path_override(args.config)  # before any session reads its settings
    from agentlib.app import _enter_sandbox_if_wanted

    flags = (["--sandbox"] if args.sandbox else []) + (["--no-sandbox"] if args.no_sandbox else [])
    for extra_dir in args.sandbox_allow:
        flags += ["--sandbox-allow", extra_dir]
    _enter_sandbox_if_wanted(
        flags, real_cli=argv is None, history_path=os.path.join(os.path.expanduser("~"), ".agent_repl_history")
    )
    colors = {}
    if args.theme == "terminal":
        from agentlib.terminal_colors import query_terminal_colors

        colors = query_terminal_colors()  # before Textual takes over the terminal
    AgentTuiApp(
        theme=args.theme,
        terminal_colors=colors,
        verbose=int(args.verbose),
        agent_specs=args.agents,
        debug_llm_log_path=args.debug_llm_log,
        resume=bool(args.resume),
    ).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
