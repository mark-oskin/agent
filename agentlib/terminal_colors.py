"""Ask the terminal for its colour scheme, so the TUI can match it.

Terminals answer colour queries (OSC 10 foreground, OSC 11 background, OSC 4 palette entry)
with the colours of whatever scheme the user has chosen. ``query_terminal_colors`` sends the
queries and collects the replies; ``textual_theme_from_colors`` turns them into a Textual theme.

A "device attributes" query is sent last. Every terminal answers that one, so when a terminal
does not support colour queries we see its answer and stop, instead of waiting for a timeout.
"""

from __future__ import annotations

import os
import re
import time
from typing import Dict, Optional, Union

ColorKey = Union[str, int]  # "fg", "bg", or a palette index 0-15

_REPLY_RE = re.compile(
    r"\x1b\](10|11|4;(\d+));rgb:([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})"
)
_DEVICE_ATTRIBUTES_RE = re.compile(r"\x1b\[\?[\d;]*c")
_THEME_NAME = "terminal"
_FALLBACK_PRIMARY = "#0178D4"


def _component(hex_digits: str) -> int:
    """One colour channel, given with 1-4 hex digits, as 0-255."""
    return round(int(hex_digits, 16) * 255 / (16 ** len(hex_digits) - 1))


def parse_color_replies(data: str) -> Dict[ColorKey, str]:
    """Colours found in terminal replies, as ``#rrggbb``, keyed by "fg", "bg" or palette index."""
    out: Dict[ColorKey, str] = {}
    for m in _REPLY_RE.finditer(data or ""):
        rgb = "#%02x%02x%02x" % tuple(_component(m.group(i)) for i in (3, 4, 5))
        if m.group(1) == "10":
            out["fg"] = rgb
        elif m.group(1) == "11":
            out["bg"] = rgb
        elif int(m.group(2)) < 16:
            out[int(m.group(2))] = rgb
    return out


def query_terminal_colors(timeout: float = 1.0) -> Dict[ColorKey, str]:
    """Ask the controlling terminal for its colours. Empty when there is no terminal to ask."""
    try:
        import select
        import termios

        fd = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
    except (ImportError, OSError):
        return {}
    try:
        saved = termios.tcgetattr(fd)
    except termios.error:
        os.close(fd)
        return {}
    data = ""
    try:
        raw = termios.tcgetattr(fd)
        raw[3] &= ~(termios.ECHO | termios.ICANON)  # no echo of the replies, no line buffering
        termios.tcsetattr(fd, termios.TCSANOW, raw)
        queries = "\x1b]10;?\x1b\\\x1b]11;?\x1b\\"
        queries += "".join(f"\x1b]4;{i};?\x1b\\" for i in range(16))
        os.write(fd, (queries + "\x1b[c").encode())
        deadline = time.monotonic() + timeout
        while not _DEVICE_ATTRIBUTES_RE.search(data):
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                break
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            data += chunk.decode("latin-1")
    except OSError:
        pass
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSANOW, saved)
        finally:
            os.close(fd)
    return parse_color_replies(data)


def _is_dark(rgb: str) -> bool:
    r, g, b = (int(rgb[i : i + 2], 16) for i in (1, 3, 5))
    return (0.299 * r + 0.587 * g + 0.114 * b) < 128


def textual_theme_from_colors(colors: Dict[ColorKey, str]):
    """A Textual ``Theme`` built from terminal colours, or None without a background and foreground."""
    if "bg" not in colors or "fg" not in colors:
        return None
    from textual.theme import Theme

    return Theme(
        name=_THEME_NAME,
        primary=colors.get(4, _FALLBACK_PRIMARY),  # blue
        secondary=colors.get(6),  # cyan
        warning=colors.get(3),  # yellow
        error=colors.get(1),  # red
        success=colors.get(2),  # green
        accent=colors.get(5),  # magenta
        foreground=colors["fg"],
        background=colors["bg"],
        dark=_is_dark(colors["bg"]),
    )


def rich_terminal_theme_from_colors(colors: Dict[ColorKey, str]):
    """A Rich ``TerminalTheme`` (what "cyan", "yellow"... mean), or None without all 16 colours."""
    if "bg" not in colors or "fg" not in colors or any(i not in colors for i in range(16)):
        return None
    from rich.terminal_theme import TerminalTheme

    def triplet(rgb: str):
        return tuple(int(rgb[i : i + 2], 16) for i in (1, 3, 5))

    return TerminalTheme(
        triplet(colors["bg"]),
        triplet(colors["fg"]),
        [triplet(colors[i]) for i in range(8)],
        [triplet(colors[i]) for i in range(8, 16)],
    )
