"""Where the browser toolset (``tools/web.py``) gets its settings.

The toolset is a plugin and knows nothing about the app; the app installs a provider here.
"""

from __future__ import annotations

from typing import Callable, Dict

DEFAULTS: Dict[str, object] = {
    "engine": "chromium",  # chromium | webkit
    "headless": True,  # False shows the browser window
    "executable": "",  # path to a Chromium-family browser such as Brave; empty: Playwright's own
    "profile_dir": "",  # directory that keeps cookies and logins between runs; empty: start clean
}

_provider: Callable[[], Dict[str, object]] = lambda: {}


def set_provider(fn: Callable[[], Dict[str, object]]) -> None:
    global _provider
    _provider = fn


def current() -> Dict[str, object]:
    """The settings in effect, with defaults filled in."""
    out = dict(DEFAULTS)
    try:
        got = _provider() or {}
    except Exception:
        got = {}
    for key in DEFAULTS:
        if got.get(key) not in (None, ""):
            out[key] = got[key]
    return out
