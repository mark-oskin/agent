"""Which session is running the current line.

A plugin tool handler gets only its parameters. One that acts for the session calling it
(starting a helper agent beside *this* agent) asks here. The value is per thread and per
nested call, so sessions on different threads never see each other's.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Optional

_current: ContextVar[Optional[Any]] = ContextVar("_agent_current_session", default=None)


def current_session() -> Optional[Any]:
    """The ``AgentSession`` whose ``execute_line`` is running on this thread, if any."""
    return _current.get()


@contextmanager
def session_scope(session: Any) -> Iterator[None]:
    token = _current.set(session)
    try:
        yield
    finally:
        _current.reset(token)
