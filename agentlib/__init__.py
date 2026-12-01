"""
agentlib: the agent implementation behind the ``agent`` CLI and ``agent_tui``.

``agentlib.app`` is the composition root (``AgentApp``, ``main``); the names exported
here are the embedding API (see ``DEVELOPERS.md``).
"""

from .settings import AgentSettings
from .session import AgentSession, SessionLineResult
from .embedding import build_embedded_session, fork_embedded_session

__all__ = [
    "AgentSettings",
    "AgentSession",
    "SessionLineResult",
    "build_embedded_session",
    "fork_embedded_session",
]

