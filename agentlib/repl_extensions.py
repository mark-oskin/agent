"""REPL extension loading via ``/load`` — user-supplied Python registers slash commands.

``/load`` may pass options after the path (tokens after the first ``--``); see ``AgentSession._cmd_repl_load``.
They appear on :attr:`ReplExtensionRegistry.load_flags` as normalized names.

Optionally define ``describe_repl_load_options() -> str`` so ``/load FILE.py --help``, ``-h``, or
``/load info FILE.py`` can print extension-specific documentation without registering the module.
"""

from __future__ import annotations

import shlex
from typing import Any, Callable, FrozenSet, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from agentlib.session import AgentSession

# Maximum nested ``execute_line`` depth when running post-load lines from ``/load``.
MAX_REPL_POST_LOAD_DEPTH = 32


class ReplExtensionRegistry:
    """
    Passed to ``register_repl(session, registry)`` from a loaded extension module.

    Use :meth:`register_command` to bind ``/name`` handlers. Use :meth:`invoke_call_python`
    to forward to ``/call_python THIS_SCRIPT subcommand …`` with safe quoting.
    """

    def __init__(
        self,
        session: "AgentSession",
        script_path: str,
        *,
        load_flags: FrozenSet[str] = frozenset(),
    ) -> None:
        self.session = session
        self.script_path = script_path
        #: Normalized ``/load`` option names (e.g. ``{"single_lane"}`` from ``--single_lane``).
        self.load_flags: FrozenSet[str] = frozenset(load_flags)
        self._keys: List[str] = []
        self._help_chunks: List[str] = []

    def command_keys(self) -> tuple[str, ...]:
        return tuple(self._keys)

    def help_chunks(self) -> tuple[str, ...]:
        """Paragraphs passed to :meth:`register_help` for this load (shown after core ``/help``)."""
        return tuple(self._help_chunks)

    def register_help(self, text: str) -> None:
        """
        Append free-form help for this extension (shown after the built-in ``/help`` list).

        Use plain lines without a leading indent; each ``register_help`` call is one block.
        """
        t = (text or "").strip()
        if t:
            self._help_chunks.append(t)

    def register_command(
        self,
        name: str,
        handler: Callable[..., Any],
        *,
        complete: Optional[Callable[..., Any]] = None,
    ) -> None:
        """Register ``/foo`` (``name`` may be ``foo`` or ``/foo``). Handler receives ``(session, rest)``."""
        key = (name or "").strip().lower()
        if not key.startswith("/"):
            key = "/" + key.lstrip("/")
        self.session._repl_register_extension_command(key, handler, complete=complete)
        self._keys.append(key)

    def register_settings(
        self,
        ext_id: str,
        defaults: dict,
        *,
        help: Optional[dict] = None,
    ) -> None:
        """Declare this extension's settings: ``defaults`` maps each key to its default value
        (the value's type is the setting's type) and ``help`` maps keys to one-line descriptions.

        They then work like any other setting: ``/set ID.KEY VALUE``, ``/show ID``,
        ``/reset ID.KEY``, saved by ``/save`` under ``extensions.ID`` in the prefs file. Read them
        with ``session.settings.extension_values(ID)``.
        """
        self.session.settings.register_extension_settings(ext_id, defaults, help)

    def register_listener(self, event: str, fn: Callable[..., Any]) -> None:
        """Have ``fn(session, **info)`` called when ``event`` happens in the session.

        - ``line_start`` (``line``): a line is about to be run.
        - ``line_done`` (``line``, ``result``): it has been run; ``result`` is what
          ``execute_line`` returns, or ``None`` if it raised.
        - ``compacted``: the context was just replaced by a summary. Messages the listener
          adds to ``session.messages`` now are part of the new context.

        A line run from inside another (an extension calling ``execute_line``) is announced
        too. A listener that raises is reported as a warning and the session carries on.
        """
        self.session._repl_extension_listen(self.script_path, event, fn)

    def call_python_line(self, subcommand: str, rest: str = "") -> str:
        """Build a single ``/call_python`` line for this extension's script (quoted)."""
        return _format_call_python_invocation(self.script_path, subcommand, rest)

    def invoke_call_python(self, subcommand: str, rest: str = "") -> Any:
        """Run ``/call_python <this script> <subcommand> …`` through normal REPL dispatch."""
        return self.session._execute_command_line(self.call_python_line(subcommand, rest))


def _format_call_python_invocation(script_path: str, subcommand: str, rest: str = "") -> str:
    parts = ["/call_python", shlex.quote(script_path), shlex.quote(subcommand.strip() or "")]
    tail = (rest or "").strip()
    if not tail:
        return " ".join(parts)
    try:
        extra = shlex.split(tail)
    except ValueError:
        parts.append(tail)
        return " ".join(parts)
    parts.extend(shlex.quote(x) for x in extra)
    return " ".join(parts)
