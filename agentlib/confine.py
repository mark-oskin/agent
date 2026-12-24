"""Keep one session's tools inside a directory and away from this computer's own network.

A host that serves several people (``agent_http``) confines the sessions of those who are
not the owner: ``confine(session, root, tools)``. From then on, in that session:

- only the listed tools run;
- a tool that takes a path reads and writes inside ``root`` and nowhere else;
- ``fetch_page`` and ``download_file`` reach public web addresses only, not this computer,
  the home network or anything else that is not on the public internet.

This holds for the tools in the list. It is not a wall around a shell or Python: a confined
session must not be given ``run_command``, ``call_python`` or ``session_command``.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from typing import AbstractSet, Any, Callable, Iterable, Optional
from urllib.parse import urljoin, urlsplit

from agentlib.session_context import current_session

# Tools that can run arbitrary code or commands: never part of a confined session.
UNCONFINABLE = frozenset({"run_command", "call_python", "session_command", "use_git", "ask_user"})

# Tools whose ``path`` parameter names a file or directory.
_PATH_TOOLS = frozenset(
    {"read_file", "write_file", "edit_file", "replace_text", "list_directory", "grep", "find_files", "download_file"}
)


def confine(session: Any, root: str, tools: Iterable[str]) -> None:
    """Confine ``session`` to ``root`` and to ``tools`` (see the module text)."""
    allowed = frozenset(tools)
    bad = sorted(allowed & UNCONFINABLE)
    if bad:
        raise ValueError(f"a confined session cannot have: {', '.join(bad)}")
    real = os.path.realpath(root)
    os.makedirs(real, exist_ok=True)
    session.confine_dir = real
    session.confine_tools = allowed
    session.session_cwd = real
    session._rebind_session_fs_tools()


def _confinement() -> tuple:
    s = current_session()
    root = getattr(s, "confine_dir", None) if s is not None else None
    if not root:
        return None, frozenset()
    return root, getattr(s, "confine_tools", None) or frozenset()


def inside(path: str, root: str) -> bool:
    """True when ``path``, with every link followed, is ``root`` or below it."""
    real = os.path.realpath(path)
    return real == root or real.startswith(root.rstrip(os.sep) + os.sep)


def url_refusal(url: object) -> Optional[str]:
    """Why a confined session may not fetch ``url``, or None when it may."""
    u = str(url or "").strip()
    parts = urlsplit(u)
    if parts.scheme.lower() not in ("http", "https"):
        return f"{u!r} is not a web address (http:// or https://)."
    host = parts.hostname or ""
    if not host:
        return f"{u!r} has no host name."
    try:
        infos = socket.getaddrinfo(host, parts.port or (443 if parts.scheme.lower() == "https" else 80))
    except (OSError, UnicodeError):
        return None  # does not resolve: the fetch itself will say so
    for info in infos:
        addr = info[4][0].split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            continue
        mapped = getattr(ip, "ipv4_mapped", None)
        if mapped is not None:
            ip = mapped
        if not ip.is_global:
            return f"{host} is not on the public internet; only public web pages can be fetched here."
    return None


def refusal(tool: str, params: object) -> Optional[str]:
    """The result to give the model in place of running ``tool``, or None to run it.

    Called by the turn loop for every tool call; a session that is not confined is never refused.
    """
    root, allowed = _confinement()
    if root is None:
        return None
    if tool not in allowed:
        return f"Tool error: {tool} is not available in this session. Use one of your other tools, or answer the user."
    p = params if isinstance(params, dict) else {}
    if tool in _PATH_TOOLS:
        raw = str(p.get("path") or "").strip() or root
        if not os.path.isabs(raw):
            raw = os.path.join(root, raw)
        if not inside(raw, root):
            return (
                f"Tool error: {p.get('path')!r} is outside this user's folder. Files can only be read and "
                "written inside it; use a path relative to the folder, such as notes/plan.md."
            )
    urls: list = []
    if tool == "fetch_page":
        many = p.get("urls")
        urls = list(many) if isinstance(many, list) and many else [p.get("url")]
    elif tool == "download_file":
        urls = [p.get("url")]
    for u in urls:
        why = url_refusal(u)
        if why:
            return f"Tool error: {why}"
    return None


def get(getter: Callable[..., Any], url: str, **kw: Any) -> Any:
    """``getter(url, **kw)`` (``requests.get``); for a confined session, refusing an address
    that is not public, including one a public page redirects to."""
    root, _allowed = _confinement()
    if root is None:
        return getter(url, **kw)
    import requests

    why = url_refusal(url)
    if why:
        raise requests.exceptions.InvalidURL(why)

    def check_redirect(resp: Any, *_a: Any, **_k: Any) -> Any:
        if getattr(resp, "is_redirect", False):
            target = urljoin(resp.url, resp.headers.get("location", ""))
            bad = url_refusal(target)
            if bad:
                raise requests.exceptions.InvalidURL(bad)
        return resp

    return getter(url, hooks={"response": check_redirect}, **kw)


def tools_for(known: AbstractSet[str], wanted: Iterable[str]) -> frozenset:
    """``wanted`` tools that exist and may be confined."""
    return frozenset(t for t in wanted if t in known and t not in UNCONFINABLE)
