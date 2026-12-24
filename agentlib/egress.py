"""A forwarding proxy that connects to the public internet only.

A browser run for someone who is not trusted with this computer's own network (a member's
browser in ``agent_http``) is pointed at this proxy. Every connection the browser makes then
passes ``allowed``: the host is resolved here, each address it resolves to must be public, and
the connection is made to the address that was checked, so a name cannot answer with a public
address for the check and a private one for the connection.

One exception can be given: plain HTTP to a port on this computer, for paths that start with
a prefix (``agent_http`` uses it for the pages it hosts, ``/p/``).
"""

from __future__ import annotations

import ipaddress
import select
import socket
import threading
from typing import Optional, Tuple
from urllib.parse import urlsplit

_MAX_HEAD = 65536
_IDLE_SECONDS = 120


def public_address(host: str, port: int) -> Optional[str]:
    """An address of ``host`` to connect to, or None when any address it has is not public."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return None
    found = None
    for info in infos:
        addr = info[4][0].split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            return None
        mapped = getattr(ip, "ipv4_mapped", None)
        if not (mapped or ip).is_global:
            return None
        found = found or addr
    return found


class PublicOnlyProxy:
    def __init__(self, *, local_port: int = 0, local_prefix: str = "/p/"):
        self.local_port = int(local_port or 0)
        self.local_prefix = local_prefix
        self.port = 0
        self.refused = 0
        self._sock: Optional[socket.socket] = None

    def start(self) -> int:
        """Listen on a free port of this computer. Returns the port."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(64)
        self._sock, self.port = sock, sock.getsockname()[1]
        threading.Thread(target=self._accept, name="public-only-proxy", daemon=True).start()
        return self.port

    def stop(self) -> None:
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def _accept(self) -> None:
        sock = self._sock
        while sock is not None and self._sock is sock:
            try:
                client, _addr = sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def allowed(self, host: str, port: int, path: str, tunnel: bool) -> Optional[Tuple[str, int]]:
        """Where to connect for this request, or None to refuse it."""
        if (
            self.local_port
            and not tunnel
            and port == self.local_port
            and host in ("127.0.0.1", "localhost")
            and path.startswith(self.local_prefix)
            and "/../" not in path
            and "%" not in path.split("?", 1)[0]
        ):
            return "127.0.0.1", port
        addr = public_address(host, port)
        return (addr, port) if addr else None

    def _serve(self, client: socket.socket) -> None:
        upstream = None
        try:
            client.settimeout(30)
            head = b""
            while b"\r\n\r\n" not in head:
                chunk = client.recv(8192)
                if not chunk or len(head) > _MAX_HEAD:
                    return
                head += chunk
            top, rest = head.split(b"\r\n\r\n", 1)
            lines = top.split(b"\r\n")
            try:
                method, target, version = lines[0].decode("latin-1").split(" ", 2)
            except ValueError:
                return
            tunnel = method.upper() == "CONNECT"
            if tunnel:
                host, _, port_s = target.rpartition(":")
                path = ""
            else:
                url = urlsplit(target)
                if url.scheme.lower() != "http" or not url.hostname:
                    return self._refuse(client)
                host, port_s = url.hostname, str(url.port or 80)
                path = (url.path or "/") + ("?" + url.query if url.query else "")
            host = host.strip("[]")
            try:
                port = int(port_s)
            except ValueError:
                return self._refuse(client)
            where = self.allowed(host, port, path, tunnel)
            if where is None:
                return self._refuse(client)
            upstream = socket.create_connection(where, timeout=30)
            if tunnel:
                client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
            else:
                # One request to a connection, so that the next one is checked too.
                kept = [
                    ln
                    for ln in lines[1:]
                    if not ln.lower().startswith((b"proxy-connection:", b"connection:", b"proxy-authorization:"))
                ]
                first = f"{method} {path} {version}".encode("latin-1")
                upstream.sendall(b"\r\n".join([first] + kept + [b"Connection: close"]) + b"\r\n\r\n")
            if rest:
                upstream.sendall(rest)
            self._relay(client, upstream)
        except OSError:
            pass
        finally:
            for s in (client, upstream):
                try:
                    if s is not None:
                        s.close()
                except OSError:
                    pass

    def _refuse(self, client: socket.socket) -> None:
        self.refused += 1
        body = b"This address is not on the public internet, so it cannot be opened from here.\n"
        client.sendall(
            b"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain; charset=utf-8\r\nConnection: close\r\n"
            + f"Content-Length: {len(body)}\r\n\r\n".encode()
            + body
        )

    @staticmethod
    def _relay(a: socket.socket, b: socket.socket) -> None:
        a.settimeout(None)
        b.settimeout(None)
        while True:
            ready, _w, _x = select.select([a, b], [], [], _IDLE_SECONDS)
            if not ready:
                return
            for src in ready:
                data = src.recv(65536)
                if not data:
                    return
                (b if src is a else a).sendall(data)
