"""The web server of ``agent_http``: a login, a chat page, and the calls the page makes.

Only the standard library is used. Every call but the login needs the login cookie, and every
call that changes something needs the ``X-Agent`` header too, which a page on another site
cannot send.

Pages people publish are served under ``/p/`` to anyone who has their address. Their scripts
were written by the model, so every response under ``/p/`` carries a ``sandbox`` policy: the
page runs with an origin of its own, without the login cookie and without any way to make the
chat's calls. All such a page can reach is ``/p/SLUG/_data`` (what it saved) and
``/p/SLUG/_ask`` (a question to the model, limited per hour).
"""

from __future__ import annotations

import base64
import binascii
import ipaddress
import json
import os
import re
import time
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlsplit

from agentlib.webapp.chats import Hub
from agentlib.webapp.store import LOGIN_DAYS, OWNER, Store, StoreError

COOKIE = "agent_login"
MAX_BODY = 1_000_000
MAX_MESSAGE_CHARS = 200_000
MAX_IMAGES = 4  # pictures with one message
MAX_SEND_BODY = 24_000_000  # a message with its pictures
_HOST_RE = re.compile(r"^[A-Za-z0-9.\-:\[\]]{1,255}$")
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
_STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
    "/manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json"),
}
_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data: blob:; object-src 'none'; base-uri 'none'; "
        "frame-ancestors 'none'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
# For everything under /p/. ``sandbox`` without allow-same-origin is what keeps a published
# page's script away from the chat; ORIGIN is filled in with our own address, because 'self'
# means nothing to a page whose origin is its own.
_PAGE_POLICY = (
    "sandbox allow-scripts allow-forms allow-modals allow-popups allow-popups-to-escape-sandbox allow-downloads; "
    "default-src ORIGIN 'unsafe-inline' 'unsafe-eval' data: blob:; "
    "img-src ORIGIN data: blob: https:; media-src ORIGIN data: blob: https:; "
    "connect-src ORIGIN; form-action ORIGIN; base-uri 'none'; object-src 'none'"
)
_PAGE_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, PUT, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Max-Age": "600",
}


class _Problem(Exception):
    def __init__(self, status: int, text: str):
        super().__init__(text)
        self.status = status
        self.text = text


def _local_host(host: str) -> bool:
    """True for a name or address that is this computer or the home network (plain HTTP is expected there)."""
    h = (host or "").strip().lower()
    if h.startswith("["):  # [::1]:8080
        h = h[1:].split("]", 1)[0]
    elif h.count(":") == 1:
        h = h.split(":", 1)[0]
    if h in ("localhost", "") or h.endswith(".local") or "." not in h:
        return True
    try:
        return not ipaddress.ip_address(h).is_global
    except ValueError:
        return False


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "agent_http"
    sys_version = ""
    timeout = 60  # a browser that stops talking does not hold a thread for ever

    store: Store
    hub: Hub

    # --- plumbing ---------------------------------------------------------------------------

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003 - quiet: one line per login only
        return

    def _send(self, status: int, body: bytes, ctype: str, extra: Optional[dict] = None) -> None:
        self.send_response(status)
        for k, v in _HEADERS.items():
            self.send_header(k, v)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, data: Any, status: int = 200, extra: Optional[dict] = None) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", extra)

    def _origin(self) -> str:
        """The address this request came to, as the start of a link: ``https://name`` or ``http://name:8080``."""
        host = (self.headers.get("Host") or "").strip()
        if not _HOST_RE.match(host):
            return ""
        return ("http://" if _local_host(host) else "https://") + host

    def _send_page(self, status: int, body: bytes, ctype: str) -> None:
        """A response under /p/: sandboxed, readable from the page's own origin, never with the chat's headers."""
        self.send_response(status)
        for k, v in _PAGE_HEADERS.items():
            self.send_header(k, v)
        self.send_header("Content-Security-Policy", _PAGE_POLICY.replace("ORIGIN", self._origin() or "'self'"))
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _page_json(self, data: Any, status: int = 200) -> None:
        self._send_page(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _body(self, limit: int = MAX_BODY) -> dict:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise _Problem(400, "Bad request.")
        if n > limit:
            self.close_connection = True
            raise _Problem(413, "That is too long to send.")
        raw = self.rfile.read(n) if n else b""
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise _Problem(400, "Bad request.")
        if not isinstance(data, dict):
            raise _Problem(400, "Bad request.")
        return data

    def _token(self) -> str:
        jar = cookies.SimpleCookie()
        try:
            jar.load(self.headers.get("Cookie") or "")
        except cookies.CookieError:
            return ""
        m = jar.get(COOKIE)
        return m.value if m is not None else ""

    def _cookie(self, token: str, *, days: int) -> str:
        secure = "" if _local_host(self.headers.get("Host") or "") else "; Secure"
        age = days * 86400
        return f"{COOKIE}={token}; Path=/; Max-Age={age}; HttpOnly; SameSite=Strict{secure}"

    def _user(self) -> dict:
        user = self.store.login_user(self._token())
        if user is None:
            raise _Problem(401, "Please log in.")
        return user

    # --- requests ---------------------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self._handle("PUT")

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle("DELETE")

    def do_OPTIONS(self) -> None:  # noqa: N802
        # Only pages ask first (their origin is their own); the chat's calls are never allowed from elsewhere.
        if urlsplit(self.path).path.startswith("/p/"):
            self._send_page(204, b"", "text/plain")
        else:
            self._json({"error": "Not allowed."}, 403)

    def _handle(self, method: str) -> None:
        url = urlsplit(self.path)
        path = url.path
        try:
            if method == "GET" and path in _STATIC:
                name, ctype = _STATIC[path]
                with open(os.path.join(STATIC_DIR, name), "rb") as f:
                    self._send(200, f.read(), ctype)
                return
            if path == "/p" or path.startswith("/p/"):
                try:
                    self._page(method, path[3:], parse_qs(url.query))
                except (_Problem, StoreError) as e:
                    status = e.status if isinstance(e, _Problem) else 400
                    words = getattr(e, "text", None) or str(e)
                    if status == 404 and method == "GET" and "/_" not in path:
                        self._send_page(404, words.encode("utf-8"), "text/plain; charset=utf-8")  # read by a person
                    else:
                        self._page_json({"error": words}, status)
                return
            if not path.startswith("/api/"):
                raise _Problem(404, "Not found.")
            if method != "GET" and self.headers.get("X-Agent") != "1":
                raise _Problem(403, "Not allowed.")
            self._api(method, path[len("/api/") :].strip("/").split("/"), parse_qs(url.query))
        except _Problem as e:
            self._json({"error": e.text}, e.status)
        except StoreError as e:
            self._json({"error": str(e)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as e:  # noqa: BLE001
            self.hub.log(f"{method} {path}: {type(e).__name__}: {e}")
            try:
                self._json({"error": "Something went wrong on the server."}, 500)
            except Exception:
                self.close_connection = True

    def _api(self, method: str, parts: list, query: dict) -> None:
        store, hub = self.store, self.hub
        head = parts[0] if parts else ""

        if head == "login" and method == "POST":
            body = self._body()
            name = str(body.get("name") or "").strip().lower()
            wait = store.locked_for(name)
            if wait:
                raise _Problem(429, f"Too many wrong passwords. Try again in {wait // 60 + 1} minute(s).")
            user = store.check_login(name, str(body.get("password") or ""))
            if user is None:
                time.sleep(0.5)
                raise _Problem(401, "The name or password is not right.")
            token = store.new_login(user["name"])
            hub.log(f"login: {user['name']}")
            self._json(self._me(user), extra={"Set-Cookie": self._cookie(token, days=LOGIN_DAYS)})
            return

        user = self._user()
        name = user["name"]

        if head == "logout" and method == "POST":
            store.end_login(self._token())
            self._json({"ok": True}, extra={"Set-Cookie": self._cookie("", days=0)})
        elif head == "me" and method == "GET":
            self._json(self._me(user))
        elif head == "password" and method == "POST":
            body = self._body()
            if store.check_login(name, str(body.get("old") or "")) is None:
                raise _Problem(403, "The current password is not right.")
            store.set_user(name, str(body.get("new") or ""))
            token = store.new_login(name)
            self._json({"ok": True}, extra={"Set-Cookie": self._cookie(token, days=LOGIN_DAYS)})
        elif head == "memory" and method == "GET":
            try:
                with open(store.memory_path(name), "r", encoding="utf-8") as f:
                    text = f.read()
            except OSError:
                text = ""
            self._json({"text": text})
        elif head == "memory" and method == "PUT":
            text = str(self._body().get("text") or "")
            with open(store.memory_path(name), "w", encoding="utf-8") as f:
                f.write(text if not text or text.endswith("\n") else text + "\n")
            self._json({"ok": True})
        elif head == "chats" and len(parts) == 1 and method == "GET":
            self._json({"chats": [self._listed(name, m) for m in store.chats(name)]})
        elif head == "chats" and len(parts) == 1 and method == "POST":
            body = self._body(MAX_SEND_BODY)
            pictures = self._pictures(body)
            text = self._text(body, empty_ok=bool(pictures))
            meta = store.new_chat(name, title=" ".join(text.split())[:48] or "A picture")
            images = [store.save_image(name, meta["id"], data) for data in pictures]
            hub.open(user, meta["id"]).send(text, images, self._origin())
            self._json({"chat": self._listed(name, meta)})
        elif head == "pages" and len(parts) == 1 and method == "GET":
            self._json({"pages": [self._page_listed(p) for p in hub.pages.list(name)]})
        elif head == "pages" and len(parts) == 2 and method == "DELETE":
            page = hub.pages.find(parts[1])
            mine = page is not None and (page["user"] == name or user.get("role") == OWNER)
            if not mine or not hub.pages.delete(page["user"], page["slug"]):
                raise _Problem(404, "No such page.")
            self._json({"ok": True})
        elif head == "everyone" and method == "GET":
            if user.get("role") != OWNER:
                raise _Problem(403, "Not allowed.")
            people = []
            for other, rec in sorted(store.users().items()):
                people.append(
                    {
                        "name": other,
                        "owner": rec.get("role") == OWNER,
                        "chats": len(store.chats(other)),
                        "today": store.usage_today(other),
                        "pages": [self._page_listed(p) for p in hub.pages.list(other)],
                    }
                )
            self._json({"people": people, "asks_per_hour": hub.pages.asks_per_hour})
        elif head == "chats" and len(parts) >= 2:
            self._chat(method, user, parts[1], parts[2] if len(parts) > 2 else "", query, parts[3] if len(parts) > 3 else "")
        else:
            raise _Problem(404, "Not found.")

    def _me(self, user: dict) -> dict:
        return {"name": user["name"], "owner": user.get("role") == OWNER, "model": self.hub.model_name()}

    def _listed(self, name: str, meta: dict) -> dict:
        live = self.hub.live(name, meta["id"])
        return {
            "id": meta["id"],
            "title": meta.get("title") or "New chat",
            "updated": meta.get("updated") or 0,
            "busy": bool(live and live.busy),
        }

    @staticmethod
    def _page_listed(page: dict) -> dict:
        return {
            "slug": page["slug"],
            "title": page.get("title") or page["slug"],
            "url": f"/p/{page['slug']}/",
            "updated": page.get("updated") or 0,
            "asks_this_hour": page.get("asks_this_hour") or 0,
        }

    @staticmethod
    def _pictures(body: dict) -> list:
        """The pictures sent with a message, as bytes: each arrives as a ``data:`` URL or base64 text."""
        raw = body.get("images")
        if not raw:
            return []
        if not isinstance(raw, list) or len(raw) > MAX_IMAGES:
            raise _Problem(400, f"At most {MAX_IMAGES} pictures can be sent with one message.")
        out = []
        for item in raw:
            text = str(item or "")
            if text.startswith("data:"):
                text = text.split(",", 1)[-1]
            try:
                out.append(base64.b64decode(text, validate=True))
            except (binascii.Error, ValueError):
                raise _Problem(400, "A picture did not arrive whole.")
        return out

    @staticmethod
    def _text(body: dict, *, empty_ok: bool = False) -> str:
        text = str(body.get("text") or "").strip()
        if not text and not empty_ok:
            raise _Problem(400, "There is nothing to send.")
        if len(text) > MAX_MESSAGE_CHARS:
            raise _Problem(413, "That message is too long.")
        return text

    def _chat(self, method: str, user: dict, chat_id: str, what: str, query: dict, extra: str = "") -> None:
        store, hub = self.store, self.hub
        name = user["name"]
        meta = store.chat_meta(name, chat_id)
        if meta is None:
            raise _Problem(404, "No such chat.")
        live = hub.live(name, chat_id)
        if what == "" and method == "GET":
            self._json(
                {
                    "chat": self._listed(name, meta),
                    "messages": store.read_log(name, chat_id),
                    "busy": bool(live and live.busy),
                    "turn": live.turn if live else 0,
                }
            )
        elif what == "" and method == "DELETE":
            if live and live.busy:
                raise _Problem(409, "Stop it first.")
            hub.forget(name, chat_id)
            store.delete_chat(name, chat_id)
            self._json({"ok": True})
        elif what == "title" and method == "POST":
            title = " ".join(str(self._body().get("title") or "").split())[:80]
            if not title:
                raise _Problem(400, "A title cannot be empty.")
            meta.update(title=title, titled=True)
            store.save_meta(name, meta)
            self._json({"chat": self._listed(name, meta)})
        elif what == "send" and method == "POST":
            body = self._body(MAX_SEND_BODY)
            pictures = self._pictures(body)
            text = self._text(body, empty_ok=bool(pictures))
            if pictures and live and live.busy:
                raise _Problem(409, "A picture cannot be added while a reply is being written. Send it afterwards.")
            images = [store.save_image(name, chat_id, data) for data in pictures]
            how = hub.open(user, chat_id).send(text, images, self._origin())
            self._json({"how": how})
        elif what == "images" and method == "GET" and extra:
            path = store.image_path(name, chat_id, extra)
            if path is None:
                raise _Problem(404, "Not found.")
            with open(path, "rb") as f:
                self._send(
                    200,
                    f.read(),
                    "image/png" if path.endswith(".png") else "image/jpeg",
                    {"Cache-Control": "private, max-age=86400"},
                )
        elif what == "stop" and method == "POST":
            self._json({"stopped": bool(live and live.stop())})
        elif what == "events" and method == "GET":
            self._events(live, query)
        else:
            raise _Problem(404, "Not found.")

    # --- published pages --------------------------------------------------------------------

    def _page(self, method: str, rest: str, query: dict) -> None:
        """Everything under /p/. No login is looked at: the address is what lets someone in."""
        hub = self.hub
        rest = rest.lstrip("/")
        if method == "GET" and rest == "agent.js":
            with open(os.path.join(STATIC_DIR, "agent.js"), "rb") as f:
                self._send_page(200, f.read(), "text/javascript; charset=utf-8")
            return
        slug, slash, inner = rest.partition("/")
        page = hub.pages.find(slug)
        if page is None:
            raise _Problem(404, "There is no page here. It may have been deleted.")
        if not slash:
            if method != "GET":
                raise _Problem(404, "Not found.")
            self.send_response(301)
            self.send_header("Location", f"/p/{slug}/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        inner = unquote(inner)
        if inner == "_ask" and method == "POST":
            body = self._body()
            job = hub.ask(page, str(body.get("prompt") or ""), web=body.get("web") is not False)
            self._page_json({"id": job})
        elif inner.startswith("_ask/") and method == "GET":
            got = hub.ask_result(slug, inner[len("_ask/") :], wait=20.0)
            if got is None:
                raise _Problem(404, "No such question.")
            self._page_json(got)
        elif inner.startswith("_data/") and method == "GET":
            self._page_json({"value": hub.pages.data_get(page, inner[len("_data/") :])})
        elif inner.startswith("_data/") and method == "PUT":
            hub.pages.data_set(page, inner[len("_data/") :], self._body().get("value"))
            self._page_json({"ok": True})
        elif method == "GET" and not inner.startswith("_"):
            found = hub.pages.file(page, inner)
            if found is None:
                raise _Problem(404, "Not found.")
            with open(found[0], "rb") as f:
                self._send_page(200, f.read(), found[1])
        else:
            raise _Problem(404, "Not found.")

    def _events(self, live: Any, query: dict) -> None:
        """What is happening in the request being worked on, as a server-sent event stream."""

        def num(key: str) -> int:
            try:
                return max(0, int((query.get(key) or ["0"])[0]))
            except ValueError:
                return 0

        turn, after = num("turn"), num("after")
        self.send_response(200)
        for k, v in _HEADERS.items():
            self.send_header(k, v)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def write(obj: Optional[dict]) -> None:
            data = b": keep\n\n" if obj is None else f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(data)
            self.wfile.flush()

        if live is None:
            write({"t": "reload"})
            return
        deadline = time.time() + 3600
        while time.time() < deadline:
            events, n = live.events_after(turn, after, 15.0)
            if events is None:
                write({"t": "reload"})
                return
            if not events:
                write(None)
                continue
            for i, ev in enumerate(events):
                write(dict(ev, i=after + i + 1))
            after = n
            if events[-1].get("t") == "done":
                return


class _Server(ThreadingHTTPServer):
    def handle_error(self, request: Any, client_address: Any) -> None:
        # A browser that closes a connection it was keeping open is not an error worth a traceback.
        import socket
        import sys

        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError, socket.timeout)):
            super().handle_error(request, client_address)


def make_server(store: Store, hub: Hub, host: str = "127.0.0.1", port: int = 8080) -> Tuple[ThreadingHTTPServer, type]:
    handler = type("AgentHttpHandler", (Handler,), {"store": store, "hub": hub})
    server = _Server((host, port), handler)
    hub.local_port = server.server_address[1]
    server.daemon_threads = True
    return server, handler
