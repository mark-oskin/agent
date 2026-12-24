"""The chats that are open in ``agent_http``: one agent session each, run on its own thread.

A chat's session is built when the person first sends something in it. While the model works,
what happens is kept as a list of small events that the page reads as a stream; the same
events, folded into ``parts``, are what is written to the chat's log when the request ends.
"""

from __future__ import annotations

import base64
import ctypes
import os
import re
import secrets
import shlex
import threading
import time
import traceback
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Tuple

from agentlib.webapp.pages import Pages
from agentlib.webapp.store import OWNER, Store, StoreError

# What a member's session may use: the web, files in their own folder, their memory, pages
# they publish, and a browser with no window that reaches public addresses only.
MEMBER_TOOLS = (
    "search_web",
    "fetch_page",
    "read_file",
    "write_file",
    "edit_file",
    "replace_text",
    "grep",
    "find_files",
    "list_directory",
    "task_list",
    "memory_write",
    "history_search",
    "history_read",
    "publish_page",
    "browser_open",
    "browser_click",
    "browser_fill",
    "browser_select",
    "browser_view",
    "browser_read",
    "browser_press",
    "browser_back",
    "browser_close",
)
_MEMBER_CORE = MEMBER_TOOLS[:10]
# What a question from inside a published page may use, and how long and how large it may be.
ASK_TOOLS = ("search_web", "fetch_page")
ASK_SECONDS = 240
ASK_PROMPT_CHARS = 8000
ASK_REPLY_CHARS = 20000
ASK_WAITING = 6  # questions from pages that may be waiting or running at once
ASK_KEPT_SECONDS = 600  # an answer nobody collected is dropped after this

MADE_EVERY_SECONDS = 2.0  # how often the page is told how much the model has produced
MEMORY_IDLE_SECONDS = 300  # a quiet chat is looked through for facts to remember after this
FORGET_IDLE_SECONDS = 3600  # and its session is dropped after this (the chat stays on disk)

_TITLE_PROMPT = (
    "Write a title of at most six words for a conversation that starts as below. "
    "Reply with the title only: no quotes, no full stop.\n\nUser: {user}\n\nAssistant: {answer}\n"
)


def _quiet(_ev: dict) -> None:
    return None


def host_line(session: Any, line: str) -> dict:
    """Run a slash command for the server itself, on a session whose user may not run them."""
    with session._line_lock:
        was = session.plain_lines_only
        session.plain_lines_only = False
        try:
            return session.execute_line(line, emit=_quiet)
        finally:
            session.plain_lines_only = was


def _interrupt(thread: Optional[threading.Thread]) -> bool:
    """Raise KeyboardInterrupt inside ``thread``: how a request is stopped."""
    if thread is None or thread.ident is None or not thread.is_alive():
        return False
    n = ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(thread.ident), ctypes.py_object(KeyboardInterrupt))
    if n > 1:
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(thread.ident), None)
    return n == 1


_STATUS = (
    (re.compile(r"Tool: search_web .*?query='(.*?)'(?: \w+=|$)"), "Searching the web for “{0}”"),
    (re.compile(r"Tool: fetch_page urls?=\[?'([^']*)'"), "Reading {0}"),
    (re.compile(r"Tool: read_file path='([^']*)'"), "Reading {0}"),
    (re.compile(r"Tool: write_file path='([^']*)'"), "Writing {0}"),
    (re.compile(r"Tool: (?:edit_file|replace_text) path='([^']*)'"), "Changing {0}"),
    (re.compile(r"Tool: list_directory"), "Looking at the files"),
    (re.compile(r"Tool: (?:grep|find_files)"), "Searching the files"),
    (re.compile(r"Tool: memory_write"), "Remembering that"),
    (re.compile(r"Tool: task_list"), "Planning the steps"),
    (re.compile(r"Tool: publish_page"), "Publishing the page"),
    (re.compile(r"Tool: browser_open url='([^']*)'"), "Opening {0}"),
    (re.compile(r"Tool: browser_(?:view|read)"), "Looking at the page"),
    (re.compile(r"Tool: browser_(?:click|fill|select|press|back)"), "Trying the page"),
    (re.compile(r"Tool: browser_close"), "Closing the page"),
)


def friendly_status(text: str) -> str:
    """A tool's progress line in words for someone who does not know the tools."""
    t = (text or "").strip()
    i = t.find("Tool: ")
    if i < 0:
        return t
    for pat, words in _STATUS:
        m = pat.search(t[i:])
        if m:
            return words.format(*m.groups())
    return t[i + len("Tool: ") :]


def reduce_parts(parts: List[dict], ev: dict) -> None:
    """Fold one event into ``parts``, the reply as it is shown. The page does the same in JavaScript."""
    t = ev.get("t")
    last = parts[-1] if parts else None
    if t == "ans":
        if ev.get("new") or not (last and last.get("k") == "text" and last.get("open")):
            parts.append({"k": "text", "text": ev.get("text", ""), "open": True})
        else:
            last["text"] += ev.get("text", "")
    elif t == "ans_set":
        if last and last.get("k") == "text" and last.get("open"):
            last["text"] = ev.get("text", "")
        else:
            parts.append({"k": "text", "text": ev.get("text", ""), "open": True})
    elif t == "commit":
        if last and last.get("k") == "text":
            last.pop("open", None)
    elif t == "reset":
        if last and last.get("k") == "text" and last.get("open"):
            parts.pop()
    elif t == "out":
        if last and last.get("k") == "out":
            last["text"] += ev.get("text", "")
        else:
            parts.append({"k": "out", "text": ev.get("text", "")})
    elif t in ("status", "note", "error"):
        if last and last.get("k") == "text":
            last.pop("open", None)
        parts.append({"k": t, "text": ev.get("text", "")})
    elif t == "page":
        if last and last.get("k") == "text":
            last.pop("open", None)
        parts[:] = [p for p in parts if not (p.get("k") == "page" and p.get("slug") == ev.get("slug"))]
        parts.append({"k": "page", "text": ev.get("text", ""), "slug": ev.get("slug", ""), "url": ev.get("url", "")})


def finished_parts(parts: List[dict]) -> List[dict]:
    out = []
    for p in parts:
        q = {k: v for k, v in p.items() if k != "open"}
        if str(q.get("text") or "").strip():
            out.append(q)
    return out


class LiveChat:
    """One chat with a session behind it."""

    def __init__(self, hub: "Hub", user: str, chat_id: str, session: Any, *, owner: bool):
        self.hub = hub
        self.user = user
        self.chat_id = chat_id
        self.session = session
        self.owner = owner
        self.cond = threading.Condition()
        self.busy = False
        self.turn = 0
        self.events: List[dict] = []
        self.parts: List[dict] = []
        self.thread: Optional[threading.Thread] = None
        self.last_used = time.time()
        self.unsaved_memory = False
        self._thinking = False
        self._made = [0, 0, 0.0]  # tokens of finished model calls, of the one running, when last told
        self._can_stop = False  # True only while the request can be interrupted safely
        self.origin = ""  # the address the person's browser reached us at, for links given to them

    # --- what the page asks for -----------------------------------------------------------

    def send(self, text: str, images: Optional[List[str]] = None, origin: str = "") -> str:
        """Start a request, or, while one is being worked on, add ``text`` to it as a note.

        ``images`` are names of pictures already saved in this chat (``Store.save_image``).
        """
        with self.cond:
            self.last_used = time.time()
            self.origin = origin or self.origin
            if self.busy:
                if images:
                    raise StoreError("A picture cannot be added while a reply is being written. Send it afterwards.")
                self.session.steer(text)
                self._push({"t": "queued", "text": text})
                return "note"
            self._begin()
            self.thread = threading.Thread(
                target=self._work, args=(text, list(images or [])), name="agent-http-turn", daemon=True
            )
            self.thread.start()
            return "started"

    def stop(self) -> bool:
        with self.cond:
            if not self.busy or not self._can_stop:
                return False
            self._can_stop = False
            return _interrupt(self.thread)

    def events_after(self, turn: int, after: int, timeout: float) -> Tuple[Optional[List[dict]], int]:
        """Events of ``turn`` past index ``after``, waiting up to ``timeout`` for one.

        ``(None, n)``: that turn is over and another has begun; the page should load the chat again.
        """
        with self.cond:
            if turn != self.turn:
                return None, 0
            if len(self.events) <= after:
                self.cond.wait(timeout)
            if turn != self.turn:
                return None, 0
            return list(self.events[after:]), len(self.events)

    # --- running a request ----------------------------------------------------------------

    def _begin(self) -> None:
        self.busy = True
        self.turn += 1
        self.events = []
        self.parts = []
        self._thinking = False
        self._made = [0, 0, 0.0]
        self._can_stop = False

    def _push(self, ev: dict) -> None:
        with self.cond:
            self.events.append(ev)
            reduce_parts(self.parts, ev)
            self.cond.notify_all()

    def _open_text(self) -> Optional[str]:
        last = self.parts[-1] if self.parts else None
        return last["text"] if last and last.get("k") == "text" and last.get("open") else None

    def _answer(self, text: str, *, final: bool = False) -> None:
        cur = self._open_text()
        if final:
            shown = [p["text"].strip() for p in self.parts if p.get("k") == "text"]
            if text.strip() and text.strip() not in shown[-1:]:
                self._push({"t": "commit"})
                self._push({"t": "ans", "text": text, "new": True})
            self._push({"t": "commit"})
            return
        if cur is None:
            self._push({"t": "ans", "text": text, "new": True})
        elif text.startswith(cur):
            if len(text) > len(cur):
                self._push({"t": "ans", "text": text[len(cur) :]})
        else:
            self._push({"t": "ans_set", "text": text})

    def _on_emit(self, ev: dict) -> None:
        t = ev.get("type") or "output"
        text = ev.get("text")
        text = "" if text is None else str(text)
        if t == "thinking":
            if not self._thinking:
                self._thinking = True
                self._push({"t": "think"})
        elif t == "thinking_done":
            self._thinking = False
            self._push({"t": "think_done"})
        elif t == "answer" and ev.get("partial"):
            self._answer(text)
        elif t in ("answer", "final_answer"):
            self._answer(text, final=True)
        elif t == "answer_commit":
            self._push({"t": "commit"})
        elif t == "answer_reset":
            self._push({"t": "reset"})
        elif t == "progress":
            if text.strip():
                self._push({"t": "status", "text": friendly_status(text)})
        elif t in ("warning", "error"):
            if text.strip():
                self._push({"t": "error" if t == "error" else "status", "text": text.strip()})
        elif t == "steer":
            self._push({"t": "note", "text": text})
        elif t == "gen_rate" and isinstance(ev.get("tokens"), int):
            # How much the model has produced in this request, for the page's "working" line.
            done, now, told = self._made
            n = ev["tokens"]
            if n < now:  # a new call to the model: its count starts again
                done += now
            self._made = [done, n, told]
            if time.time() - told >= MADE_EVERY_SECONDS:
                self._made[2] = time.time()
                self._push({"t": "made", "n": done + n})
        elif t == "output" or (t == "stderr" and self.owner):
            self._push({"t": "out", "text": text + str(ev.get("end", "\n"))})

    def publish(self, folder: str, title: str) -> str:
        """The ``publish_page`` tool, for this chat's person: the text the model is given back."""
        hub = self.hub
        try:
            page = hub.pages.publish(self.user, hub.store.files_dir(self.user), folder, title)
        except StoreError as e:
            return f"publish_page error: {e}"
        except OSError as e:
            return f"publish_page error: could not copy the page: {e}"
        url = f"/p/{page['slug']}/"
        self._push({"t": "page", "text": page["title"], "slug": page["slug"], "url": url})
        out = (
            f"Published. The page is at {self.origin}{url}\n"
            "Give the user that link. Anyone who has the link can open the page. After changing the "
            "files, call publish_page again with the same folder: the link stays the same."
        )
        if hub.local_port and "browser" in self.session.enabled_toolsets:
            out += (
                f"\nTo check the page yourself before telling the user, open http://127.0.0.1:{hub.local_port}{url} "
                "with browser_open and try it. That address is for you only: never give it to the user."
            )
        if page.get("left_out"):
            out += "\nNot copied, because pages cannot hold files of that kind: " + ", ".join(page["left_out"][:10])
        return out

    def _work(self, text: str, images: List[str]) -> None:
        try:
            while text or images:
                text = self._one(text, images)
                images = []
        finally:
            with self.cond:
                self._can_stop = False
                if self.busy:  # only when a request ended in a way nothing below expected
                    self.busy = False
                    self.events.append({"t": "done"})
                self.cond.notify_all()

    def _with_images(self, text: str, images: List[str]) -> str:
        """Hand the pictures to the session for its next request; the text the model is sent."""
        store = self.hub.store
        seen = []
        for name in images:
            path = store.image_path(self.user, self.chat_id, name)
            if path:
                with open(path, "rb") as f:
                    seen.append(base64.b64encode(f.read()).decode("ascii"))
        where = ", ".join(f"uploads/{n}" for n in images)
        if seen and self.hub.sees_images(self.session):
            self.session.next_request_images = seen
            note = f"[The user sent {len(seen)} picture(s) with this message. You can see them. Saved as: {where}]"
        else:
            self._push({"t": "status", "text": "The model in use cannot see pictures; the picture was saved to your files."})
            note = f"[The user sent picture(s), which you cannot see. Saved as: {where}]"
        return f"{text}\n\n{note}" if text else note

    def _one(self, text: str, images: List[str]) -> str:
        """Run one request. Returns notes that came too late for it, to be asked next."""
        hub, store = self.hub, self.hub.store
        cancelled = False
        got_model = False
        try:
            try:
                entry: Dict[str, Any] = {"role": "user", "text": text, "ts": time.time()}
                if images:
                    entry["images"] = images
                store.append_log(self.user, self.chat_id, entry)
                store.count(self.user, "requests")
                self._push({"t": "user", "text": text})
                self._can_stop = True
                if not hub.model_slot.acquire(blocking=False):
                    self._push({"t": "wait"})
                    hub.chats_waiting += 1
                    try:
                        while not hub.model_slot.acquire(timeout=0.2):
                            pass
                    finally:
                        hub.chats_waiting -= 1
                    self._push({"t": "go"})
                got_model = True
                asked = self._with_images(text, images) if images else text
                res = self.session.execute_line(asked, emit=self._on_emit)
                with self.cond:
                    self._can_stop = False
                self._finish(text, res)
            except KeyboardInterrupt:
                cancelled = True
                self._can_stop = False
                self.session.take_steer_notes()
                self._push({"t": "status", "text": "Stopped."})
            except BaseException as e:  # noqa: BLE001 - a failed request must not take the chat with it
                self._can_stop = False
                hub.log(f"{self.user}/{self.chat_id}: {traceback.format_exc()}")
                self._push({"t": "error", "text": f"Something went wrong: {type(e).__name__}: {e}"})
            self._record(cancelled)
            more = "" if cancelled else "\n\n".join(self.session.take_steer_notes())
        finally:
            if got_model:
                hub.model_slot.release()
        with self.cond:
            self.last_used = time.time()
            self._push({"t": "done"})
            if more:
                self._begin()
            else:
                self.busy = False
                self.cond.notify_all()
        return more

    def _finish(self, text: str, res: dict) -> None:
        """Show what ``execute_line`` returned that the events did not already show."""
        if res.get("type") == "command":
            out = str(res.get("output") or "")
            if out.strip():
                self._push({"t": "out", "text": out if out.endswith("\n") else out + "\n"})
            return
        if res.get("type") != "turn":
            return
        ans = res.get("answer")
        if isinstance(ans, str) and ans.strip():
            self._answer(ans, final=True)
        self.unsaved_memory = True
        meta = self.hub.store.chat_meta(self.user, self.chat_id)
        if meta and not meta.get("titled") and isinstance(ans, str) and ans.strip():
            title = self.hub.make_title(self.session, text, ans)
            if title:
                meta.update(title=title, titled=True)
                self.hub.store.save_meta(self.user, meta)
                self._push({"t": "title", "title": title})

    def _record(self, cancelled: bool) -> None:
        store = self.hub.store
        with self.cond:
            parts = finished_parts(self.parts)
        entry: Dict[str, Any] = {"role": "assistant", "parts": parts, "ts": time.time()}
        if cancelled:
            entry["stopped"] = True
        try:
            store.append_log(self.user, self.chat_id, entry)
            meta = store.chat_meta(self.user, self.chat_id)
            if meta:
                meta["updated"] = time.time()
                store.save_meta(self.user, meta)
            self.hub.save_context(self.session, store.context_path(self.user, self.chat_id))
        except OSError as e:
            self.hub.log(f"{self.user}/{self.chat_id}: could not save: {e}")


class Hub:
    """Every open chat, the queue for the model, and how sessions are built."""

    def __init__(
        self,
        store: Store,
        *,
        model: str = "",
        parallel: int = 1,
        build_session: Optional[Callable[[], Any]] = None,
        log: Callable[[str], None] = lambda text: print(text, flush=True),
        page_asks_per_hour: Optional[int] = None,
    ):
        self.store = store
        self.pages = Pages(store) if page_asks_per_hour is None else Pages(store, asks_per_hour=page_asks_per_hour)
        self.chats_waiting = 0  # chats waiting for the model: questions from pages let them go first
        self._asks: Dict[str, dict] = {}
        self.local_port = 0  # the port the server listens on, once it does (``make_server`` sets it)
        self._vision: Optional[bool] = None
        self.model = (model or "").strip()
        self.model_slot = threading.Semaphore(max(1, int(parallel)))
        self.log = log
        self._build_session = build_session
        self._app: Any = None
        self._lock = threading.RLock()
        self._live: Dict[Tuple[str, str], LiveChat] = {}
        self._stop = threading.Event()
        self._model_seen = ""

    # --- sessions ---------------------------------------------------------------------------

    def _new_session(self) -> Any:
        if self._build_session is not None:
            return self._build_session()
        from agentlib import build_embedded_session

        app, session = build_embedded_session(app=self._app)
        if self._app is None:
            self._app = app
            # Each chat is saved in its own directory; the REPL's autosave is not for us.
            app.settings.set(("agent", "auto_save"), False)
        return session

    def model_name(self) -> str:
        """The model chats are answered by, once known (the first session built tells us)."""
        return self.model or self._model_seen

    def _prepare(self, session: Any, user: dict, chat_id: str) -> None:
        """Make a new session this person's: model, directory, limits, earlier messages, memory."""
        from agentlib.session import AgentSession
        from agentlib.sink import emit_sink_scope

        name = user["name"]
        owner = user.get("role") == OWNER
        self._unattended(session)
        prof = getattr(session, "primary_profile", None)
        self._model_seen = str(getattr(prof, "model", "") or "") or self._model_seen
        files = self.store.files_dir(name)
        os.makedirs(files, exist_ok=True)
        if owner:
            session.session_cwd = files
            session._rebind_session_fs_tools()
            # Other agents need the panes of agent_tui; the owner's settings may have switched them on.
            session.enabled_toolsets.discard("agents")
        else:
            self._limit(session, files, _MEMBER_CORE, MEMBER_TOOLS)
        ctx = self.store.context_path(name, chat_id)
        if os.path.isfile(ctx):
            with emit_sink_scope(_quiet):
                session._context_load_path(ctx)
        # The bundled extension by its full path: a name would be looked for in the person's folder first.
        ext = AgentSession._shipped_extensions_dir() / "memory.py"
        if ext.is_file():
            mem = self.store.memory_path(name)
            if not os.path.exists(mem):
                open(mem, "a", encoding="utf-8").close()
            host_line(session, f"/load {shlex.quote(str(ext))}")
            host_line(session, f"/memory start {shlex.quote(mem)}")
        from agentlib.tools.plugins import PLUGIN_TOOLSETS

        if "pages" in PLUGIN_TOOLSETS:
            session.enabled_toolsets.add("pages")
        if not owner:
            # A browser of this chat's own, without a window, for checking pages it builds and
            # for sites that need one. ``tools/web.py`` keeps a confined session's browser to
            # public addresses, and to the pages this server hosts.
            session.browser_space = {"key": f"{name}/{chat_id}", "local_pages_port": self.local_port}
            if "browser" in PLUGIN_TOOLSETS:
                session.enabled_toolsets.add("browser")
            session.settings_locked = True
            session.plain_lines_only = True

    @staticmethod
    def _limit(session: Any, root: str, core: Tuple[str, ...], allowed: Tuple[str, ...]) -> None:
        """Leave ``session`` only the ``core`` tools, inside ``root``; ``allowed`` adds the tools
        of toolsets that may be switched on later."""
        from agentlib import confine

        known = session._registry.all_known_tools()
        session.enabled_tools = set(confine.tools_for(known, core))
        session.enabled_toolsets = set()
        session.mcp_tools_opt_out = True
        session.second_opinion_on = False
        session.skills_map = {}
        session.session_skill = ""
        confine.confine(session, root, confine.tools_for(known, allowed))

    def _unattended(self, session: Any) -> None:
        """The model the server was started with, and no stopping to ask on the server's terminal."""
        if self.model and getattr(session, "primary_profile", None) is not None:
            session.primary_profile = replace(session.primary_profile, model=self.model)
        session._conversation_turn_deps = replace(
            session._conversation_turn_deps, tool_recovery_may_run=lambda _interactive: False
        )

    def sees_images(self, session: Any) -> bool:
        """False only when the server says the model takes text alone (oMLX tells us; others do not)."""
        if self._vision is None:
            self._vision = True
            try:
                from agentlib.llm import openai_compat

                prof = session.primary_profile
                if getattr(prof, "backend", "") == "hosted" and openai_compat.is_local_omlx(prof.base_url):
                    for m in openai_compat.list_models(prof.base_url, prof.api_key):
                        if m.get("id") == prof.model and m.get("model_type"):
                            self._vision = m["model_type"] != "llm"
            except Exception:  # noqa: BLE001 - not knowing is not a reason to refuse a picture
                pass
        return self._vision

    # --- questions from published pages ------------------------------------------------------

    def ask(self, page: dict, prompt: str, *, web: bool = True) -> str:
        """Start answering a question a published page asked. Returns an id for ``ask_result``.

        Each question is a conversation of its own: no files, no memory, no earlier messages;
        at most the web. Raises ``StoreError`` with the reason when it cannot be taken.
        """
        prompt = (prompt or "").strip()
        if not prompt:
            raise StoreError("There is no question.")
        if len(prompt) > ASK_PROMPT_CHARS:
            raise StoreError(f"That question is too long (at most {ASK_PROMPT_CHARS} characters).")
        with self._lock:
            if sum(1 for j in self._asks.values() if not j["done"].is_set()) >= ASK_WAITING:
                raise StoreError("The assistant is busy. Try again in a moment.")
            why = self.pages.take_ask(page)
            if why:
                raise StoreError(why)
            job_id = secrets.token_hex(8)
            job = {"slug": page["slug"], "done": threading.Event(), "text": "", "error": "", "made": time.time(), "live": False}
            self._asks[job_id] = job
        thread = threading.Thread(target=self._answer_ask, args=(job, prompt, web), name="agent-http-ask", daemon=True)
        job["thread"] = thread
        thread.start()
        return job_id

    def ask_result(self, slug: str, job_id: str, wait: float = 0.0) -> Optional[dict]:
        """``{"done": False}``, or the answer or error; None when there is no such question."""
        job = self._asks.get(job_id)
        if job is None or job["slug"] != slug:
            return None
        if not job["done"].wait(wait):
            return {"done": False}
        return {"done": True, "error": job["error"]} if job["error"] else {"done": True, "text": job["text"]}

    def _answer_ask(self, job: dict, prompt: str, web: bool) -> None:
        got_model = False
        timer: Optional[threading.Timer] = None
        try:
            try:
                while not (self.chats_waiting == 0 and self.model_slot.acquire(timeout=0.2)):
                    if self._stop.is_set() or time.time() - job["made"] > ASK_SECONDS:
                        raise TimeoutError
                    time.sleep(0.05)
                got_model = True
                session = self._new_session()
                self._unattended(session)
                scratch = os.path.join(self.store.root, "asks")
                tools = ASK_TOOLS if web else ()
                self._limit(session, scratch, tools, tools)
                session.settings_locked = True
                session.plain_lines_only = True

                def too_long() -> None:
                    with self._lock:
                        if job["live"]:
                            job["live"] = False
                            _interrupt(job.get("thread"))

                timer = threading.Timer(max(1.0, ASK_SECONDS - (time.time() - job["made"])), too_long)
                timer.daemon = True
                job["live"] = True
                timer.start()
                res = session.execute_line(prompt, emit=_quiet)
                with self._lock:
                    job["live"] = False
                job["text"] = str(res.get("answer") or "")[:ASK_REPLY_CHARS]
                if not job["text"].strip():
                    job["error"] = "The assistant gave no answer."
            except (KeyboardInterrupt, TimeoutError):
                job["live"] = False
                job["error"] = "That took too long."
            except BaseException as e:  # noqa: BLE001 - one page's question must not stop the server
                job["live"] = False
                self.log(f"ask from {job['slug']}: {traceback.format_exc()}")
                job["error"] = f"Something went wrong: {type(e).__name__}"
        except KeyboardInterrupt:  # the time limit, arriving just after the answer did
            pass
        finally:
            if timer is not None:
                timer.cancel()
            if got_model:
                self.model_slot.release()
            job["done"].set()
    def save_context(self, session: Any, path: str) -> None:
        tmp = f"{path}.tmp"
        session._save_context_bundle(tmp, session.messages, "", None, False)
        os.replace(tmp, path)

    def make_title(self, session: Any, user_text: str, answer: str) -> str:
        """A short title for a chat from its first exchange, asked of the model outside the chat."""
        try:
            msgs = [
                {"role": "system", "content": "You name conversations. Output the title only."},
                {"role": "user", "content": _TITLE_PROMPT.format(user=user_text[:1500], answer=answer[:1500])},
            ]
            deps = session._conversation_turn_deps
            prof = session.primary_profile
            if getattr(prof, "backend", "") == "hosted":
                raw = deps.call_hosted_chat_plain(msgs, prof)
            else:
                from agentlib.llm.profile import effective_ollama_model_from_profile

                raw = deps.call_ollama_plaintext(
                    msgs, effective_ollama_model_from_profile(prof, session.settings.get_str(("ollama", "model"), ""))
                )
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001 - a title is a nicety
            self.log(f"title: {type(e).__name__}: {e}")
            return ""
        lines = [ln.strip() for ln in str(raw or "").splitlines() if ln.strip()]
        title = lines[-1] if lines else ""
        title = re.sub(r"^(title\s*:\s*)", "", title, flags=re.I).strip(" \"'“”‘’*#`.")
        return title[:60]

    # --- chats ------------------------------------------------------------------------------

    def live(self, name: str, chat_id: str) -> Optional[LiveChat]:
        with self._lock:
            return self._live.get((name, chat_id))

    def open(self, user: dict, chat_id: str) -> LiveChat:
        """The chat with a session behind it, built now if this is the first use since the server started."""
        name = user["name"]
        with self._lock:
            chat = self._live.get((name, chat_id))
            if chat is None:
                session = self._new_session()
                self._prepare(session, user, chat_id)
                chat = LiveChat(self, name, chat_id, session, owner=user.get("role") == OWNER)
                session.page_host = chat.publish
                self._live[(name, chat_id)] = chat
            return chat

    def forget(self, name: str, chat_id: str) -> None:
        with self._lock:
            chat = self._live.pop((name, chat_id), None)
        if chat is not None:
            self._close(chat)

    def _close(self, chat: LiveChat) -> None:
        space = (getattr(chat.session, "browser_space", None) or {}).get("key")
        if space:
            try:
                import sys

                web = sys.modules.get("tools.web")
                if web is not None:
                    web.close_space(space)
            except Exception:
                pass
        shells = getattr(chat.session, "shells", None)
        try:
            if shells is not None:
                shells.close_all()
        except Exception:
            pass

    # --- upkeep -----------------------------------------------------------------------------

    def tidy(self, now: Optional[float] = None) -> None:
        """Look through quiet chats for facts to remember, and drop sessions nobody has used for long."""
        now = time.time() if now is None else now
        with self._lock:
            chats = list(self._live.items())
            for job_id in [k for k, j in self._asks.items() if j["done"].is_set() and now - j["made"] > ASK_KEPT_SECONDS]:
                del self._asks[job_id]
        for key, chat in chats:
            idle = now - chat.last_used
            if chat.busy:
                continue
            if chat.unsaved_memory and idle >= MEMORY_IDLE_SECONDS:
                if not self.model_slot.acquire(blocking=False):
                    continue
                try:
                    chat.unsaved_memory = False
                    host_line(chat.session, "/memory save")
                except Exception as e:  # noqa: BLE001
                    self.log(f"memory save for {key[0]}: {type(e).__name__}: {e}")
                finally:
                    self.model_slot.release()
            elif idle >= FORGET_IDLE_SECONDS:
                with self._lock:
                    if not chat.busy:
                        self._live.pop(key, None)
                        self._close(chat)

    def start_upkeep(self, every: float = 30.0) -> None:
        def loop() -> None:
            while not self._stop.wait(every):
                try:
                    self.tidy()
                except Exception as e:  # noqa: BLE001
                    self.log(f"upkeep: {type(e).__name__}: {e}")

        threading.Thread(target=loop, name="agent-http-upkeep", daemon=True).start()

    def shutdown(self) -> None:
        self._stop.set()
        with self._lock:
            chats = list(self._live.values())
        for chat in chats:
            chat.stop()
