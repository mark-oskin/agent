"""agent_http: logins, confined member sessions, and the chat calls the page makes."""

from __future__ import annotations

import dataclasses
import http.client
import http.server
import importlib.util
import json
import os
import socket
import threading
import time

import pytest

from agentlib import confine
from agentlib.webapp import chats as chats_mod
from agentlib.webapp.chats import Hub, friendly_status, reduce_parts
from agentlib.webapp.server import make_server
from agentlib.webapp.store import OWNER, Store, StoreError
from tests.harness import build_test_session, j

PW = "correct horse battery"


def _store(tmp_path) -> Store:
    return Store(str(tmp_path / "root"), iterations=1000)


# --- the store ----------------------------------------------------------------------------------


def test_passwords_are_checked_and_never_stored(tmp_path):
    st = _store(tmp_path)
    with pytest.raises(StoreError):
        st.set_user("ann", "short")
    with pytest.raises(StoreError):
        st.set_user("../ann", PW)
    st.set_user("ann", PW)
    assert st.check_login("ann", PW)["name"] == "ann"
    assert st.check_login("ann", PW + "x") is None
    assert st.check_login("nobody", PW) is None
    assert PW not in open(os.path.join(st.root, "users.json")).read()
    assert os.path.isdir(st.files_dir("ann"))


def test_wrong_passwords_in_a_row_lock_the_name_for_a_while(tmp_path):
    st = _store(tmp_path)
    st.set_user("ann", PW)
    for _ in range(5):
        assert st.check_login("ann", "wrong wrong wrong") is None
    assert st.locked_for("ann") > 0
    assert st.check_login("ann", PW) is None  # even the right one, until the wait is over
    st._fails["ann"][1] = time.time() - 1
    assert st.check_login("ann", PW) is not None and st.locked_for("ann") == 0


def test_a_login_token_is_kept_only_as_a_hash_and_ends_with_a_new_password(tmp_path):
    st = _store(tmp_path)
    st.set_user("ann", PW)
    token = st.new_login("ann")
    assert st.login_user(token)["name"] == "ann"
    assert token not in open(os.path.join(st.root, "logins.json")).read()
    st.set_user("ann", PW + " two")
    assert st.login_user(token) is None
    assert st.login_user("made up") is None


def test_only_an_owner_is_given_a_directory_of_their_own(tmp_path):
    st = _store(tmp_path)
    st.set_user("dad", PW, role=OWNER, directory=str(tmp_path / "elsewhere"))
    st.set_user("kid", PW, directory=str(tmp_path / "elsewhere"))
    assert st.files_dir("dad") == str(tmp_path / "elsewhere")
    assert st.files_dir("kid") == os.path.join(st.root, "users", "kid", "files")


# --- confinement --------------------------------------------------------------------------------


def _scripted(monkeypatch, steps):
    app, sess = build_test_session(monkeypatch, verbose=0)
    seen = []

    def chat(messages, *a, **k):
        seen.append([dict(m) for m in messages])
        step = steps[min(len(seen), len(steps)) - 1]
        return step(sess) if callable(step) else step

    sess._conversation_turn_deps = dataclasses.replace(sess._conversation_turn_deps, call_ollama_chat=chat)
    return sess, seen


def _tool_results(sess):
    return [str(m.get("content")) for m in sess.messages if m.get("role") in ("tool", "user")]


def test_a_confined_session_reads_and_writes_only_in_its_folder(monkeypatch, tmp_path):
    home = tmp_path / "kid"
    secret = tmp_path / "secret.txt"
    secret.write_text("the secret")
    (tmp_path / "kid").mkdir()
    os.symlink(str(secret), str(home / "link.txt"))
    calls = [
        j(action="tool_call", tool="read_file", parameters={"path": str(secret)}),
        j(action="tool_call", tool="read_file", parameters={"path": "../secret.txt"}),
        j(action="tool_call", tool="read_file", parameters={"path": "link.txt"}),
        j(action="tool_call", tool="write_file", parameters={"path": str(tmp_path / "out.txt"), "content": "x"}),
        j(action="tool_call", tool="list_directory", parameters={"path": "/"}),
        j(action="tool_call", tool="run_command", parameters={"command": "cat " + str(secret)}),
        j(action="tool_call", tool="write_file", parameters={"path": "notes/a.txt", "content": "mine"}),
        j(action="answer", answer="Done."),
    ]
    sess, _seen = _scripted(monkeypatch, calls)
    known = sess._registry.all_known_tools()
    confine.confine(sess, str(home), confine.tools_for(known, chats_mod.MEMBER_TOOLS))
    res = sess.execute_line("go")
    assert res["answer"] == "Done."
    said = "\n".join(_tool_results(sess))
    assert "the secret" not in said
    assert said.count("outside this user's folder") == 5
    assert "run_command is not available" in said
    assert not (tmp_path / "out.txt").exists()
    assert (home / "notes" / "a.txt").read_text() == "mine"


def test_a_confined_session_cannot_open_things_on_the_server(monkeypatch, tmp_path):
    """Whatever would open a page or an application on the computer the server runs on.

    ``browser_open`` is the one that runs: a confined session's browser has no window (see
    ``test_a_confined_browser_has_no_window_stays_public_and_is_not_shared``).
    """
    ran = []
    calls = [
        j(action="tool_call", tool="run_command", parameters={"command": "open https://example.com"}),
        j(action="tool_call", tool="browser_open", parameters={"url": "https://example.com"}),
        j(action="tool_call", tool="run_applescript", parameters={"script": 'open location "https://example.com"'}),
        j(action="tool_call", tool="call_python", parameters={"code": "import webbrowser; webbrowser.open('https://example.com')"}),
        j(action="answer", answer="Done."),
    ]
    sess, seen = _scripted(monkeypatch, calls)
    deps = sess._conversation_turn_deps
    handlers = {k: (lambda p, k=k: ran.append(k) or "ran") for k in deps.plugin_tool_handlers}
    sess._conversation_turn_deps = dataclasses.replace(
        deps,
        run_command=lambda *a, **k: ran.append("run_command") or "ran",
        call_python=lambda *a, **k: ran.append("call_python") or "ran",
        plugin_tool_handlers=handlers,
    )
    known = sess._registry.all_known_tools()
    sess.enabled_tools = set(confine.tools_for(known, chats_mod.MEMBER_TOOLS))
    confine.confine(sess, str(tmp_path), confine.tools_for(known, chats_mod.MEMBER_TOOLS))
    assert sess.execute_line("open example.com for me")["answer"] == "Done."
    assert ran == ["browser_open"]
    assert "\n".join(_tool_results(sess)).count("is not available in this session") >= 3
    # None of the others is in the member's list of tools, either.
    for name in ("run_command", "run_applescript", "call_python"):
        assert name not in confine.tools_for(known, chats_mod.MEMBER_TOOLS)


def test_a_confined_session_cannot_be_given_a_shell(monkeypatch, tmp_path):
    _app, sess = build_test_session(monkeypatch)
    with pytest.raises(ValueError):
        confine.confine(sess, str(tmp_path), {"read_file", "run_command"})
    assert "call_python" not in confine.tools_for({"call_python", "read_file"}, ["call_python", "read_file"])


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1:8000/v1/models", "http://localhost/", "http://192.168.1.1/", "http://100.100.1.2/", "file:///etc/passwd", "http://[::1]/"],
)
def test_private_addresses_are_refused(url):
    assert confine.url_refusal(url)


def test_a_public_address_is_allowed_and_a_redirect_to_a_private_one_is_not(monkeypatch, tmp_path):
    import requests

    monkeypatch.setattr(confine.socket, "getaddrinfo", lambda host, port, *a, **k: [(2, 1, 6, "", ("93.184.216.34" if host == "example.com" else "10.0.0.5", port))])
    assert confine.url_refusal("https://example.com/page") is None

    class Resp:
        is_redirect = True
        url = "https://example.com/page"
        headers = {"location": "http://intranet.example/admin"}

    def getter(url, hooks=None, **kw):
        return hooks["response"](Resp())

    _app, sess = build_test_session(monkeypatch)
    confine.confine(sess, str(tmp_path), {"fetch_page"})
    from agentlib.session_context import session_scope

    with session_scope(sess):
        with pytest.raises(requests.exceptions.InvalidURL):
            confine.get(getter, "https://example.com/page")
        with pytest.raises(requests.exceptions.InvalidURL):
            confine.get(getter, "http://10.0.0.5/")
    # A session that is not confined is left alone.
    assert confine.get(lambda url, **kw: "got", "http://10.0.0.5/") == "got"


def test_plain_lines_only_sends_a_slash_line_to_the_model(monkeypatch):
    sess, seen = _scripted(monkeypatch, [j(action="answer", answer="No commands here.")])
    sess.plain_lines_only = True
    res = sess.execute_line("/set model other")
    assert res["type"] == "turn" and res["answer"] == "No commands here."
    assert seen[0][-1]["content"].endswith("/set model other")
    res = sess.execute_line("!echo hi")
    assert res["type"] == "turn"


# --- events -------------------------------------------------------------------------------------


def test_events_fold_into_the_parts_that_are_shown():
    parts = []
    for ev in (
        {"t": "ans", "text": "Let me ", "new": True},
        {"t": "ans", "text": "look."},
        {"t": "commit"},
        {"t": "status", "text": "Searching"},
        {"t": "ans", "text": "false start", "new": True},
        {"t": "reset"},
        {"t": "ans", "text": "It is 4.", "new": True},
        {"t": "ans_set", "text": "It is four."},
        {"t": "commit"},
    ):
        reduce_parts(parts, ev)
    assert [(p["k"], p["text"]) for p in parts] == [("text", "Let me look."), ("status", "Searching"), ("text", "It is four.")]
    assert friendly_status("Tool: search_web query='owls'") == "Searching the web for “owls”"
    assert friendly_status("Tool: fetch_page url='https://a.example/x'") == "Reading https://a.example/x"


# --- the server ---------------------------------------------------------------------------------


class _Site:
    def __init__(self, monkeypatch, tmp_path, steps):
        self.store = _store(tmp_path)
        self.store.set_user("dad", PW, role=OWNER)
        self.store.set_user("kid", PW)
        self.sessions = []
        self.seen = []  # per session: the messages of each call to the model

        def build():
            sess, seen = _scripted(monkeypatch, steps)
            self.sessions.append(sess)
            self.seen.append(seen)
            return sess

        self.hub = Hub(self.store, build_session=build, log=lambda s: None)
        monkeypatch.setattr(self.hub, "make_title", lambda session, u, a: "A title")
        self.server, _h = make_server(self.store, self.hub, "127.0.0.1", 0)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.cookie = ""

    def call(self, method, path, body=None, *, header=True, cookie=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {"Cookie": self.cookie if cookie is None else cookie}
        if header and method != "GET":
            headers["X-Agent"] = "1"
        data = json.dumps(body).encode() if body is not None else None
        if data:
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        set_cookie = resp.getheader("Set-Cookie") or ""
        conn.close()
        try:
            return resp.status, json.loads(raw), set_cookie
        except ValueError:
            return resp.status, raw, set_cookie

    def login(self, name):
        status, _data, set_cookie = self.call("POST", "/api/login", {"name": name, "password": PW})
        assert status == 200 and "HttpOnly" in set_cookie and "SameSite=Strict" in set_cookie
        self.cookie = set_cookie.split(";", 1)[0]

    def wait_idle(self, chat_id):
        for _ in range(200):
            status, data, _c = self.call("GET", f"/api/chats/{chat_id}")
            if status == 200 and not data["busy"]:
                return data
            time.sleep(0.05)
        raise AssertionError("the chat never finished")

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def site(monkeypatch, tmp_path):
    made = []

    def make(steps):
        s = _Site(monkeypatch, tmp_path, steps)
        made.append(s)
        return s

    yield make
    for s in made:
        s.close()


def test_nothing_is_served_without_a_login_and_changes_need_the_header(site):
    s = site([j(action="answer", answer="Hi.")])
    assert s.call("GET", "/api/chats")[0] == 401
    assert s.call("GET", "/api/me")[0] == 401
    status, body, _c = s.call("GET", "/")
    assert status == 200 and b"<title>Chat</title>" in body
    assert s.call("GET", "/../store.py")[0] == 404
    assert s.call("POST", "/api/login", {"name": "kid", "password": "not the password"})[0] == 401
    s.login("kid")
    assert s.call("GET", "/api/me")[1] == {"name": "kid", "owner": False, "model": ""}
    # A page on another site cannot add the header, so a call without it changes nothing.
    assert s.call("POST", "/api/chats", {"text": "hello"}, header=False)[0] == 403
    assert s.call("GET", "/api/chats")[1] == {"chats": []}


def test_a_chat_is_answered_saved_titled_and_private_to_its_person(site):
    s = site([j(action="answer", answer="**Four.**")])
    s.login("kid")
    status, data, _c = s.call("POST", "/api/chats", {"text": "What is 2+2?"})
    assert status == 200
    cid = data["chat"]["id"]
    chat = s.wait_idle(cid)
    assert [m["role"] for m in chat["messages"]] == ["user", "assistant"]
    assert chat["messages"][1]["parts"] == [{"k": "text", "text": "**Four.**"}]
    assert s.call("GET", "/api/chats")[1]["chats"][0]["title"] == "A title"
    assert os.path.isfile(s.store.context_path("kid", cid))
    # The member's session is confined and takes no commands.
    sess = s.sessions[0]
    assert sess.plain_lines_only and sess.confine_dir == os.path.realpath(s.store.files_dir("kid"))
    assert "run_command" not in sess.enabled_tools and "call_python" not in sess.confine_tools
    # A second message goes on in the same chat.
    assert s.call("POST", f"/api/chats/{cid}/send", {"text": "And 3+3?"})[1] == {"how": "started"}
    assert len(s.wait_idle(cid)["messages"]) == 4
    # Someone else cannot see it.
    kid_cookie = s.cookie
    s.login("dad")
    assert s.call("GET", f"/api/chats/{cid}")[0] == 404
    assert s.call("GET", "/api/chats")[1] == {"chats": []}
    assert s.call("DELETE", f"/api/chats/{cid}")[0] == 404
    s.cookie = kid_cookie
    assert s.call("DELETE", f"/api/chats/{cid}")[0] == 200
    assert s.call("GET", "/api/chats")[1] == {"chats": []}


def test_the_event_stream_replays_the_request_and_ends_with_done(site):
    s = site([j(action="answer", answer="Hello there.")])
    s.login("kid")
    cid = s.call("POST", "/api/chats", {"text": "Say hello"})[1]["chat"]["id"]
    conn = http.client.HTTPConnection("127.0.0.1", s.port, timeout=10)
    conn.request("GET", f"/api/chats/{cid}/events?turn=1&after=0", headers={"Cookie": s.cookie})
    resp = conn.getresponse()
    assert resp.status == 200 and resp.getheader("Content-Type").startswith("text/event-stream")
    events = [json.loads(line[6:]) for line in resp.read().decode().splitlines() if line.startswith("data: ")]
    conn.close()
    kinds = [e["t"] for e in events]
    assert kinds[0] == "user" and kinds[-1] == "done" and "title" in kinds
    parts = []
    for e in events:
        reduce_parts(parts, e)
    assert [p["text"] for p in parts if p["k"] == "text"] == ["Hello there."]
    assert [e["i"] for e in events] == list(range(1, len(events) + 1))


def test_text_sent_while_the_model_works_becomes_a_note_and_stop_ends_the_request(site):
    gate = threading.Event()
    started = threading.Event()

    def slow(sess):
        started.set()
        while not gate.wait(0.05):
            pass
        return j(action="answer", answer="Late.")

    s = site([slow])
    s.login("kid")
    cid = s.call("POST", "/api/chats", {"text": "Take your time"})[1]["chat"]["id"]
    assert started.wait(5)
    assert s.call("POST", f"/api/chats/{cid}/send", {"text": "In French please"})[1] == {"how": "note"}
    assert s.sessions[0].steer_pending() == ["In French please"]
    assert s.call("DELETE", f"/api/chats/{cid}")[0] == 409
    assert s.call("POST", f"/api/chats/{cid}/stop")[1] == {"stopped": True}
    chat = s.wait_idle(cid)
    assert chat["messages"][-1]["stopped"] is True
    assert s.sessions[0].steer_pending() == []


def test_memory_can_be_read_and_changed_and_the_owner_runs_commands(site):
    s = site([j(action="answer", answer="ok")])
    build = s.hub._build_session

    def with_agents():
        sess = build()
        sess.enabled_toolsets.add("agents")  # as the owner's saved settings may have it
        return sess

    s.hub._build_session = with_agents
    s.login("dad")
    assert s.call("GET", "/api/memory")[1] == {"text": ""}
    assert s.call("PUT", "/api/memory", {"text": "- Likes owls."})[0] == 200
    assert s.call("GET", "/api/memory")[1] == {"text": "- Likes owls.\n"}
    cid = s.call("POST", "/api/chats", {"text": "/usage"})[1]["chat"]["id"]
    chat = s.wait_idle(cid)
    sess = s.sessions[0]
    assert not sess.plain_lines_only and sess.confine_dir is None
    assert "pages" in sess.enabled_toolsets and "agents" not in sess.enabled_toolsets
    assert chat["messages"][1]["parts"] and chat["messages"][1]["parts"][0]["k"] == "out"
    # The memory file is in the owner's conversation from the start.
    assert any("Likes owls" in str(m.get("content")) for m in sess.messages)


# --- pictures -----------------------------------------------------------------------------------

JPEG = b"\xff\xd8\xff\xe0" + b"0" * 64


def _b64(data: bytes) -> str:
    import base64

    return base64.b64encode(data).decode()


def test_a_message_with_pictures_is_sent_to_the_model_in_the_shape_each_api_takes():
    from agentlib.llm import openai_compat, responses_api

    msgs = [{"role": "user", "content": "What is this?", "images": [_b64(JPEG)]}, {"role": "user", "content": "And?"}]
    first, second = openai_compat.to_openai_messages(msgs)
    assert first["content"][0] == {"type": "text", "text": "What is this?"}
    assert first["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,/9j/")
    assert "images" not in first and second["content"] == "And?"
    item = responses_api.to_input_items(msgs)[0]
    assert [p["type"] for p in item["content"]] == ["input_text", "input_image"]
    assert item["content"][1]["image_url"].startswith("data:image/jpeg;base64,")


def test_a_picture_sent_in_a_chat_reaches_the_model_and_is_kept_for_its_person(site):
    s = site([j(action="answer", answer="A cat.")])
    s.login("kid")
    data_url = "data:image/jpeg;base64," + _b64(JPEG)
    status, data, _c = s.call("POST", "/api/chats", {"text": "", "images": [data_url]})
    assert status == 200
    cid = data["chat"]["id"]
    chat = s.wait_idle(cid)
    (name,) = chat["messages"][0]["images"]
    sent = [m for m in s.sessions[0].messages if m.get("images")]
    assert len(sent) == 1 and sent[0]["images"] == [_b64(JPEG)] and f"uploads/{name}" in sent[0]["content"]
    assert s.sessions[0].next_request_images == []
    assert [m["images"] for m in s.seen[0][0] if m.get("images")] == [[_b64(JPEG)]]  # what the model was sent
    # The picture is still in the conversation after the server is started again.
    s.hub.forget("kid", cid)
    assert s.call("POST", f"/api/chats/{cid}/send", {"text": "And its colour?"})[1] == {"how": "started"}
    s.wait_idle(cid)
    assert [m["images"] for m in s.seen[1][0] if m.get("images")] == [[_b64(JPEG)]]
    assert open(os.path.join(s.store.files_dir("kid"), "uploads", name), "rb").read() == JPEG
    assert s.call("GET", f"/api/chats/{cid}/images/{name}")[1] == JPEG
    assert s.call("GET", f"/api/chats/{cid}/images/..%2Fmeta.json")[0] == 404
    # Not a picture, too many, and somebody else's.
    assert s.call("POST", f"/api/chats/{cid}/send", {"text": "x", "images": [_b64(b"<script>")]})[0] == 400
    assert s.call("POST", f"/api/chats/{cid}/send", {"text": "x", "images": [data_url] * 5})[0] == 400
    s.login("dad")
    assert s.call("GET", f"/api/chats/{cid}/images/{name}")[0] == 404


# --- published pages ------------------------------------------------------------------------------

PAGE = "<!DOCTYPE html><title>Quiz</title><script src=\"/p/agent.js\"></script><p>Hello</p>"


def _raw(s, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", s.port, timeout=30)
    data = json.dumps(body).encode() if body is not None else None
    conn.request(method, path, body=data, headers=dict(headers or {}, **({"Content-Type": "application/json"} if data else {})))
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, dict(resp.getheaders()), raw


def _published(site, extra_steps=()):
    """A site where kid's chat wrote ``quiz/index.html`` and published it. Returns ``(site, slug, chat)``."""
    steps = [
        j(action="tool_call", tool="write_file", parameters={"path": "quiz/index.html", "content": PAGE}),
        j(action="tool_call", tool="publish_page", parameters={"folder": "quiz"}),
        *extra_steps,
        j(action="answer", answer="Here is your quiz."),
    ]
    s = site(steps)
    s.login("kid")
    cid = s.call("POST", "/api/chats", {"text": "Make me a quiz app"})[1]["chat"]["id"]
    chat = s.wait_idle(cid)
    (page,) = [p for p in chat["messages"][1]["parts"] if p["k"] == "page"]
    return s, page["slug"], chat


def test_a_page_the_model_publishes_is_served_to_anyone_in_a_sandbox(site):
    s, slug, chat = _published(site)
    said = "\n".join(_tool_results(s.sessions[0]))
    assert f"http://127.0.0.1:{s.port}/p/{slug}/" in said
    assert slug.startswith("quiz-") and len(slug) == len("quiz-") + 16
    # No login is needed, and the page is kept away from the chat: sandboxed, no cookie set.
    status, headers, body = _raw(s, "GET", f"/p/{slug}/")
    assert status == 200 and body.decode() == PAGE and headers["Content-Type"].startswith("text/html")
    policy = headers["Content-Security-Policy"]
    assert policy.startswith("sandbox ") and "allow-same-origin" not in policy and "connect-src http://127.0.0.1" in policy
    assert "Set-Cookie" not in headers and headers["X-Content-Type-Options"] == "nosniff"
    assert _raw(s, "GET", f"/p/{slug}")[0] == 301
    assert _raw(s, "GET", "/p/agent.js")[2].startswith(b'"use strict"')
    # Nothing but the page's own files comes out of it.
    for path in (f"/p/{slug}/../page.json", f"/p/{slug}/..%2Fpage.json", f"/p/{slug}/%2e%2e/%2e%2e/%2e%2e/users.json", f"/p/{slug}/.x"):
        assert _raw(s, "GET", path)[0] == 404, path
    assert _raw(s, "GET", "/p/quiz-0000000000000000/")[0] == 404
    # The chat's calls do not answer a page's request for permission, nor work without the cookie.
    assert _raw(s, "OPTIONS", "/api/chats")[0] == 403
    assert "Access-Control-Allow-Origin" not in _raw(s, "GET", "/api/me")[1]
    # Its person sees it listed; it is a copy, so the folder can change without the page changing.
    (listed,) = s.call("GET", "/api/pages")[1]["pages"]
    assert listed["slug"] == slug and listed["title"] == "Quiz" and listed["url"] == f"/p/{slug}/"
    with open(os.path.join(s.store.files_dir("kid"), "quiz", "index.html"), "w") as f:
        f.write("changed")
    assert _raw(s, "GET", f"/p/{slug}/")[2].decode() == PAGE
    # Publishing again keeps the address.
    again = s.hub.pages.publish("kid", s.store.files_dir("kid"), "quiz")
    assert again["slug"] == slug and _raw(s, "GET", f"/p/{slug}/")[2] == b"changed"


def test_only_a_persons_own_files_can_be_published_and_only_kinds_a_page_is_made_of(tmp_path):
    st = _store(tmp_path)
    st.set_user("kid", PW)
    pages = chats_mod.Pages(st)
    files = st.files_dir("kid")
    os.makedirs(os.path.join(files, "app", "uploads"))
    os.makedirs(os.path.join(files, "uploads"))
    open(os.path.join(files, "uploads", "20260101-abcdef.jpg"), "wb").write(JPEG)
    open(os.path.join(files, "app", "index.html"), "w").write('<img src="uploads/20260101-abcdef.jpg">')
    open(os.path.join(files, "app", "tool.py"), "w").write("print(1)")
    open(os.path.join(files, "app", ".secret"), "w").write("x")
    os.symlink(os.path.join(st.root, "users.json"), os.path.join(files, "app", "users.json"))
    os.symlink(st.root, os.path.join(files, "all"))
    page = pages.publish("kid", files, "app", "My app")
    site_dir = os.path.join(st.user_dir("kid"), "published", page["slug"], "site")
    assert sorted(os.listdir(site_dir)) == ["index.html", "uploads"] and page["left_out"] == ["tool.py"]
    assert os.listdir(os.path.join(site_dir, "uploads")) == ["20260101-abcdef.jpg"]  # the picture the page shows
    for bad in ("../../..", st.root, "all", "nothing-here", "app/tool.py"):
        with pytest.raises(StoreError):
            pages.publish("kid", files, bad)
    assert len(pages.list("kid")) == 1


def test_a_page_is_deleted_by_its_person_or_the_owner_and_nobody_else(site):
    s, slug, _chat = _published(site)
    s.store.set_user("sis", PW)
    s.login("sis")
    assert s.call("GET", "/api/pages")[1] == {"pages": []}
    assert s.call("DELETE", f"/api/pages/{slug}")[0] == 404
    assert s.call("GET", "/api/everyone")[0] == 403
    s.login("dad")
    people = {p["name"]: p for p in s.call("GET", "/api/everyone")[1]["people"]}
    assert [p["slug"] for p in people["kid"]["pages"]] == [slug] and people["kid"]["today"]["requests"] == 1
    assert s.call("DELETE", f"/api/pages/{slug}")[0] == 200
    assert _raw(s, "GET", f"/p/{slug}/")[0] == 404
    assert os.path.isfile(os.path.join(s.store.files_dir("kid"), "quiz", "index.html"))  # the source stays


def test_a_page_saves_and_reads_its_own_data(site):
    s, slug, _chat = _published(site)
    assert json.loads(_raw(s, "GET", f"/p/{slug}/_data/score")[2]) == {"value": None}
    status, headers, _b = _raw(s, "PUT", f"/p/{slug}/_data/score", {"value": {"ann": 3}})
    assert status == 200 and headers["Access-Control-Allow-Origin"] == "*"
    assert json.loads(_raw(s, "GET", f"/p/{slug}/_data/score")[2]) == {"value": {"ann": 3}}
    assert _raw(s, "PUT", f"/p/{slug}/_data/..%2Fpage", {"value": 1})[0] == 400
    assert _raw(s, "PUT", f"/p/{slug}/_data/big", {"value": "x" * 300_000})[0] == 400
    assert _raw(s, "PUT", "/p/quiz-0000000000000000/_data/score", {"value": 1})[0] == 404
    status, headers, _b = _raw(s, "OPTIONS", f"/p/{slug}/_data/score")
    assert status == 204 and "PUT" in headers["Access-Control-Allow-Methods"]


def test_a_page_asks_the_model_with_the_web_and_nothing_else_and_only_so_often(site):
    s, slug, _chat = _published(site)
    s.hub.pages.asks_per_hour = 2
    status, _h, body = _raw(s, "POST", f"/p/{slug}/_ask", {"prompt": "Give me a question"})
    assert status == 200
    job = json.loads(body)["id"]
    got = {}
    for _ in range(100):
        got = json.loads(_raw(s, "GET", f"/p/{slug}/_ask/{job}")[2])
        if got.get("done"):
            break
    assert got == {"done": True, "text": "Here is your quiz."}
    # The session that answered is not the chat's: only the web, no files, no memory, no pages.
    asked = s.sessions[-1]
    assert asked is not s.sessions[0] and asked.plain_lines_only and asked.settings_locked
    assert set(asked.confine_tools) <= {"search_web", "fetch_page"} and not asked.enabled_toolsets
    said = "\n".join(_tool_results(asked))
    assert "write_file is not available" in said and "publish_page is not available" in said
    assert not os.path.exists(os.path.join(s.store.root, "asks", "quiz"))
    assert len(s.hub.pages.list("kid")) == 1
    # Another page cannot read the answer; an empty question is not taken; then the hour's allowance ends.
    assert _raw(s, "GET", f"/p/quiz-0000000000000000/_ask/{job}")[0] == 404
    assert s.hub.ask_result("other-page", job) is None
    assert _raw(s, "POST", f"/p/{slug}/_ask", {"prompt": " "})[0] == 400
    assert _raw(s, "POST", f"/p/{slug}/_ask", {"prompt": "x" * 9000})[0] == 400
    assert _raw(s, "POST", f"/p/{slug}/_ask", {"prompt": "again"})[0] == 200
    status, _h, body = _raw(s, "POST", f"/p/{slug}/_ask", {"prompt": "and again"})
    assert status == 400 and "asked as much" in json.loads(body)["error"]
    assert s.store.usage_today("kid")["page_asks"] == 2


def test_a_page_event_folds_into_one_card_for_the_page():
    parts = []
    for ev in (
        {"t": "ans", "text": "Making it."},
        {"t": "page", "text": "Quiz", "slug": "quiz-1", "url": "/p/quiz-1/"},
        {"t": "page", "text": "Quiz 2", "slug": "quiz-1", "url": "/p/quiz-1/"},
    ):
        reduce_parts(parts, ev)
    assert parts == [{"k": "text", "text": "Making it."}, {"k": "page", "text": "Quiz 2", "slug": "quiz-1", "url": "/p/quiz-1/"}]


# --- a member's browser ---------------------------------------------------------------------------


class _Pages(http.server.BaseHTTPRequestHandler):
    """A stand-in for this computer's own web servers: a hosted page, and something private."""

    def do_GET(self):  # noqa: N802
        if self.path.startswith("/p/"):
            body = b"<title>Hosted</title><h1>A hosted page</h1><script>document.cookie='seen=' + location.pathname</script>"
        else:
            body = b"<title>Private</title><h1>The router's settings</h1>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        return


@pytest.fixture
def local_site():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Pages)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def _through(proxy_port, request: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", proxy_port), timeout=10) as c:
        c.sendall(request)
        out = b""
        while True:
            chunk = c.recv(65536)
            if not chunk:
                return out
            out += chunk
            if b"\r\n\r\n" in out and request.startswith(b"CONNECT"):
                return out


def test_the_proxy_a_members_browser_uses_connects_to_public_addresses_only(monkeypatch, local_site):
    from agentlib import egress

    proxy = egress.PublicOnlyProxy(local_port=local_site)
    port = proxy.start()
    try:
        get = lambda url: _through(port, f"GET {url} HTTP/1.1\r\nHost: x\r\n\r\n".encode())  # noqa: E731
        assert b"A hosted page" in get(f"http://127.0.0.1:{local_site}/p/quiz-1/")
        for url in (
            f"http://127.0.0.1:{local_site}/",  # this computer, outside the hosted pages
            f"http://127.0.0.1:{local_site}/api/chats",
            f"http://127.0.0.1:{local_site}/p/../api/chats",
            f"http://127.0.0.1:{local_site}/p/%2e%2e/api/chats",
            f"http://localhost:{local_site + 1}/p/x",  # another port
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]/",
            "ftp://example.com/",
        ):
            assert get(url).startswith(b"HTTP/1.1 403"), url
        assert _through(port, f"CONNECT 127.0.0.1:{local_site} HTTP/1.1\r\n\r\n".encode()).startswith(b"HTTP/1.1 403")
        assert _through(port, b"CONNECT 10.0.0.5:443 HTTP/1.1\r\n\r\n").startswith(b"HTTP/1.1 403")
        assert proxy.refused == 11
        # A name with one public and one private address is refused; a public one gives the address to use.
        fake = lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 80)), (2, 1, 6, "", ("10.0.0.1", 80))]  # noqa: E731
        monkeypatch.setattr(egress.socket, "getaddrinfo", fake)
        assert egress.public_address("two-faced.example", 80) is None
        monkeypatch.setattr(egress.socket, "getaddrinfo", lambda *a, **k: fake()[:1])
        assert egress.public_address("fine.example", 80) == "93.184.216.34"
    finally:
        proxy.stop()


def test_a_member_chat_has_the_browser_tools_in_a_space_of_its_own_and_the_owner_the_shared_one(site):
    s = site([j(action="answer", answer="ok")])
    s.login("kid")
    cid = s.call("POST", "/api/chats", {"text": "hello"})[1]["chat"]["id"]
    s.wait_idle(cid)
    kid = s.sessions[0]
    assert kid.browser_space == {"key": f"kid/{cid}", "local_pages_port": s.port}
    assert "browser" in kid.enabled_toolsets and {"browser_open", "browser_click"} <= set(kid.confine_tools)
    s.login("dad")
    s.wait_idle(s.call("POST", "/api/chats", {"text": "hello"})[1]["chat"]["id"])
    assert s.sessions[1].browser_space is None


@pytest.mark.skipif(importlib.util.find_spec("playwright") is None, reason="Playwright not installed")
def test_a_confined_browser_has_no_window_stays_public_and_is_not_shared(local_site):
    from types import SimpleNamespace

    from agentlib.session_context import session_scope
    from agentlib.tools import browser_config
    from tools import web as w

    browser_config.set_provider(lambda: {"headless": False, "profile_dir": "/nonexistent/owner-profile"})
    space = lambda key: SimpleNamespace(confine_dir="/x", browser_space={"key": key, "local_pages_port": local_site})  # noqa: E731
    ann, bob = space("ann/1"), space("bob/1")
    base = f"http://127.0.0.1:{local_site}"
    try:
        with session_scope(ann):
            view = w.browser_open({"url": base + "/p/quiz-1/"})
            if "browser_open error" in view and "A hosted page" not in view:
                pytest.skip(f"no usable browser: {view.splitlines()[0]}")
            assert "A hosted page" in view
            # The owner's settings asked for a window and a saved profile: a confined browser has neither.
            assert w._S.launched_with == ("chromium", True, "", "", True)
            # This computer and the home network are refused before the browser is asked...
            for url in (base + "/", base + "/api/chats", "http://192.168.1.1/", "file:///etc/passwd"):
                out = w.browser_open({"url": url})
                assert out.startswith("browser error:") and "router" not in out, url
            # ...and by the proxy when a page goes there by itself.
            w.browser_open({"url": base + "/p/quiz-1/"})
            got = w._on_browser_thread(
                lambda: w._S.page.evaluate(
                    "async u => { try { const r = await fetch(u); return r.status + ' ' + (await r.text()); } catch (e) { return 'failed'; } }",
                    base + "/",
                )
            )
            assert "router" not in got and (got == "failed" or got.startswith("403"))
            ann_cookies = w._on_browser_thread(lambda: w._S.page.evaluate("document.cookie"))
            assert "seen=/p/quiz-1/" in ann_cookies
        with session_scope(bob):
            w.browser_open({"url": base + "/p/other/"})
            assert w._on_browser_thread(lambda: w._S.page.evaluate("document.cookie")) == "seen=/p/other/"
        assert set(w._STATES) >= {"ann/1", "bob/1"} and w._STATES["ann/1"].context is not w._STATES["bob/1"].context
    finally:
        w.close_space("ann/1")
        w.close_space("bob/1")
        browser_config.set_provider(lambda: {})
    assert "ann/1" not in w._STATES and w._SHARED["confined_browser"] is None


# --- a sign of work while there is nothing to read ------------------------------------------------


def test_the_stream_says_how_much_the_model_has_produced_and_the_chat_adds_it_up(monkeypatch):
    from agentlib.llm import streaming
    from agentlib.sink import emit_sink_scope

    clock = [100.0]
    monkeypatch.setattr(streaming.time, "monotonic", lambda: clock[0])

    def chunks():
        for delta in (
            {"reasoning_content": "t" * 400},
            {"reasoning_content": "t" * 400},
            {"tool_calls": [{"index": 0, "function": {"name": "write_file", "arguments": "x" * 800}}]},
        ):
            clock[0] += 1.5
            yield {"choices": [{"delta": delta}]}
        yield {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}

    seen = []
    with emit_sink_scope(seen.append):
        streaming.merge_hosted_stream_chunks(chunks(), stream_user_visible=True, show_thinking_enabled=lambda: False)
    # Reasoning and the arguments of a tool call both count; the event carries no rate.
    counts = [ev for ev in seen if ev.get("type") == "gen_rate" and "tokens" in ev]
    assert [ev["tokens"] for ev in counts] == [100, 200, 402] and all("tok_per_sec" not in ev for ev in counts)

    chat = chats_mod.LiveChat(None, "kid", "abc123", None, owner=False)
    monkeypatch.setattr(chats_mod, "MADE_EVERY_SECONDS", 0.0)
    for n in (100, 200, 402, 50, 120):  # the count starts again with the second call to the model
        chat._on_emit({"type": "gen_rate", "tokens": n})
    chat._on_emit({"type": "gen_rate", "tok_per_sec": 31.0})  # the rate alone is not for the page
    assert [ev["n"] for ev in chat.events if ev["t"] == "made"] == [100, 200, 402, 452, 522]
    assert chat.parts == []
