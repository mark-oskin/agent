"""
Browser control for the agent (Playwright): open pages, fill in forms, click, choose from
dropdowns, and read the result.

How the model sees a page
-------------------------
A page is shown as text, in reading order, with every element that can be acted on given a
number::

    # Sign in
    [4] email field "Email" (empty, required)
    [5] password field "Password" (empty, required)
    [6] dropdown "Country" = "France"; options: France, Germany, Spain
    [7] checkbox "Remember me" (not checked)
    [8] button "Sign in"

The model acts by number (``browser_click element=8``). It never writes a CSS selector. After
an action the tool reports what changed on the page (or the new page, after a navigation), so
a separate look is rarely needed. Numbers are never reused within a browser session, so a
number from an old view cannot hit the wrong element.

Design notes: the target includes small local models with small context windows, so a view is
cut into parts of about 6,000 characters, long runs of links are collapsed, and ``find``
filters a view to matching lines.

Enable the toolset in-session::

    /tools enable browser

Requires::

    uv sync --extra browser
    playwright install chromium webkit

Settings (``/set NAME VALUE``): ``browser_engine`` (chromium or webkit), ``browser_headless``
(off shows the window), ``browser_executable`` (a Chromium-family browser such as Brave) and
``browser_profile_dir`` (keeps cookies and logins between runs).

``webkit`` is the engine Safari uses, not Safari.app. Only ``http://`` and ``https://`` URLs
are opened.
"""

from __future__ import annotations

import importlib.util
import os
import queue
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

_PLAYWRIGHT_AVAILABLE = importlib.util.find_spec("playwright") is not None
_PLAYWRIGHT_INSTALL_HINT = (
    "Playwright is not installed. Install it with:\n"
    "  uv sync --extra browser\n"
    "  playwright install chromium webkit"
)

VIEW_CHARS = 6000  # one part of a page view
TEXT_RUN_CHARS = 160  # one run of page text inside a view
LINK_RUN_KEEP = 5  # links shown from a long run of consecutive links
LINK_RUN_MIN = 9  # a run this long or longer is collapsed
DIFF_MAX_ITEMS = 25  # more new items than this after an action: show the whole page
READ_CHARS = 8000
MAX_FRAMES = 8
REF_ATTR = "data-agent-ref"

_NO_PAGE = "No page is open. Call browser_open with a url first."


# --- The page walker (runs inside the page) -------------------------------------------------

_WALK_JS = r"""
(arg) => {
  let next = arg.next;
  const ATTR = arg.attr;
  const items = [];
  const INTERACTIVE = 'a[href],button,input,select,textarea,summary,[role=button],[role=link],' +
    '[role=checkbox],[role=radio],[role=switch],[role=tab],[role=menuitem],[role=option],' +
    '[role=combobox],[role=textbox],[role=searchbox],[contenteditable=""],[contenteditable=true],[onclick]';
  const SKIP = {SCRIPT:1, STYLE:1, NOSCRIPT:1, TEMPLATE:1, HEAD:1, META:1, LINK:1, SVG:1, svg:1,
    CANVAS:1, IFRAME:1, VIDEO:1, AUDIO:1, OBJECT:1, EMBED:1, OPTION:1, OPTGROUP:1, DATALIST:1};
  const BLOCK = /^(block|flex|grid|list-item|table|table-row|table-caption|flow-root)$/;
  const TEXT_TYPES = ['password', 'email', 'number', 'date', 'time', 'search', 'tel', 'url',
    'month', 'week', 'color'];
  const clean = (s) => (s || '').replace(/\s+/g, ' ').trim();
  const cut = (s, n) => { s = clean(s); return s.length > n ? s.slice(0, n - 1) + '…' : s; };

  let buf = '';
  const flush = (prefix) => {
    let t = clean(buf);
    buf = '';
    t = t.replace(/^(\|\s*)+/, '').replace(/(\s*\|)+$/, '').trim();
    if (!/[\p{L}\p{N}]/u.test(t)) return;
    t = cut((prefix || '') + t, arg.textMax);
    const last = items[items.length - 1];
    if (last && last.t === 'text' && last.text === t) return;
    items.push({t: 'text', text: t});
  };

  const kindOf = (el, cs) => {
    const tag = el.tagName;
    const role = (el.getAttribute('role') || '').toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    if (tag === 'INPUT') {
      if (type === 'hidden') return null;
      if (type === 'checkbox') return 'checkbox';
      if (type === 'radio') return 'radio';
      if (['button', 'submit', 'reset', 'image'].includes(type)) return 'button';
      if (type === 'file') return 'file chooser';
      if (type === 'range') return 'slider';
      if (type === 'datetime-local') return 'date-time field';
      return (TEXT_TYPES.includes(type) ? type : 'text') + ' field';
    }
    if (tag === 'TEXTAREA') return 'text area';
    if (tag === 'SELECT') return el.multiple ? 'multi-select' : 'dropdown';
    if (tag === 'BUTTON' || tag === 'SUMMARY') return 'button';
    if (role === 'checkbox' || role === 'switch' || role === 'menuitemcheckbox') return 'checkbox';
    if (role === 'radio' || role === 'menuitemradio') return 'radio';
    if (role === 'button') return 'button';
    if (role === 'tab') return 'tab';
    if (role === 'menuitem') return 'menu item';
    if (role === 'option') return 'option';
    if (role === 'combobox') return 'dropdown (click to open)';
    if (role === 'textbox' || role === 'searchbox') return 'text area';
    if (el.getAttribute('contenteditable') === '' || el.getAttribute('contenteditable') === 'true') return 'text area';
    if (tag === 'A' && el.hasAttribute('href')) return 'link';
    if (role === 'link') return 'link';
    if (el.hasAttribute('onclick')) return 'button';
    if (cs.cursor === 'pointer' && tag !== 'LABEL' && tag !== 'BODY' && tag !== 'HTML') {
      const p = el.parentElement;
      if (p && getComputedStyle(p).cursor === 'pointer') return null;
      if (el.querySelector(INTERACTIVE)) return null;
      if (!clean(el.innerText) && !el.querySelector('img,svg')) return null;
      return 'button';
    }
    return null;
  };

  const labelText = (lab) => {
    const c = lab.cloneNode(true);
    c.querySelectorAll('input,select,textarea,button').forEach((x) => x.remove());
    return clean(c.textContent);
  };
  const byIds = (el, ids) => clean((ids || '').split(/\s+/).filter(Boolean).map((i) => {
    const root = el.getRootNode();
    const e = (root.getElementById ? root.getElementById(i) : null) || document.getElementById(i);
    return e ? (e.innerText || e.textContent) : '';
  }).join(' '));
  const labelOf = (el, kind) => {
    const attr = (n) => clean(el.getAttribute(n));
    const own = () => clean(el.innerText || el.textContent);
    const native = ['INPUT', 'SELECT', 'TEXTAREA'].includes(el.tagName);
    let cands;
    if (native || /field|area|slider|file|dropdown|multi/.test(kind)) {
      const lab = el.labels && el.labels.length ? clean(Array.from(el.labels).map(labelText).join(' ')) : '';
      const btn = kind === 'button' ? attr('value') : '';
      cands = [btn, lab, attr('aria-label'), byIds(el, attr('aria-labelledby')), attr('placeholder'),
        attr('title'), attr('alt'), native ? '' : own(), attr('name'), attr('id')];
    } else {
      const img = el.querySelector('img[alt]');
      let tail = '';
      if (kind === 'link') {
        try { tail = decodeURIComponent(new URL(el.href).pathname.split('/').filter(Boolean).pop() || ''); } catch (e) {}
      }
      cands = [own(), attr('aria-label'), byIds(el, attr('aria-labelledby')), attr('title'),
        img ? clean(img.getAttribute('alt')) : '', attr('value'), tail, attr('name'), attr('id')];
    }
    for (const c of cands) if (c) return cut(c, arg.labelMax);
    return '';
  };

  const emit = (el, kind) => {
    let ref = el.getAttribute(ATTR);
    if (!ref) { ref = String(next++); el.setAttribute(ATTR, ref); }
    const it = {t: 'el', ref: Number(ref), kind: kind, label: labelOf(el, kind)};
    const aria = (n) => el.getAttribute(n);
    if (el.disabled || aria('aria-disabled') === 'true') it.disabled = true;
    if (el.required || aria('aria-required') === 'true') it.required = true;
    if (kind === 'checkbox' || kind === 'radio') {
      it.checked = el.tagName === 'INPUT' ? !!el.checked : aria('aria-checked') === 'true';
    } else if (kind === 'dropdown' || kind === 'multi-select') {
      const opts = Array.from(el.options || []);
      it.value = opts.filter((o) => o.selected).map((o) => clean(o.label || o.text)).join(', ');
      it.options = opts.slice(0, arg.optionMax).map((o) => cut(o.label || o.text, 40));
      it.optionCount = opts.length;
    } else if (/field|area|slider/.test(kind)) {
      const v = el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' ? el.value : clean(el.innerText);
      it.value = kind === 'password field' ? (v ? '(filled)' : '') : cut(v, 60);
    } else if (kind === 'tab' || kind === 'option') {
      if (aria('aria-selected') === 'true') it.selected = true;
    }
    if (aria('aria-expanded') !== null) it.expanded = aria('aria-expanded') === 'true';
    items.push(it);
  };

  const walk = (node, inLabel) => {
    if (items.length >= arg.itemMax) return;
    if (node.nodeType === 3) { if (!inLabel) buf += node.nodeValue; return; }
    if (node.nodeType !== 1) return;
    const el = node;
    const tag = el.tagName;
    if (SKIP[tag]) return;
    if (tag === 'BR') { flush(); return; }
    if (el.hasAttribute('inert') || el.getAttribute('aria-hidden') === 'true') return;
    const cs = getComputedStyle(el);
    const toggle = tag === 'INPUT' && ['checkbox', 'radio', 'file'].includes((el.type || '').toLowerCase());
    const labelled = toggle && el.labels && el.labels.length > 0;
    if (cs.display === 'none') {
      // A checkbox or radio hidden behind a styled label is still the thing to act on.
      if (labelled && getComputedStyle(el.labels[0]).display !== 'none') { flush(); emit(el, kindOf(el, cs)); }
      return;
    }
    const kind = cs.visibility === 'hidden' && !labelled ? null : kindOf(el, cs);
    if (kind) {
      const r = el.getBoundingClientRect();
      const tiny = r.width < 2 || r.height < 2 || cs.opacity === '0';
      if (!tiny || labelled) { flush(); emit(el, kind); return; }
    }
    const block = BLOCK.test(cs.display);
    if (block) flush();
    const lab = inLabel || (tag === 'LABEL' && !!(el.control || el.querySelector('input,select,textarea')));
    for (const c of el.childNodes) walk(c, lab);
    if (el.shadowRoot) for (const c of el.shadowRoot.childNodes) walk(c, lab);
    if (/^H[1-6]$/.test(tag)) flush('# ');
    else if (tag === 'LI') flush('- ');
    else if (block) flush();
    if (tag === 'TD' || tag === 'TH') buf += ' | ';
  };

  let root = document.body || document.documentElement;
  let modal = null;
  try { modal = document.querySelector('dialog:modal'); } catch (e) {}
  if (!modal) {
    for (const m of document.querySelectorAll('[aria-modal="true"]')) {
      const r = m.getBoundingClientRect();
      if (r.width > 1 && r.height > 1 && getComputedStyle(m).display !== 'none') { modal = m; break; }
    }
  }
  if (modal) root = modal;
  if (root) walk(root, false);
  flush();
  return {items: items, next: next, title: document.title, modal: !!modal};
}
"""


# --- Rendering (pure functions; no browser needed) ------------------------------------------


def _quote(s: str) -> str:
    return '"' + str(s or "").replace('"', "'") + '"'


def element_line(it: dict) -> str:
    """One numbered line for an element item."""
    kind = it.get("kind") or "element"
    out = f"[{it.get('ref')}] {kind}"
    if it.get("label"):
        out += " " + _quote(it["label"])
    notes: List[str] = []
    if "checked" in it:
        if kind == "radio":
            if it["checked"]:
                notes.append("selected")
        else:
            notes.append("checked" if it["checked"] else "not checked")
    if it.get("selected"):
        notes.append("selected")
    if "value" in it:
        if it["value"]:
            out += " = " + (it["value"] if it["value"] == "(filled)" else _quote(it["value"]))
        elif kind not in ("dropdown", "multi-select"):
            notes.append("empty")
    if "expanded" in it:
        notes.append("open" if it["expanded"] else "closed")
    if it.get("required"):
        notes.append("required")
    if it.get("disabled"):
        notes.append("disabled")
    if notes:
        out += " (" + ", ".join(notes) + ")"
    if it.get("options"):
        shown = list(it["options"])
        if kind == "dropdown" and len(shown) > 12:
            shown = shown[:12]
        extra = int(it.get("optionCount") or len(shown)) - len(shown)
        out += "; options: " + ", ".join(shown) + (f" (+{extra} more)" if extra > 0 else "")
    return out


def item_line(it: dict) -> str:
    return it.get("text", "") if it.get("t") == "text" else element_line(it)


def _item_key(it: dict) -> Tuple[str, object]:
    return ("text", it.get("text")) if it.get("t") == "text" else ("el", it.get("ref"))


def _words(find: str) -> List[str]:
    return [w for w in re.split(r"[\s,]+", (find or "").lower()) if w]


def view_lines(items: List[dict], *, collapse_links: bool = True) -> List[str]:
    """Lines for a page view. A long run of consecutive links is shortened."""
    lines: List[str] = []
    i = 0
    n = len(items)
    while i < n:
        it = items[i]
        if collapse_links and it.get("t") == "el" and it.get("kind") == "link":
            j = i
            while j < n and items[j].get("t") == "el" and items[j].get("kind") == "link":
                j += 1
            if j - i >= LINK_RUN_MIN:
                lines.extend(element_line(x) for x in items[i : i + LINK_RUN_KEEP])
                lines.append(
                    f"    … {j - i - LINK_RUN_KEEP} more links here "
                    '(browser_view with find="word" lists the links that match)'
                )
                i = j
                continue
        lines.append(item_line(it))
        i += 1
    return lines


def split_parts(lines: List[str], max_chars: int = VIEW_CHARS) -> List[List[str]]:
    parts: List[List[str]] = [[]]
    size = 0
    for ln in lines:
        if parts[-1] and size + len(ln) + 1 > max_chars:
            parts.append([])
            size = 0
        parts[-1].append(ln)
        size += len(ln) + 1
    return parts


def render_view(
    items: List[dict],
    *,
    title: str = "",
    url: str = "",
    part: int = 1,
    find: str = "",
    modal: bool = False,
    max_chars: int = VIEW_CHARS,
) -> str:
    """The text of a page view: one part of the page, or the lines matching ``find``."""
    head = [f"Page: {title or '(no title)'}", f"URL: {url}"]
    if modal:
        head.append("A dialog is open on this page. Only the dialog is shown; deal with it first.")
    words = _words(find)
    if words:
        hits = _with_context(items, [any(w in item_line(it).lower() for w in words) for it in items])
        if not hits:
            return "\n".join(head) + f"\n\nNothing on this page matches {find!r}."
        lines = view_lines(hits, collapse_links=False)
        shown = split_parts(lines, max_chars)[0]
        note = f"[{len(shown)} of {len(lines)} lines matching {find!r}.]"
        return "\n".join(head) + "\n\n" + "\n".join(shown) + "\n\n" + note
    lines = view_lines(items)
    if not lines:
        return "\n".join(head) + "\n\n(The page shows no text and nothing to click.)"
    parts = split_parts(lines, max_chars)
    part = min(max(int(part or 1), 1), len(parts))
    body = "\n".join(parts[part - 1])
    if len(parts) == 1:
        return "\n".join(head) + "\n\n" + body
    note = f"[Part {part} of {len(parts)} of this page."
    if part < len(parts):
        note += f" browser_view with part={part + 1} shows the next part."
    note += ' browser_view with find="word" shows only matching lines.]'
    return "\n".join(head) + "\n\n" + body + "\n\n" + note


def _with_context(items: List[dict], hit: List[bool]) -> List[dict]:
    """Matching items, plus what ties them to the page around them.

    A matching line of text brings the elements right after it (a product and its button);
    a matching element brings the line of text right before it.
    """
    keep = list(hit)
    for i, it in enumerate(items):
        if not hit[i]:
            continue
        if it.get("t") == "text":
            for j in range(i + 1, min(i + 4, len(items))):
                if items[j].get("t") != "el":
                    break
                keep[j] = True
        elif i > 0 and items[i - 1].get("t") == "text":
            keep[i - 1] = True
    return [it for i, it in enumerate(items) if keep[i]]


def diff_items(before: List[dict], after: List[dict]) -> Tuple[List[dict], List[dict], int]:
    """``(new items, elements whose state changed, number of elements gone)``, in page order."""
    old = {_item_key(it): it for it in before}
    new = [it for it in after if _item_key(it) not in old]
    changed = [
        it
        for it in after
        if it.get("t") == "el" and _item_key(it) in old and element_line(old[_item_key(it)]) != element_line(it)
    ]
    now = {_item_key(it) for it in after}
    gone = sum(1 for it in before if it.get("t") == "el" and _item_key(it) not in now)
    return new, changed, gone


def match_option(options: List[Tuple[str, str]], wanted: str) -> Tuple[Optional[str], str]:
    """Pick a dropdown option. ``options`` are ``(label, value)``. Returns ``(value, error)``."""
    w = (wanted or "").strip().lower()
    if not w:
        return None, "Say which option to choose."
    for test in (
        lambda lab, val: lab.strip().lower() == w,
        lambda lab, val: val.strip().lower() == w,
        lambda lab, val: lab.strip().lower().startswith(w),
        lambda lab, val: w in lab.strip().lower(),
    ):
        hits = [(lab, val) for lab, val in options if test(lab, val)]
        if len(hits) == 1:
            return hits[0][1], ""
        if len(hits) > 1:
            return None, "More than one option matches: " + ", ".join(lab for lab, _ in hits[:10])
    labels = [lab for lab, _ in options if lab.strip()]
    more = f" (+{len(labels) - 40} more)" if len(labels) > 40 else ""
    return None, f"No option matches {wanted!r}. The options are: " + ", ".join(labels[:40]) + more


def parse_element(raw: object) -> Tuple[Optional[int], str]:
    """``(number, text)``: the element number if ``raw`` is one, else the text given."""
    s = str(raw if raw is not None else "").strip()
    m = re.fullmatch(r"\[?\s*#?(\d+)\s*\]?", s)
    if m:
        return int(m.group(1)), ""
    m = re.match(r"\[(\d+)\]", s)  # a pasted line such as: [7] button "Go"
    if m:
        return int(m.group(1)), ""
    return None, s.strip("\"'")


def find_by_label(items: List[dict], text: str) -> Tuple[Optional[int], str]:
    """Resolve an element named by its label instead of its number."""
    t = (text or "").strip().lower()
    els = [it for it in items if it.get("t") == "el"]
    if not t:
        return None, "Give the element's number: the number in brackets in the page view."
    exact = [it for it in els if (it.get("label") or "").lower() == t]
    hits = exact or [it for it in els if t in (it.get("label") or "").lower()]
    if len(hits) == 1:
        return int(hits[0]["ref"]), ""
    if hits:
        return None, "Several elements match; use the number of the one you mean:\n" + "\n".join(
            element_line(it) for it in hits[:8]
        )
    return None, (
        f"No element is labelled {text!r}. Use the number in brackets from the page view "
        "(browser_view shows it)."
    )


_KEYS = {
    "enter": "Enter", "return": "Enter", "esc": "Escape", "escape": "Escape", "tab": "Tab",
    "space": "Space", "spacebar": "Space", "backspace": "Backspace", "delete": "Delete",
    "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight",
    "arrowup": "ArrowUp", "arrowdown": "ArrowDown", "arrowleft": "ArrowLeft",
    "arrowright": "ArrowRight", "pageup": "PageUp", "pagedown": "PageDown", "home": "Home",
    "end": "End",
}  # fmt: skip


def normalize_key(raw: object) -> str:
    s = str(raw or "").strip() or "Enter"
    return _KEYS.get(s.lower().replace(" ", "").replace("_", ""), s)


def _url_allowed(url: str) -> Optional[str]:
    u = (url or "").strip()
    if not u:
        return "browser error: url is empty"
    try:
        p = urlparse(u)
    except Exception as e:  # pragma: no cover - urlparse rarely fails
        return f"browser error: invalid url ({e})"
    if p.scheme not in ("http", "https"):
        return f"browser error: scheme {p.scheme!r} not allowed (only http/https)"
    if not p.netloc:
        return "browser error: missing host in url"
    return None


def _truthy(v: object) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


# --- Browser state, owned by one worker thread ----------------------------------------------
#
# Playwright's sync API must be used from the thread that started it, and the agent calls
# tools from whichever thread runs the turn (each TUI lane has its own). Every browser
# operation is therefore handed to a single worker thread.
#
# There is one browser for the program unless a session names a space of its own
# (``session.browser_space = {"key": ...}``): a host that serves several people gives each
# chat one, so that nobody sees another's pages or cookies. A session that is confined
# (``agentlib.confine``) always gets a browser with no window and no saved profile, whose
# every connection goes through ``agentlib.egress.PublicOnlyProxy``.


class _State:
    def __init__(self) -> None:
        self.pw: Any = None
        self.browser: Any = None  # the browser, when this state started one for itself
        self.context: Any = None
        self.page: Any = None
        self.launched_with: Optional[tuple] = None
        self.next_ref: int = 1
        self.items: List[dict] = []
        self.frames: Dict[int, Any] = {}
        self.title: str = ""
        self.modal: bool = False
        self.messages: List[str] = []
        self.space: dict = {"key": "", "confined": False, "local_pages_port": 0}


_S = _State()  # the state of the space whose job the worker thread is running
_STATES: Dict[str, _State] = {"": _S}
_SHARED: Dict[str, Any] = {"pw": None, "confined_browser": None, "proxy": None}


def _space() -> dict:
    """The browser space of the session calling a tool (read on that session's thread)."""
    try:
        from agentlib.session_context import current_session

        sess = current_session()
    except Exception:
        sess = None
    given = getattr(sess, "browser_space", None) or {}
    confined = bool(getattr(sess, "confine_dir", None))
    return {
        "key": str(given.get("key") or ("confined" if confined else "")),
        "confined": confined,
        "local_pages_port": int(given.get("local_pages_port") or 0),
    }


def _local_page(url: str, space: dict) -> bool:
    """True for a page the host itself serves to this space (``agent_http``'s published pages)."""
    p = urlparse(url)
    port = int(space.get("local_pages_port") or 0)
    return bool(port) and p.scheme == "http" and p.hostname in ("127.0.0.1", "localhost") and p.port == port and p.path.startswith("/p/")
_JOBS: "queue.Queue[tuple]" = queue.Queue()
_WORKER: Optional[threading.Thread] = None
_WORKER_LOCK = threading.Lock()


def _worker_loop() -> None:
    while True:
        fn, box, done = _JOBS.get()
        try:
            box["result"] = fn()
        except BaseException as e:  # noqa: BLE001 - handed back to the caller
            box["error"] = e
        done.set()


def _on_browser_thread(fn: Callable[[], str]) -> str:
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is None or not _WORKER.is_alive():
            _WORKER = threading.Thread(target=_worker_loop, name="agent-browser", daemon=True)
            _WORKER.start()
    box: dict = {}
    done = threading.Event()
    space = _space()

    def job() -> str:
        global _S
        state = _STATES.get(space["key"])
        if state is None:
            state = _STATES[space["key"]] = _State()
        state.space = space
        _S = state
        return fn()

    _JOBS.put((job, box, done))
    done.wait()
    if "error" in box:
        raise box["error"]
    return box["result"]


def _config() -> dict:
    try:
        from agentlib.tools import browser_config

        return browser_config.current()
    except Exception:
        return {"engine": "chromium", "headless": True, "executable": "", "profile_dir": ""}


def _normalize_engine(raw: Optional[str]) -> Tuple[str, Optional[str]]:
    s = ("" if raw is None else str(raw)).strip().lower() or "chromium"
    if s in ("chromium", "chrome", "google-chrome", "brave"):
        return "chromium", None
    if s in ("webkit", "safari", "safari-webkit"):
        return "webkit", None
    return "", f"browser error: unknown engine {raw!r} (use chromium or webkit)"


def _watch_page(page: Any) -> None:
    def on_dialog(dialog: Any) -> None:
        _S.messages.append(f"The page showed a {dialog.type} box: {dialog.message!r}. It was accepted.")
        try:
            dialog.accept()
        except Exception:
            pass

    page.on("dialog", on_dialog)
    page.set_default_timeout(15_000)


def _launch() -> Any:
    from playwright.sync_api import sync_playwright

    cfg = _config()
    confined = bool(_S.space.get("confined"))
    if confined:
        # Never a window on the computer this runs on, never the owner's saved logins.
        cfg = {"engine": "chromium", "headless": True, "executable": "", "profile_dir": ""}
    engine, err = _normalize_engine(str(cfg.get("engine") or ""))
    if err:
        raise ValueError(err)
    headless = bool(cfg.get("headless", True))
    executable = os.path.expanduser(str(cfg.get("executable") or "").strip())
    profile = os.path.expanduser(str(cfg.get("profile_dir") or "").strip())
    key = (engine, headless, executable, profile, confined)
    if _S.page is not None and _S.launched_with == key:
        return _S.page
    _teardown()
    if _SHARED["pw"] is None:
        _SHARED["pw"] = sync_playwright().start()
    pw = _SHARED["pw"]
    kind = pw.chromium if engine == "chromium" else pw.webkit
    opts: dict = {"headless": headless}
    if executable and engine == "chromium":
        if not os.path.isfile(executable):
            _stop_shared_if_unused()
            raise ValueError(f"browser error: browser_executable {executable!r} is not a file")
        opts["executable_path"] = executable
    size = {"width": 1280, "height": 900}
    try:
        if confined:
            browser = None
            context = _confined_browser(pw).new_context(viewport=size)
            page = context.new_page()
        elif profile:
            os.makedirs(profile, exist_ok=True)
            context = kind.launch_persistent_context(profile, viewport=size, **opts)
            browser = None
            page = context.pages[0] if context.pages else context.new_page()
        else:
            browser = kind.launch(**opts)
            context = browser.new_context(viewport=size)
            page = context.new_page()
    except Exception:
        _stop_shared_if_unused()
        raise
    _S.pw, _S.browser, _S.context, _S.page, _S.launched_with = pw, browser, context, page, key
    _S.next_ref, _S.items, _S.frames, _S.messages = 1, [], {}, []
    _watch_page(page)
    return page


def _confined_browser(pw: Any) -> Any:
    """The one browser that confined spaces share, each with a context of its own. It has no
    window, and reaches the network only through a proxy that connects to public addresses."""
    if _SHARED["confined_browser"] is None:
        from agentlib.egress import PublicOnlyProxy

        if _SHARED["proxy"] is None:
            proxy = PublicOnlyProxy(local_port=int(_S.space.get("local_pages_port") or 0))
            proxy.start()
            _SHARED["proxy"] = proxy
        _SHARED["confined_browser"] = pw.chromium.launch(
            headless=True,
            # "<-loopback>": this computer's own addresses go to the proxy too, which refuses them.
            proxy={"server": f"http://127.0.0.1:{_SHARED['proxy'].port}", "bypass": "<-loopback>"},
        )
    return _SHARED["confined_browser"]


def _stop_shared_if_unused() -> List[str]:
    """Stop Playwright (and the browser confined spaces share) once no space has a page."""
    msg: List[str] = []
    if any(st.context is not None for st in _STATES.values()):
        return msg
    for name in ("confined_browser", "pw"):
        thing, _SHARED[name] = _SHARED[name], None
        try:
            if thing is not None:
                thing.close() if name == "confined_browser" else thing.stop()
        except Exception as e:
            msg.append(f"{name} stop: {e}")
    return msg


def _teardown() -> List[str]:
    msg: List[str] = []
    for name, closer in (("context", _S.context), ("browser", _S.browser)):
        try:
            if closer is not None:
                closer.close()
        except Exception as e:
            msg.append(f"{name} close: {e}")
    _S.pw = _S.browser = _S.context = _S.page = None
    _S.launched_with = None
    _S.items, _S.frames, _S.messages = [], {}, []
    msg.extend(_stop_shared_if_unused())
    return msg


def close_space(key: str) -> None:
    """Close the browser of one space and forget it (a host calls this when a chat ends)."""
    if _WORKER is None or not key or key not in _STATES:
        return

    def run() -> str:
        global _S
        state = _STATES.pop(key, None)
        if state is not None:
            _S = state
            _teardown()
        return ""

    done = threading.Event()
    _JOBS.put((run, {}, done))
    done.wait(30)


def _settle(page: Any) -> None:
    """Wait until the page stops changing, for at most about three seconds."""
    try:
        page.wait_for_load_state("domcontentloaded", timeout=10_000)
    except Exception:
        pass
    last = None
    for _ in range(20):
        page.wait_for_timeout(150)
        try:
            now = (page.url, page.evaluate("() => document.body ? document.body.innerText.length : 0"))
        except Exception:
            now = None  # navigating
        if now is not None and now == last:
            return
        last = now


def _adopt_new_tab() -> bool:
    """If the action opened a new tab, switch to it."""
    ctx = _S.context
    if ctx is None:
        return False
    pages = [p for p in ctx.pages if not p.is_closed()]
    if pages and pages[-1] is not _S.page:
        _S.page = pages[-1]
        _watch_page(_S.page)
        return True
    return False


def _walk() -> List[dict]:
    """Read the page (and its embedded frames that hold form controls) into items."""
    page = _S.page
    arg = {
        "next": _S.next_ref, "attr": REF_ATTR, "textMax": TEXT_RUN_CHARS, "labelMax": 70,
        "optionMax": 40, "itemMax": 3000,
    }  # fmt: skip
    got = page.main_frame.evaluate(_WALK_JS, arg)
    items: List[dict] = list(got.get("items") or [])
    frames: Dict[int, Any] = {it["ref"]: page.main_frame for it in items if it.get("t") == "el"}
    next_ref = int(got.get("next") or _S.next_ref)
    if not got.get("modal"):
        for frame in [f for f in page.frames if f is not page.main_frame][:MAX_FRAMES]:
            try:
                if frame.is_detached() or frame.url in ("", "about:blank"):
                    continue
                if not frame.frame_element().is_visible():
                    continue
                sub = frame.evaluate(_WALK_JS, {**arg, "next": next_ref})
            except Exception:
                continue
            sub_items = list(sub.get("items") or [])
            next_ref = int(sub.get("next") or next_ref)
            # Frames of adverts hold only links; a frame worth showing has a control in it.
            if not any(i.get("t") == "el" and i.get("kind") != "link" for i in sub_items):
                continue
            items.append({"t": "text", "text": f"Embedded frame ({urlparse(frame.url).netloc or 'frame'}):"})
            items.extend(sub_items)
            frames.update({i["ref"]: frame for i in sub_items if i.get("t") == "el"})
    _S.next_ref, _S.items, _S.frames = next_ref, items, frames
    _S.title, _S.modal = str(got.get("title") or ""), bool(got.get("modal"))
    return items


def _view(part: int = 1, find: str = "") -> str:
    return render_view(_S.items, title=_S.title, url=_S.page.url, part=part, find=find, modal=_S.modal)


def _take_messages() -> str:
    out = "\n".join(_S.messages)
    _S.messages = []
    return out


def _after_action(
    done: Any, before: List[dict], url_before: str, *, acted: Optional[int] = None, skip_kind: str = ""
) -> str:
    """Report an action: the new page after a navigation, otherwise what changed.

    ``acted`` is the element a fill or select just set: its own new value is not news.
    """
    page = _S.page
    had_dialog = _S.modal
    _settle(page)
    new_tab = _adopt_new_tab()
    if new_tab:
        page = _S.page
        _settle(page)
    after = _walk()
    if callable(done):
        done = done()
    notes = _take_messages()
    head = done + ("\n" + notes if notes else "")
    if new_tab:
        return head + "\nThis opened a new tab, which is now the page in use:\n\n" + _view()
    if page.url != url_before:
        return head + "\nThe browser is now on this page:\n\n" + _view()
    if _S.modal and not had_dialog:
        return head + "\nA dialog opened:\n\n" + _view()
    new, changed, gone = diff_items(before, after)
    changed = [it for it in changed if it.get("ref") != acted and it.get("kind") != (skip_kind or None)]
    if not new and not changed and not gone:
        return head if acted is not None else head + "\nNothing on the page changed."
    if len(new) + len(changed) > DIFF_MAX_ITEMS:
        return head + "\nThe page changed:\n\n" + _view()
    lines = [head]
    if changed:
        lines.append("Now:")
        lines.extend(element_line(it) for it in changed)
    if new:
        lines.append("New on the page:")
        lines.extend(view_lines(new, collapse_links=False))
    if gone:
        lines.append(f"{gone} element{'s' if gone != 1 else ''} from before {'are' if gone != 1 else 'is'} gone.")
    return "\n".join(lines)


def _after_toggle(item: dict, before: List[dict], url_before: str) -> str:
    """Report a click on a radio button or checkbox as the state it is left in.

    The other radio buttons of the group losing their selection is not news, and listing
    them made small models click them again.
    """
    kind = item["kind"]
    name = f"[{item['ref']}] {kind} {_quote(item.get('label') or '')}"

    def done() -> str:
        now = next((it for it in _S.items if it.get("t") == "el" and it.get("ref") == item["ref"]), None)
        if _S.page.url != url_before or now is None:
            return f"Clicked {name}."
        on = bool(now.get("checked"))
        state = ("selected" if on else "not selected") if kind == "radio" else ("checked" if on else "not checked")
        return f"Clicked {name}. It is now {state}."

    return _after_action(done, before, url_before, acted=item["ref"], skip_kind=kind)


def _target(params: dict) -> Tuple[Optional[dict], Optional[Any], str]:
    """``(item, locator, error)`` for the element a call names."""
    if _S.page is None:
        return None, None, _NO_PAGE
    raw = None
    for name in ("element", "ref", "number", "id", "index", "target", "selector"):
        if params.get(name) not in (None, ""):
            raw = params[name]
            break
    if raw is None:
        return None, None, "Say which element: the number in brackets in the page view."
    num, text = parse_element(raw)
    if num is None:
        num, err = find_by_label(_S.items, text)
        if num is None:
            return None, None, err
    item = next((it for it in _S.items if it.get("t") == "el" and it.get("ref") == num), None)
    frame = _S.frames.get(num)
    if item is None or frame is None:
        _walk()
        return None, None, (
            f"There is no element {num} on the page now. The page as it is:\n\n" + _view()
        )
    loc = frame.locator(f'[{REF_ATTR}="{num}"]').first
    try:
        if loc.count() == 0:
            _walk()
            return None, None, (
                f"Element {num} is no longer on the page. The page as it is:\n\n" + _view()
            )
    except Exception:
        pass
    return item, loc, ""


def _refreshed(item: dict) -> str:
    """The element's line as it is after the action."""
    now = next((it for it in _S.items if it.get("t") == "el" and it.get("ref") == item.get("ref")), None)
    return element_line(now or item)


def _guard(tool: str, fn: Callable[[], str]) -> str:
    if not _PLAYWRIGHT_AVAILABLE:
        return f"{tool} error: {_PLAYWRIGHT_INSTALL_HINT}"
    try:
        return _on_browser_thread(fn)
    except ValueError as e:
        return str(e)
    except ImportError:
        return f"{tool} error: {_PLAYWRIGHT_INSTALL_HINT}"
    except Exception as e:
        first = str(e).strip().splitlines()[0] if str(e).strip() else ""
        return f"{tool} error: {type(e).__name__}: {first}"


# --- Tools ----------------------------------------------------------------------------------


def browser_open(params: dict) -> str:
    p = params or {}
    url = str(p.get("url") or "").strip()
    if url and "://" not in url and not url.lower().startswith(("javascript:", "data:", "file:", "about:")):
        url = "https://" + url
    err = _url_allowed(url)
    if err:
        return err
    space = _space()
    if space["confined"] and not _local_page(url, space):
        from agentlib import confine

        why = confine.url_refusal(url)
        if why:
            return f"browser error: {why}"

    def run() -> str:
        page = _launch()
        page.goto(url, wait_until="domcontentloaded", timeout=60_000)
        _settle(page)
        _walk()
        notes = _take_messages()
        return (notes + "\n" if notes else "") + _view()

    return _guard("browser_open", run)


def browser_view(params: dict) -> str:
    p = params or {}

    def run() -> str:
        if _S.page is None:
            return _NO_PAGE
        note = ""
        wait_for = str(p.get("wait_for") or "").strip()
        if wait_for:
            try:
                _S.page.get_by_text(wait_for).first.wait_for(state="visible", timeout=15_000)
            except Exception:
                note = f"[{wait_for!r} did not appear within 15 seconds.]\n"
        _walk()
        try:
            part = int(str(p.get("part") or p.get("page") or 1).strip())
        except ValueError:
            part = 1
        return note + _view(part=part, find=str(p.get("find") or ""))

    return _guard("browser_view", run)


def browser_read(params: dict) -> str:
    p = params or {}

    def run() -> str:
        if _S.page is None:
            return _NO_PAGE
        from agentlib.tools.pagetext import select_passages

        page = _S.page
        text = page.evaluate("() => document.body ? document.body.innerText : ''") or ""
        text = re.sub(r"[ \t]+\n", "\n", re.sub(r"\n{3,}", "\n\n", text)).strip()
        find = str(p.get("find") or "")
        excerpt, cut = select_passages(text, find, READ_CHARS)
        head = f"Page: {page.title() or '(no title)'}\nURL: {page.url}\n\n"
        if not text:
            return head + "(The page shows no text.)"
        if cut:
            excerpt += (
                f"\n\n[Text cut: {len(excerpt)} of {len(text)} characters. "
                'browser_read with find="words" shows the parts about them.]'
            )
        return head + excerpt

    return _guard("browser_read", run)


def _click(loc: Any) -> None:
    try:
        loc.scroll_into_view_if_needed(timeout=3_000)
    except Exception:
        pass
    try:
        loc.click(timeout=8_000)
    except Exception:
        # Covered or hidden (a checkbox behind a styled label): click it from inside the page.
        loc.evaluate("el => el.click()")


def browser_click(params: dict) -> str:
    p = params or {}

    def run() -> str:
        item, loc, err = _target(p)
        if err:
            return err
        if item.get("disabled"):
            return f"{element_line(item)} is disabled and cannot be clicked yet."
        if item.get("kind") in ("dropdown", "multi-select"):
            return (
                f"{element_line(item)}\nThis is a dropdown: choose with browser_select, "
                f'for example element={item["ref"]} option="…".'
            )
        before, url = list(_S.items), _S.page.url
        _click(loc)
        if item.get("kind") in ("radio", "checkbox") and "checked" in item:
            return _after_toggle(item, before, url)
        return _after_action("Clicked " + element_line(item) + ".", before, url)

    return _guard("browser_click", run)


def browser_fill(params: dict) -> str:
    p = params or {}
    text = p.get("text")
    if text is None:
        text = p.get("value")
    text = "" if text is None else str(text)

    def run() -> str:
        item, loc, err = _target(p)
        if err:
            return err
        kind = str(item.get("kind") or "")
        if kind in ("dropdown", "multi-select"):
            return _select(item, loc, text)
        if kind in ("checkbox", "radio"):
            return f"{element_line(item)}\nThis is a {kind}: use browser_click to change it."
        if not re.search(r"field|area|slider", kind):
            return f"{element_line(item)}\nThis cannot be typed into. Fields are shown as 'field' or 'text area'."
        before, url = list(_S.items), _S.page.url
        try:
            loc.fill(text, timeout=8_000)
        except Exception as e:
            first = str(e).strip().splitlines()[0]
            hint = ""
            if "Malformed" in first or kind in ("date field", "time field", "month field", "date-time field"):
                hint = " Dates are written 2026-03-14, times 14:30, months 2026-03."
            return f"browser_fill error: could not fill {element_line(item)}: {first}{hint}"
        done = f"Filled [{item['ref']}] {kind} {_quote(item.get('label') or '')} with {_quote(text)}."
        if _truthy(p.get("submit")):
            loc.press("Enter")
            done += " Pressed Enter."
        return _after_action(done, before, url, acted=item["ref"])

    return _guard("browser_fill", run)


def _select(item: dict, loc: Any, wanted: str) -> str:
    kind = str(item.get("kind") or "")
    if kind not in ("dropdown", "multi-select"):
        return (
            f"{element_line(item)}\nThis is not a standard dropdown. Click it with browser_click, "
            "then click the option that appears."
        )
    options = loc.evaluate(
        "el => Array.from(el.options).map(o => [(o.label || o.text || '').replace(/\\s+/g, ' ').trim(), o.value])"
    )
    value, err = match_option([(str(a), str(b)) for a, b in options], wanted)
    if value is None:
        return f"{element_line(item)}\n{err}"
    before, url = list(_S.items), _S.page.url
    loc.select_option(value=value, timeout=8_000)
    out = _after_action("", before, url, acted=item["ref"])
    return f"Chose in {_refreshed(item).split('; options:')[0]}." + out


def browser_select(params: dict) -> str:
    p = params or {}
    wanted = ""
    for name in ("option", "value", "text", "choice"):
        if p.get(name) not in (None, ""):
            wanted = str(p[name])
            break

    def run() -> str:
        item, loc, err = _target(p)
        if err:
            return err
        return _select(item, loc, wanted)

    return _guard("browser_select", run)


def browser_press(params: dict) -> str:
    p = params or {}
    key = normalize_key(p.get("key"))

    def run() -> str:
        if _S.page is None:
            return _NO_PAGE
        before, url = list(_S.items), _S.page.url
        has_target = any(p.get(n) not in (None, "") for n in ("element", "ref", "number", "selector"))
        if has_target:
            item, loc, err = _target(p)
            if err:
                return err
            loc.press(key, timeout=8_000)
            done = f"Pressed {key} on {element_line(item)}."
        else:
            _S.page.keyboard.press(key)
            done = f"Pressed {key}."
        return _after_action(done, before, url)

    return _guard("browser_press", run)


def browser_back(params: dict) -> str:
    _ = params

    def run() -> str:
        if _S.page is None:
            return _NO_PAGE
        url = _S.page.url
        _S.page.go_back(wait_until="domcontentloaded", timeout=30_000)
        _settle(_S.page)
        _walk()
        if _S.page.url == url:
            return "There is no earlier page to go back to.\n\n" + _view()
        return "Went back.\n\n" + _view()

    return _guard("browser_back", run)


def _reset_browser(reason: str = "") -> str:
    def run() -> str:
        msg = _teardown()
        tail = ("; " + "; ".join(msg)) if msg else ""
        return f"Browser closed. {reason}{tail}".strip()

    if _WORKER is None:
        return f"Browser closed. {reason}".strip()
    return _on_browser_thread(run)


def browser_close(params: dict) -> str:
    _ = params
    return _reset_browser("browser_open starts a new one.")


_ELEMENT = "number shown in brackets in the page view, for example 7"

TOOLSET = {
    "name": "browser",
    "description": (
        "Drive a web browser: open pages, fill in forms, click, choose from dropdowns."
        + ("" if _PLAYWRIGHT_AVAILABLE else " (Playwright not installed; enable will fail until installed.)")
    ),
    "triggers": [
        "browser",
        "web page",
        "website",
        "fill in the form",
        "fill out the form",
        "log in to",
        "sign in to",
        "click the button",
        "playwright",
    ],
    "tools": [
        {
            "id": "browser_open",
            "description": (
                "Open a web page in the browser and show it. The page is shown as text; everything "
                "that can be clicked or filled has a number in brackets, like [7]. Use that number "
                "with browser_click, browser_fill and browser_select. To only read an article, "
                "fetch_page is faster; use the browser when you must type, click or log in."
            ),
            "aliases": ("open url in browser", "navigate browser", "browser_navigate"),
            "params": {"url": "full http(s) URL"},
            "returns": "the page: title, URL, text and numbered elements",
            "repeatable": True,
            "handler": browser_open,
        },
        {
            "id": "browser_click",
            "description": (
                "Click a link, button, checkbox, radio button or tab on the page. "
                "Returns what changed, or the new page if the click led to one."
            ),
            "aliases": ("click element",),
            "params": {"element": _ELEMENT},
            "returns": "what changed on the page, or the new page",
            "repeatable": True,
            "handler": browser_click,
        },
        {
            "id": "browser_fill",
            "description": (
                "Type text into a field or text area, replacing what is there. "
                "Set submit to true to press Enter afterwards (for a search box)."
            ),
            "aliases": ("fill field", "type into field"),
            "params": {
                "element": _ELEMENT,
                "text": "the text to put in the field",
                "submit": "optional: true to press Enter after filling",
            },
            "returns": "what changed on the page, or the new page",
            "repeatable": True,
            "handler": browser_fill,
        },
        {
            "id": "browser_select",
            "description": "Choose an option in a dropdown.",
            "aliases": ("choose option", "select option"),
            "params": {"element": _ELEMENT, "option": "the option to choose, as shown in the page view"},
            "returns": "the dropdown's new value and what changed on the page",
            "repeatable": True,
            "handler": browser_select,
        },
        {
            "id": "browser_view",
            "description": (
                "Show the current page again: its text and numbered elements. Use it when you need "
                "another part of a long page, or to find something on it."
            ),
            "aliases": ("look at page", "browser_snapshot"),
            "params": {
                "find": "optional: show only the lines containing these words",
                "part": "optional: which part of a long page, for example 2",
                "wait_for": "optional: wait until this text appears on the page first",
            },
            "returns": "the page: title, URL, text and numbered elements",
            "repeatable": True,
            "handler": browser_view,
        },
        {
            "id": "browser_read",
            "description": "Read the full text of the current page, without the element numbers.",
            "aliases": ("read page", "page text"),
            "params": {"find": "optional: show the parts of the text about these words"},
            "returns": "the page's text",
            "repeatable": True,
            "handler": browser_read,
        },
        {
            "id": "browser_press",
            "description": "Press a key, such as Enter, Escape, Tab or ArrowDown.",
            "aliases": ("press key",),
            "params": {
                "key": "the key, for example Enter",
                "element": "optional: " + _ELEMENT + "; without it the key goes to the page",
            },
            "returns": "what changed on the page, or the new page",
            "repeatable": True,
            "handler": browser_press,
        },
        {
            "id": "browser_back",
            "description": "Go back to the previous page.",
            "aliases": ("go back",),
            "params": {},
            "returns": "the previous page",
            "repeatable": True,
            "handler": browser_back,
        },
        {
            "id": "browser_close",
            "description": "Close the browser when the work in it is finished.",
            "aliases": ("close browser",),
            "params": {},
            "returns": "confirmation",
            "handler": browser_close,
        },
    ],
}
