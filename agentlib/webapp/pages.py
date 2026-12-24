"""Pages people publish from ``agent_http``: a copy of a folder of theirs, served at ``/p/SLUG/``.

A page is a snapshot: publishing copies the folder, and later changes to the folder show only
when it is published again (the address stays the same). Each page also has a little saved
data of its own, which the page reads and writes through ``/p/agent.js``.

    ROOT/users/NAME/published/SLUG/page.json    whose it is, its title, where it was copied from
    ROOT/users/NAME/published/SLUG/site/        the files that are served
    ROOT/users/NAME/published/SLUG/data.json    what the page has saved

The address is the only thing that protects a page: anyone who has it can open the page.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

from agentlib.webapp.store import Store, StoreError, _read_json, _write_json

MAX_FILES = 200
MAX_BYTES = 25_000_000
MAX_DATA_BYTES = 256_000
MAX_KEY = 64
ASKS_PER_HOUR = 60  # one page
PERSON_ASKS_FACTOR = 3  # all of one person's pages together: this many times as much

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_UPLOAD_RE = re.compile(r"uploads/([0-9]{8}-[0-9a-f]{6}\.(?:jpg|png))")
_KEY_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,%d}$" % MAX_KEY)

# What a page may be made of, and how each kind is served. Anything else is left out of the copy.
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/plain; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".pdf": "application/pdf",
    ".webmanifest": "application/manifest+json",
}


def _inside(path: str, root: str) -> bool:
    real, base = os.path.realpath(path), os.path.realpath(root)
    return real == base or real.startswith(base.rstrip(os.sep) + os.sep)


def _title_of(index_path: str) -> str:
    try:
        with open(index_path, "r", encoding="utf-8", errors="replace") as f:
            m = re.search(r"<title[^>]*>(.*?)</title>", f.read(20000), re.I | re.S)
    except OSError:
        return ""
    return " ".join(m.group(1).split())[:80] if m else ""


class Pages:
    def __init__(self, store: Store, *, asks_per_hour: int = ASKS_PER_HOUR):
        self.store = store
        self.asks_per_hour = max(0, int(asks_per_hour))
        self._lock = threading.RLock()
        self._owner_of: Dict[str, str] = {}  # slug -> user name
        self._scanned = 0.0
        self._asks: Dict[str, Deque[float]] = {}  # slug -> times of its asks in the last hour

    # --- where things are -------------------------------------------------------------------

    def _base(self, user: str) -> str:
        return os.path.join(self.store.user_dir(user), "published")

    def _dir(self, user: str, slug: str) -> str:
        return os.path.join(self._base(user), slug)

    def _scan(self) -> None:
        found: Dict[str, str] = {}
        for user in self.store.users():
            try:
                names = os.listdir(self._base(user))
            except OSError:
                continue
            for slug in names:
                if _SLUG_RE.match(slug) and os.path.isfile(os.path.join(self._base(user), slug, "page.json")):
                    found[slug] = user
        self._owner_of = found
        self._scanned = time.time()

    def find(self, slug: str) -> Optional[dict]:
        """The page at ``slug`` (its ``page.json`` and ``user``), or None."""
        if not _SLUG_RE.match(slug or ""):
            return None
        with self._lock:
            user = self._owner_of.get(slug)
            if user is None and time.time() - self._scanned > 2:
                self._scan()
                user = self._owner_of.get(slug)
        if user is None:
            return None
        meta = _read_json(os.path.join(self._dir(user, slug), "page.json"), None)
        if not isinstance(meta, dict):
            with self._lock:
                self._owner_of.pop(slug, None)
            return None
        return dict(meta, slug=slug, user=user)

    def list(self, user: str) -> List[dict]:
        out = []
        try:
            names = os.listdir(self._base(user))
        except OSError:
            names = []
        for slug in names:
            meta = _read_json(os.path.join(self._base(user), slug, "page.json"), None) if _SLUG_RE.match(slug) else None
            if isinstance(meta, dict):
                out.append(dict(meta, slug=slug, user=user, asks_this_hour=len(self._recent(slug))))
        out.sort(key=lambda m: -float(m.get("updated") or 0))
        return out

    # --- publishing and deleting --------------------------------------------------------------

    def publish(self, user: str, files_root: str, source: str, title: str = "") -> dict:
        """Copy ``source`` (a folder with an ``index.html``, or one HTML file) and serve the copy.

        ``source`` is inside ``files_root``, the person's own folder. Publishing the same
        source again replaces the copy and keeps the address and the saved data.
        """
        src = source if os.path.isabs(source) else os.path.join(files_root, source)
        if not _inside(src, files_root):
            raise StoreError(f"{source!r} is outside your folder; only your own files can be published.")
        src = os.path.realpath(src)
        one_file = os.path.isfile(src)
        if one_file and os.path.splitext(src)[1].lower() not in (".html", ".htm"):
            raise StoreError("Publish a folder that has an index.html in it, or one .html file.")
        if not one_file and not os.path.isfile(os.path.join(src, "index.html")):
            raise StoreError(f"There is no index.html in {source!r}. A page is a folder with an index.html in it.")
        rel = os.path.relpath(src, os.path.realpath(files_root))
        with self._lock:
            old = next((p for p in self.list(user) if p.get("source") == rel), None)
            if old:
                slug = old["slug"]
            else:
                stem = os.path.splitext(os.path.basename(src))[0] if one_file else os.path.basename(src)
                word = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")[:24] or "page"
                slug = f"{word}-{secrets.token_hex(8)}"
            base = self._dir(user, slug)
            new = os.path.join(base, "site.new")
            shutil.rmtree(new, ignore_errors=True)
            os.makedirs(new)
            try:
                left_out = self._copy(src, new, one_file)
            except StoreError:
                shutil.rmtree(new if old else base, ignore_errors=True)
                raise
            self._copy_uploads(os.path.realpath(files_root), new)
            site = os.path.join(base, "site")
            shutil.rmtree(site, ignore_errors=True)
            os.replace(new, site)
            now = time.time()
            meta = {
                "title": " ".join((title or "").split())[:80] or _title_of(os.path.join(site, "index.html")) or rel,
                "source": rel,
                "created": (old or {}).get("created") or now,
                "updated": now,
            }
            _write_json(os.path.join(base, "page.json"), meta)
            self._owner_of[slug] = user
        return dict(meta, slug=slug, user=user, left_out=left_out)

    @staticmethod
    def _copy(src: str, dest: str, one_file: bool) -> List[str]:
        """Copy the page's files. Returns the names left out because of their kind."""
        if one_file:
            if os.path.getsize(src) > MAX_BYTES:
                raise StoreError("That file is too large to publish.")
            shutil.copyfile(src, os.path.join(dest, "index.html"))
            return []
        left_out: List[str] = []
        count = total = 0
        for folder, dirs, files in os.walk(src):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not os.path.islink(os.path.join(folder, d)))
            for name in sorted(files):
                path = os.path.join(folder, name)
                rel = os.path.relpath(path, src)
                if name.startswith(".") or os.path.islink(path):
                    continue
                if os.path.splitext(name)[1].lower() not in TYPES:
                    left_out.append(rel)
                    continue
                count += 1
                total += os.path.getsize(path)
                if count > MAX_FILES or total > MAX_BYTES:
                    raise StoreError(
                        f"That folder is too large to publish (at most {MAX_FILES} files and {MAX_BYTES // 1_000_000} MB)."
                    )
                target = os.path.join(dest, rel)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copyfile(path, target)
        return left_out

    @staticmethod
    def _copy_uploads(files_root: str, dest: str) -> None:
        """Pictures the person sent in a chat (``uploads/NAME``) that the page's HTML names go
        into the copy too, so ``<img src="uploads/NAME">`` works wherever the page's folder is."""
        wanted = set()
        for folder, _dirs, files in os.walk(dest):
            for name in files:
                if name.lower().endswith((".html", ".htm", ".css", ".js")):
                    try:
                        with open(os.path.join(folder, name), "r", encoding="utf-8", errors="replace") as f:
                            wanted.update(m.group(1) for m in _UPLOAD_RE.finditer(f.read(2_000_000)))
                    except OSError:
                        pass
        for name in sorted(wanted)[:40]:
            src = os.path.join(files_root, "uploads", name)
            target = os.path.join(dest, "uploads", name)
            if os.path.isfile(src) and not os.path.islink(src) and not os.path.exists(target):
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copyfile(src, target)

    def delete(self, user: str, slug: str) -> bool:
        """Stop serving the page and delete its copy and saved data. The person's own files stay."""
        meta = self.find(slug)
        if meta is None or meta["user"] != user:
            return False
        with self._lock:
            shutil.rmtree(self._dir(user, slug), ignore_errors=True)
            self._owner_of.pop(slug, None)
            self._asks.pop(slug, None)
        return True

    # --- serving ------------------------------------------------------------------------------

    def file(self, meta: dict, rel: str) -> Optional[Tuple[str, str]]:
        """``(path on disk, content type)`` of a file of the page, or None."""
        site = os.path.join(self._dir(meta["user"], meta["slug"]), "site")
        rel = rel.lstrip("/")
        if not rel or rel.endswith("/"):
            rel += "index.html"
        if any(part.startswith(".") for part in rel.split("/")):
            return None
        path = os.path.join(site, *rel.split("/"))
        if os.path.isdir(path):
            path = os.path.join(path, "index.html")
        ctype = TYPES.get(os.path.splitext(path)[1].lower())
        if ctype is None or not _inside(path, site) or not os.path.isfile(path):
            return None
        return path, ctype

    # --- what a page saves --------------------------------------------------------------------

    def _data_path(self, meta: dict) -> str:
        return os.path.join(self._dir(meta["user"], meta["slug"]), "data.json")

    def data_get(self, meta: dict, key: str) -> Any:
        if not _KEY_RE.match(key or ""):
            raise StoreError("A key is 1 to 64 letters, digits, and _ . : -")
        return _read_json(self._data_path(meta), {}).get(key)

    def data_set(self, meta: dict, key: str, value: Any) -> None:
        if not _KEY_RE.match(key or ""):
            raise StoreError("A key is 1 to 64 letters, digits, and _ . : -")
        with self._lock:
            data = _read_json(self._data_path(meta), {})
            if not isinstance(data, dict):
                data = {}
            if value is None:
                data.pop(key, None)
            else:
                data[key] = value
            if len(json.dumps(data, ensure_ascii=False).encode("utf-8")) > MAX_DATA_BYTES:
                raise StoreError(f"This page can save at most {MAX_DATA_BYTES // 1000} KB in all.")
            _write_json(self._data_path(meta), data)

    # --- how much a page may ask the model ----------------------------------------------------

    def _recent(self, slug: str) -> Deque[float]:
        with self._lock:
            times = self._asks.setdefault(slug, deque())
            cut = time.time() - 3600
            while times and times[0] < cut:
                times.popleft()
            return times

    def take_ask(self, meta: dict) -> Optional[str]:
        """Count one question from the page. Returns why not, when it has asked too much."""
        with self._lock:
            mine = self._recent(meta["slug"])
            if len(mine) >= self.asks_per_hour:
                return "This page has asked as much as it may for now. Try again in a while."
            everyone = sum(len(self._recent(p["slug"])) for p in self.list(meta["user"]))
            if everyone >= self.asks_per_hour * PERSON_ASKS_FACTOR:
                return "These pages have asked as much as they may for now. Try again in a while."
            mine.append(time.time())
        self.store.count(meta["user"], "page_asks")
        return None
