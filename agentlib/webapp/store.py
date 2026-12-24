"""What ``agent_http`` keeps on disk: the people who may log in, and each person's chats.

Everything lives under one directory given when the server starts::

    ROOT/users.json                    who may log in (no passwords, only salted hashes)
    ROOT/logins.json                   browsers that are logged in (hashes of their tokens)
    ROOT/users/NAME/files/             the person's own files; a member's tools stay in here
    ROOT/users/NAME/memory.md          what the assistant remembers about them
    ROOT/users/NAME/chats/ID/          one chat: meta.json, log.jsonl (what was shown),
                                       context.json (what the model is sent)
    ROOT/users/NAME/chats/ID/images/   pictures sent in that chat
    ROOT/users/NAME/published/SLUG/    a page they have published (see ``pages.py``)
    ROOT/users/NAME/usage.json         how much they used the model, by day
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import threading
import time
from typing import Any, Dict, List, Optional

OWNER = "owner"
MEMBER = "member"
MIN_PASSWORD = 12
_ITERATIONS = 600_000
_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
_ID_RE = re.compile(r"^[a-z0-9]{6,32}$")
_IMAGE_RE = re.compile(r"^[0-9]{8}-[0-9a-f]{6}\.(jpg|png)$")
MAX_IMAGE_BYTES = 4_000_000
LOGIN_DAYS = 60
# Wrong passwords in a row before the account stops accepting tries for a while.
_FREE_TRIES = 5
_MAX_LOCK_SECONDS = 15 * 60


class StoreError(ValueError):
    """Something the caller asked for cannot be done; the text is for the person."""


def _write_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _read_json(path: str, default: Any) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def image_kind(data: bytes) -> Optional[str]:
    """``jpg`` or ``png`` when ``data`` starts as such a file does, else None."""
    if data[:3] == b"\xff\xd8\xff":
        return "jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    return None


def _hash(password: str, salt: bytes, iterations: int) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations).hex()


class Store:
    def __init__(self, root: str, *, iterations: int = _ITERATIONS):
        self.root = os.path.realpath(os.path.expanduser(root))
        os.makedirs(self.root, exist_ok=True)
        try:
            os.chmod(self.root, 0o700)
        except OSError:
            pass
        self._iterations = int(iterations)
        self._lock = threading.RLock()
        self._fails: Dict[str, List[float]] = {}  # name -> [wrong tries in a row, locked until]
        # A hash to spend the same time on a name nobody has.
        self._dummy_salt = secrets.token_bytes(16)
        self._dummy = _hash("x", self._dummy_salt, self._iterations)

    # --- people ---------------------------------------------------------------------------

    def _users_path(self) -> str:
        return os.path.join(self.root, "users.json")

    def users(self) -> Dict[str, dict]:
        data = _read_json(self._users_path(), {})
        u = data.get("users") if isinstance(data, dict) else None
        return u if isinstance(u, dict) else {}

    def user(self, name: str) -> Optional[dict]:
        rec = self.users().get(name)
        return dict(rec, name=name) if isinstance(rec, dict) else None

    @staticmethod
    def check_name(name: str) -> str:
        n = (name or "").strip().lower()
        if not _NAME_RE.match(n):
            raise StoreError("A name is 1 to 32 characters: lower-case letters, digits, - and _, starting with a letter.")
        return n

    @staticmethod
    def check_password(password: str) -> None:
        if len(password or "") < MIN_PASSWORD:
            raise StoreError(f"The password must be at least {MIN_PASSWORD} characters. Several words in a row work well.")

    def set_user(self, name: str, password: Optional[str], *, role: Optional[str] = None, directory: Optional[str] = None) -> dict:
        """Add a person, or change the password, role or directory of one who exists."""
        name = self.check_name(name)
        with self._lock:
            users = self.users()
            rec = dict(users.get(name) or {})
            if not rec and password is None:
                raise StoreError(f"There is no user {name!r}.")
            if password is not None:
                self.check_password(password)
                salt = secrets.token_bytes(16)
                rec.update(salt=salt.hex(), hash=_hash(password, salt, self._iterations), iterations=self._iterations)
            if role is not None:
                if role not in (OWNER, MEMBER):
                    raise StoreError("The role is owner or member.")
                rec["role"] = role
            rec.setdefault("role", MEMBER)
            if directory is not None:
                rec["dir"] = os.path.abspath(os.path.expanduser(directory)) if directory else ""
            users[name] = rec
            _write_json(self._users_path(), {"users": users})
            for sub in ("files", "chats", "published"):
                os.makedirs(os.path.join(self.user_dir(name), sub), exist_ok=True)
            if password is not None:
                self.logout_everywhere(name)
            self._fails.pop(name, None)
            return dict(rec, name=name)

    def remove_user(self, name: str) -> None:
        """Stop ``name`` logging in. Their files stay where they are."""
        with self._lock:
            users = self.users()
            if name not in users:
                raise StoreError(f"There is no user {name!r}.")
            del users[name]
            _write_json(self._users_path(), {"users": users})
            self.logout_everywhere(name)

    def user_dir(self, name: str) -> str:
        return os.path.join(self.root, "users", self.check_name(name))

    def files_dir(self, name: str) -> str:
        """Where the person's tools start: their ``files`` folder, or the directory an owner was given."""
        rec = self.user(name) or {}
        d = str(rec.get("dir") or "").strip()
        if d and rec.get("role") == OWNER:
            return d
        return os.path.join(self.user_dir(name), "files")

    def memory_path(self, name: str) -> str:
        return os.path.join(self.user_dir(name), "memory.md")

    # --- logging in -----------------------------------------------------------------------

    def locked_for(self, name: str) -> int:
        """Seconds until ``name`` may try a password again (0: now)."""
        with self._lock:
            f = self._fails.get(name)
            return max(0, int(f[1] - time.time() + 0.999)) if f else 0

    def check_login(self, name: str, password: str) -> Optional[dict]:
        """The user record when the password is right. Wrong tries in a row lock the name for a while."""
        name = (name or "").strip().lower()
        if self.locked_for(name):
            return None
        rec = self.user(name) if _NAME_RE.match(name) else None
        if rec and rec.get("hash") and rec.get("salt"):
            got = _hash(password or "", bytes.fromhex(rec["salt"]), int(rec.get("iterations") or self._iterations))
            ok = hmac.compare_digest(got, str(rec["hash"]))
        else:
            hmac.compare_digest(_hash(password or "", self._dummy_salt, self._iterations), self._dummy)
            ok = False
        with self._lock:
            if ok:
                self._fails.pop(name, None)
                return rec
            if len(self._fails) > 10000:
                self._fails.clear()
            f = self._fails.setdefault(name, [0, 0.0])
            f[0] += 1
            if f[0] >= _FREE_TRIES:
                f[1] = time.time() + min(_MAX_LOCK_SECONDS, 30 * 2 ** (f[0] - _FREE_TRIES))
        return None

    def _logins_path(self) -> str:
        return os.path.join(self.root, "logins.json")

    def _logins(self) -> Dict[str, dict]:
        data = _read_json(self._logins_path(), {})
        now = time.time()
        return {k: v for k, v in data.items() if isinstance(v, dict) and float(v.get("until") or 0) > now}

    def new_login(self, name: str) -> str:
        """A token for a browser that has just logged in. Only its hash is kept."""
        token = secrets.token_urlsafe(32)
        with self._lock:
            logins = self._logins()
            logins[hashlib.sha256(token.encode()).hexdigest()] = {"user": name, "until": time.time() + LOGIN_DAYS * 86400}
            _write_json(self._logins_path(), logins)
        return token

    def login_user(self, token: str) -> Optional[dict]:
        if not token:
            return None
        rec = self._logins().get(hashlib.sha256(token.encode()).hexdigest())
        return self.user(str(rec.get("user"))) if rec else None

    def end_login(self, token: str) -> None:
        with self._lock:
            logins = self._logins()
            if logins.pop(hashlib.sha256((token or "").encode()).hexdigest(), None) is not None:
                _write_json(self._logins_path(), logins)

    def logout_everywhere(self, name: str) -> None:
        with self._lock:
            logins = self._logins()
            kept = {k: v for k, v in logins.items() if v.get("user") != name}
            if len(kept) != len(logins):
                _write_json(self._logins_path(), kept)

    # --- chats ----------------------------------------------------------------------------

    def chat_dir(self, name: str, chat_id: str) -> str:
        if not _ID_RE.match(chat_id or ""):
            raise StoreError("No such chat.")
        return os.path.join(self.user_dir(name), "chats", chat_id)

    def new_chat(self, name: str, title: str = "") -> dict:
        chat_id = secrets.token_hex(6)
        now = time.time()
        meta = {"id": chat_id, "title": title or "New chat", "created": now, "updated": now, "titled": False}
        _write_json(os.path.join(self.chat_dir(name, chat_id), "meta.json"), meta)
        return meta

    def chat_meta(self, name: str, chat_id: str) -> Optional[dict]:
        meta = _read_json(os.path.join(self.chat_dir(name, chat_id), "meta.json"), None)
        return meta if isinstance(meta, dict) else None

    def save_meta(self, name: str, meta: dict) -> None:
        _write_json(os.path.join(self.chat_dir(name, meta["id"]), "meta.json"), meta)

    def chats(self, name: str) -> List[dict]:
        base = os.path.join(self.user_dir(name), "chats")
        out = []
        try:
            ids = os.listdir(base)
        except OSError:
            ids = []
        for cid in ids:
            if _ID_RE.match(cid):
                meta = self.chat_meta(name, cid)
                if meta:
                    out.append(meta)
        out.sort(key=lambda m: -float(m.get("updated") or 0))
        return out

    def delete_chat(self, name: str, chat_id: str) -> None:
        shutil.rmtree(self.chat_dir(name, chat_id), ignore_errors=True)

    def append_log(self, name: str, chat_id: str, entry: dict) -> None:
        path = os.path.join(self.chat_dir(name, chat_id), "log.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def read_log(self, name: str, chat_id: str) -> List[dict]:
        path = os.path.join(self.chat_dir(name, chat_id), "log.jsonl")
        out: List[dict] = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(row, dict):
                        out.append(row)
        except OSError:
            pass
        return out

    def context_path(self, name: str, chat_id: str) -> str:
        return os.path.join(self.chat_dir(name, chat_id), "context.json")

    # --- pictures sent in a chat ----------------------------------------------------------

    def save_image(self, name: str, chat_id: str, data: bytes) -> str:
        """Keep a picture sent in a chat, and a copy in the person's ``uploads`` folder so
        that it can be used in a page. Returns its file name."""
        kind = image_kind(data)
        if kind is None:
            raise StoreError("That is not a picture this can take (JPEG or PNG).")
        if len(data) > MAX_IMAGE_BYTES:
            raise StoreError("That picture is too large.")
        fname = f"{time.strftime('%Y%m%d')}-{secrets.token_hex(3)}.{kind}"
        for folder in (os.path.join(self.chat_dir(name, chat_id), "images"), os.path.join(self.files_dir(name), "uploads")):
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, fname), "wb") as f:
                f.write(data)
        return fname

    def image_path(self, name: str, chat_id: str, fname: str) -> Optional[str]:
        if not _IMAGE_RE.match(fname or ""):
            return None
        path = os.path.join(self.chat_dir(name, chat_id), "images", fname)
        return path if os.path.isfile(path) else None

    # --- how much the model was used ------------------------------------------------------

    def count(self, name: str, what: str) -> None:
        """Add one to today's count of ``what`` (``requests``, ``page_asks``) for ``name``."""
        path = os.path.join(self.user_dir(name), "usage.json")
        with self._lock:
            data = _read_json(path, {})
            if not isinstance(data, dict):
                data = {}
            day = data.setdefault(time.strftime("%Y-%m-%d"), {})
            day[what] = int(day.get(what) or 0) + 1
            for old in sorted(data)[:-60]:
                del data[old]
            try:
                _write_json(path, data)
            except OSError:
                pass

    def usage_today(self, name: str) -> dict:
        data = _read_json(os.path.join(self.user_dir(name), "usage.json"), {})
        day = data.get(time.strftime("%Y-%m-%d")) if isinstance(data, dict) else None
        return day if isinstance(day, dict) else {}
