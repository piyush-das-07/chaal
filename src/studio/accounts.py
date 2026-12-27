"""Local accounts for one shared, loopback-only Match Studio library."""

import hashlib
import re
import secrets
import sqlite3
from contextlib import closing
from http.cookies import CookieError, SimpleCookie
from threading import Lock
from time import monotonic


class Accounts:
    def __init__(self, root):
        self.path = root / "data/studio/accounts.sqlite3"
        self.lock = Lock()
        self.sessions = {}
        self.failures = []

    def token(self, headers):
        cookie = SimpleCookie()
        try:
            cookie.load(headers.get("Cookie", ""))
        except CookieError:
            return ""
        entry = cookie.get(f"chaal_{headers['Host'].split(':')[-1]}")
        return entry.value if entry else ""

    def active(self, headers):
        with self.lock:
            return self.sessions.get(self.token(headers), 0) > monotonic()

    def authenticate(self, action, payload, headers):
        with self.lock:
            old = self.token(headers)
            now = monotonic()
            if action == "logout":
                self.sessions.pop(old, None)
                return 200, "", ""
            self.failures = [t for t in self.failures if t > now - 60]
            if len(self.failures) >= 10:
                return 429, "Please wait a minute before trying again.", None
            name = payload.get("username")
            password = payload.get("password")
            if not isinstance(name, str) or not re.fullmatch(
                r"[a-zA-Z0-9_.-]{3,40}", name
            ):
                return (
                    400,
                    "Use 3–40 letters, numbers, dots, underscores or hyphens.",
                    None,
                )
            if not isinstance(password, str) or not 12 <= len(password) <= 128:
                return 400, "Use a password with 12–128 characters.", None
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS users "
                    "(name TEXT PRIMARY KEY COLLATE NOCASE, salt BLOB, digest BLOB)"
                )
                row = db.execute(
                    "SELECT salt, digest FROM users WHERE name=?", (name,)
                ).fetchone()
                salt = row[0] if row else secrets.token_bytes(16)
                digest = hashlib.scrypt(
                    password.encode(), salt=salt, n=2**15, r=8, p=3, maxmem=64 << 20
                )
                if action == "signup" and not row:
                    db.execute("INSERT INTO users VALUES (?,?,?)", (name, salt, digest))
                elif (
                    action == "signup"
                    or not row
                    or not secrets.compare_digest(row[1], digest)
                ):
                    self.failures.append(now)
                    message = (
                        "Username already taken."
                        if action == "signup"
                        else "Incorrect username or password."
                    )
                    return 401, message, None
            self.sessions.pop(old, None)
            self.sessions = {k: v for k, v in self.sessions.items() if v > now}
            token = secrets.token_urlsafe(32)
            self.sessions[token] = now + 8 * 3600
            return 200, "", token
