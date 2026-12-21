"""SQLite storage: users (username + password), login tokens, finished sessions."""
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime

DB = str(Path(__file__).resolve().parent.parent / "speakeasy.db")
USERNAME_RE = re.compile(r"^[a-z0-9_]{3,20}$")
TOKEN_TTL = 30 * 24 * 3600
ITERATIONS = 200_000


@contextmanager
def _db():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    c.executescript("""
        CREATE TABLE IF NOT EXISTS users(
            username TEXT PRIMARY KEY, salt BLOB, pw_hash BLOB, created REAL,
            assistant_name TEXT DEFAULT 'Buddy', voice TEXT DEFAULT 'en-US-AriaNeural');
        CREATE TABLE IF NOT EXISTS tokens(
            token_hash TEXT PRIMARY KEY, username TEXT, created REAL);
        CREATE TABLE IF NOT EXISTS sessions(
            id TEXT PRIMARY KEY, username TEXT, created REAL, day TEXT, field TEXT,
            score INTEGER, minutes INTEGER, report TEXT);
        CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(username, created);
    """)
    try:
        yield c
        c.commit()
    finally:
        c.close()


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITERATIONS)


# ---------- users ----------
def create_user(username, password):
    username = username.strip().lower()
    if not USERNAME_RE.match(username):
        raise ValueError("Username must be 3-20 characters: letters, numbers or underscore.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")
    salt = secrets.token_bytes(16)
    try:
        with _db() as c:
            c.execute("INSERT INTO users(username, salt, pw_hash, created) VALUES (?,?,?,?)",
                      (username, salt, _hash(password, salt), time.time()))
    except sqlite3.IntegrityError:
        raise ValueError("That username is taken.")
    return username


def verify_user(username, password):
    username = username.strip().lower()
    with _db() as c:
        row = c.execute("SELECT salt, pw_hash FROM users WHERE username=?", (username,)).fetchone()
    salt = row["salt"] if row else b"\0" * 16          # same work whether or not the user exists
    digest = _hash(password, salt)
    return bool(row) and hmac.compare_digest(digest, row["pw_hash"])


def get_user(username):
    with _db() as c:
        row = c.execute("SELECT username, assistant_name, voice FROM users WHERE username=?",
                        (username,)).fetchone()
    return dict(row) if row else None


def set_prefs(username, assistant_name, voice):
    with _db() as c:
        c.execute("UPDATE users SET assistant_name=?, voice=? WHERE username=?",
                  (assistant_name, voice, username))


# ---------- login tokens ----------
def _th(token):
    return hashlib.sha256(token.encode()).hexdigest()


def new_token(username):
    token = secrets.token_urlsafe(32)
    with _db() as c:
        c.execute("INSERT INTO tokens VALUES (?,?,?)", (_th(token), username, time.time()))
    return token


def user_for_token(token):
    with _db() as c:
        row = c.execute("SELECT username, created FROM tokens WHERE token_hash=?", (_th(token),)).fetchone()
    if not row or time.time() - row["created"] > TOKEN_TTL:
        return None
    return row["username"]


def delete_token(token):
    with _db() as c:
        c.execute("DELETE FROM tokens WHERE token_hash=?", (_th(token),))


# ---------- sessions ----------
def save_session(username, sid, field, score, minutes, report, created=None):
    created = created or time.time()
    day = datetime.fromtimestamp(created).strftime("%Y-%m-%d")
    with _db() as c:
        c.execute("INSERT OR REPLACE INTO sessions VALUES (?,?,?,?,?,?,?,?)",
                  (sid, username, created, day, field, score, minutes, json.dumps(report)))


def list_sessions(username):
    with _db() as c:
        rows = c.execute("SELECT * FROM sessions WHERE username=? ORDER BY created", (username,)).fetchall()
    return [{"id": r["id"], "created": r["created"], "day": r["day"], "field": r["field"],
             "score": r["score"], "minutes": r["minutes"], "report": json.loads(r["report"])} for r in rows]


def get_report(username, sid):
    with _db() as c:
        row = c.execute("SELECT report FROM sessions WHERE id=? AND username=?", (sid, username)).fetchone()
    return json.loads(row["report"]) if row else None