"""
SQLite storage for the webui: accounts + login sessions, each account's
comparison-run history (the comparison dashboard) and chats (the chat page),
case files (uploaded documents' extracted text, chunked and embedded -- the
uploaded files themselves are never kept), plus one row per LLM call
(llm_usage: who, which feature, tokens, time) for a future admin view of
users and token usage.

One file (data/app.db), stdlib only. Every call opens its own short-lived
connection, which keeps it safe under ThreadingHTTPServer without sharing a
connection across threads. Passwords are stored as salted PBKDF2-SHA256.

Schema changes are ADDITIVE ONLY: new tables, new indexes, new columns that
are nullable or have a DEFAULT. Never drop, rename or retype a column, and
never change what an existing column means. All releases share one app.db
(~/shared on the server), so the release before -- what `deploy.sh rollback`
goes back to -- must still work on a database the newer one has touched.
The version lives in `PRAGMA user_version` (SCHEMA_VERSION here):
- a new table or index: add it to SCHEMA (CREATE ... IF NOT EXISTS) -- that is
  all, old databases get it on the next start;
- a new column: add it to SCHEMA's CREATE TABLE *and* as an ALTER TABLE ...
  ADD COLUMN in MIGRATIONS under the next number, and bump SCHEMA_VERSION.
A fresh database is made from SCHEMA directly at SCHEMA_VERSION; an older one
runs the missing MIGRATIONS in order, each in its own transaction.
"""
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from pathlib import Path

# RAG_DB_PATH puts it elsewhere, e.g. on a server's persistent volume.
DB_PATH = Path(os.environ.get("RAG_DB_PATH") or Path(__file__).resolve().parent / "data" / "app.db")

SESSION_TTL_SEC = 30 * 24 * 3600
PBKDF2_ITERATIONS = 200_000
USERNAME_MIN, USERNAME_MAX = 3, 32
PASSWORD_MIN = 6
COMPARE_LIST_LIMIT = 200
CHAT_TITLE_MAX = 80
CASE_TITLE_MAX = 120
# A document's progress: queued -> extracting / ocr -> embedding -> ready (or error)
DOC_DONE_STATES = ("ready", "error")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    pw_salt TEXT NOT NULL,
    pw_hash TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS compare_runs (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    model TEXT NOT NULL,
    prompt TEXT NOT NULL,
    filters TEXT,
    results TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS compare_runs_user_ts ON compare_runs(user_id, ts DESC);
CREATE TABLE IF NOT EXISTS chats (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    settings TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS chats_user_updated ON chats(user_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY,
    chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    meta TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS chat_messages_chat ON chat_messages(chat_id, id);
CREATE TABLE IF NOT EXISTS llm_usage (
    id INTEGER PRIMARY KEY,
    user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at REAL NOT NULL,
    source TEXT NOT NULL,
    model TEXT,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    elapsed_sec REAL
);
CREATE INDEX IF NOT EXISTS llm_usage_created ON llm_usage(created_at);
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS cases_user_updated ON cases(user_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS case_documents (
    id INTEGER PRIMARY KEY,
    case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    kind TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0,
    detail TEXT,
    pages INTEGER,
    ocr_pages INTEGER,
    chars INTEGER,
    error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS case_documents_case ON case_documents(case_id, id);
CREATE TABLE IF NOT EXISTS case_chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES case_documents(id) ON DELETE CASCADE,
    case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    page INTEGER,
    text TEXT NOT NULL,
    dense BLOB NOT NULL,
    sparse TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS case_chunks_case ON case_chunks(case_id, document_id, seq);
CREATE TABLE IF NOT EXISTS case_analyses (
    case_id INTEGER PRIMARY KEY REFERENCES cases(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    content TEXT NOT NULL,
    meta TEXT
);
"""

# 1 = the schema of v2.0.x (databases from before user_version existed read 0
# and become 1 without changes: SCHEMA's IF NOT EXISTS already fills them in).
SCHEMA_VERSION = 1
# version -> SQL that takes a database from version-1 to version. Additive only.
MIGRATIONS = {
    # 2: "ALTER TABLE chats ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0;",
}

DOC_COLUMNS = ("id, filename, kind, size_bytes, status, progress, detail, pages, ocr_pages, chars, error, "
               "created_at, updated_at")


def _dumps(obj):
    return None if obj is None else json.dumps(obj, ensure_ascii=False)


def _loads(text):
    return None if text is None else json.loads(text)


def _hash_password(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), PBKDF2_ITERATIONS).hex()


def validate_credentials(username, password):
    """Normalized username, or ValueError with a message the UI can show."""
    if not isinstance(username, str) or not isinstance(password, str):
        raise ValueError("ต้องระบุชื่อผู้ใช้และรหัสผ่าน")
    username = username.strip()
    if not USERNAME_MIN <= len(username) <= USERNAME_MAX or any(ch.isspace() for ch in username):
        raise ValueError(f"ชื่อผู้ใช้ต้องยาว {USERNAME_MIN}-{USERNAME_MAX} ตัวอักษรและไม่มีช่องว่าง")
    if len(password) < PASSWORD_MIN:
        raise ValueError(f"รหัสผ่านต้องยาวอย่างน้อย {PASSWORD_MIN} ตัวอักษร")
    return username


class Store:
    def __init__(self, path=DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            self.schema_version = _upgrade(conn)

    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return _Closing(conn)

    def ping(self):
        """Raises if the database can't be opened or read (used by /api/health)."""
        with self._connect() as conn:
            conn.execute("SELECT COUNT(*) FROM users").fetchone()

    # ---- accounts / sessions ----

    def create_user(self, username, password):
        username = validate_credentials(username, password)
        salt = secrets.token_hex(16)
        try:
            with self._connect() as conn:
                cur = conn.execute("INSERT INTO users (username, pw_salt, pw_hash, created_at) VALUES (?, ?, ?, ?)",
                                   (username, salt, _hash_password(password, salt), time.time()))
                return {"id": cur.lastrowid, "username": username}
        except sqlite3.IntegrityError:
            raise ValueError("ชื่อผู้ใช้นี้มีคนใช้แล้ว") from None

    def verify_user(self, username, password):
        """The user dict when the password matches, else None."""
        if not isinstance(username, str) or not isinstance(password, str):
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT id, username, pw_salt, pw_hash FROM users WHERE username = ?",
                               (username.strip(),)).fetchone()
        if row is None or not hmac.compare_digest(_hash_password(password, row["pw_salt"]), row["pw_hash"]):
            return None
        return {"id": row["id"], "username": row["username"]}

    def list_users(self):
        with self._connect() as conn:
            rows = conn.execute("SELECT id, username, created_at FROM users ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def set_password(self, username, password):
        """New password for an existing user (also logs them out everywhere).
        False when there's no such user; ValueError for a too-short password."""
        username = validate_credentials(username, password)
        salt = secrets.token_hex(16)
        with self._connect() as conn:
            row = conn.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
            if row is None:
                return False
            conn.execute("UPDATE users SET pw_salt = ?, pw_hash = ? WHERE id = ?",
                         (salt, _hash_password(password, salt), row["id"]))
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (row["id"],))
        return True

    def create_session(self, user_id):
        token = secrets.token_urlsafe(32)
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE expires_at < ?", (time.time(),))
            conn.execute("INSERT INTO sessions (token, user_id, expires_at) VALUES (?, ?, ?)",
                         (token, user_id, time.time() + SESSION_TTL_SEC))
        return token

    def user_for_session(self, token):
        if not token:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT u.id, u.username FROM sessions s JOIN users u ON u.id = s.user_id "
                               "WHERE s.token = ? AND s.expires_at > ?", (token, time.time())).fetchone()
        return dict(row) if row else None

    def delete_session(self, token):
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))

    # ---- comparison-run history ----

    def add_compare_run(self, user_id, run, ts=None):
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO compare_runs (user_id, ts, model, prompt, filters, results) VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, ts or time.time(), run["model"], run["prompt"], _dumps(run.get("filters")),
                 _dumps(run["results"])))
            return cur.lastrowid

    def list_compare_runs(self, user_id, limit=COMPARE_LIST_LIMIT):
        """Newest first, full entries (the UI restores a run without another request)."""
        with self._connect() as conn:
            rows = conn.execute("SELECT id, ts, model, prompt, filters, results FROM compare_runs "
                                "WHERE user_id = ? ORDER BY ts DESC, id DESC LIMIT ?", (user_id, limit)).fetchall()
        return [self._run_row(r) for r in rows]

    @staticmethod
    def _run_row(r):
        return {"id": r["id"], "ts": r["ts"], "model": r["model"], "prompt": r["prompt"],
                "filters": _loads(r["filters"]), "results": _loads(r["results"])}

    def delete_compare_run(self, user_id, run_id):
        with self._connect() as conn:
            return conn.execute("DELETE FROM compare_runs WHERE id = ? AND user_id = ?",
                                (run_id, user_id)).rowcount > 0

    def clear_compare_runs(self, user_id):
        with self._connect() as conn:
            conn.execute("DELETE FROM compare_runs WHERE user_id = ?", (user_id,))

    # ---- chats ----

    def create_chat(self, user_id, title, settings=None):
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute("INSERT INTO chats (user_id, title, settings, created_at, updated_at) "
                               "VALUES (?, ?, ?, ?, ?)", (user_id, title[:CHAT_TITLE_MAX], _dumps(settings), now, now))
            return self.get_chat(user_id, cur.lastrowid, conn=conn, with_messages=False)

    def list_chats(self, user_id):
        with self._connect() as conn:
            rows = conn.execute("SELECT id, title, created_at, updated_at FROM chats WHERE user_id = ? "
                                "ORDER BY updated_at DESC, id DESC", (user_id,)).fetchall()
        return [dict(r) for r in rows]

    def get_chat(self, user_id, chat_id, conn=None, with_messages=True):
        """The chat (with its messages, oldest first) if it belongs to user_id, else None."""
        if conn is None:
            with self._connect() as conn:
                return self.get_chat(user_id, chat_id, conn=conn, with_messages=with_messages)
        row = conn.execute("SELECT id, title, settings, created_at, updated_at FROM chats WHERE id = ? AND user_id = ?",
                           (chat_id, user_id)).fetchone()
        if row is None:
            return None
        chat = dict(row)
        chat["settings"] = _loads(chat["settings"])
        if with_messages:
            msgs = conn.execute("SELECT id, role, content, meta, created_at FROM chat_messages WHERE chat_id = ? "
                                "ORDER BY id", (chat_id,)).fetchall()
            chat["messages"] = [dict(m, meta=_loads(m["meta"])) for m in msgs]
        return chat

    def update_chat(self, user_id, chat_id, title=None, settings=None):
        sets, args = [], []
        if title is not None:
            sets.append("title = ?")
            args.append(title[:CHAT_TITLE_MAX])
        if settings is not None:
            sets.append("settings = ?")
            args.append(_dumps(settings))
        if not sets:
            return self.get_chat(user_id, chat_id, with_messages=False) is not None
        with self._connect() as conn:
            return conn.execute(f"UPDATE chats SET {', '.join(sets)} WHERE id = ? AND user_id = ?",
                                (*args, chat_id, user_id)).rowcount > 0

    def delete_chat(self, user_id, chat_id):
        with self._connect() as conn:
            return conn.execute("DELETE FROM chats WHERE id = ? AND user_id = ?", (chat_id, user_id)).rowcount > 0

    def add_message(self, chat_id, role, content, meta=None):
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute("INSERT INTO chat_messages (chat_id, role, content, meta, created_at) "
                               "VALUES (?, ?, ?, ?, ?)", (chat_id, role, content, _dumps(meta), now))
            conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
            return {"id": cur.lastrowid, "role": role, "content": content, "meta": meta, "created_at": now}

    # ---- case files (uploaded documents) ----

    def create_case(self, user_id, title):
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute("INSERT INTO cases (user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                               (user_id, title[:CASE_TITLE_MAX], now, now))
            return self.get_case(user_id, cur.lastrowid, conn=conn)

    def list_cases(self, user_id):
        """Newest first, with how many documents each holds and how many are still processing."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT c.id, c.title, c.created_at, c.updated_at, COUNT(d.id) AS documents, "
                "SUM(CASE WHEN d.status NOT IN ('ready', 'error') THEN 1 ELSE 0 END) AS processing "
                "FROM cases c LEFT JOIN case_documents d ON d.case_id = c.id WHERE c.user_id = ? "
                "GROUP BY c.id ORDER BY c.updated_at DESC, c.id DESC", (user_id,)).fetchall()
        return [dict(r, processing=r["processing"] or 0) for r in rows]

    def get_case(self, user_id, case_id, conn=None):
        """The case with its documents (oldest first) if it belongs to user_id, else None."""
        if conn is None:
            with self._connect() as conn:
                return self.get_case(user_id, case_id, conn=conn)
        row = conn.execute("SELECT id, title, created_at, updated_at FROM cases WHERE id = ? AND user_id = ?",
                           (case_id, user_id)).fetchone()
        if row is None:
            return None
        docs = conn.execute(f"SELECT {DOC_COLUMNS} FROM case_documents WHERE case_id = ? ORDER BY id",
                            (case_id,)).fetchall()
        return dict(row, documents=[dict(d) for d in docs])

    def rename_case(self, user_id, case_id, title):
        with self._connect() as conn:
            return conn.execute("UPDATE cases SET title = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                                (title[:CASE_TITLE_MAX], time.time(), case_id, user_id)).rowcount > 0

    def delete_case(self, user_id, case_id):
        """Drops the case with every document's text and index."""
        with self._connect() as conn:
            return conn.execute("DELETE FROM cases WHERE id = ? AND user_id = ?", (case_id, user_id)).rowcount > 0

    def add_document(self, case_id, filename, kind, size_bytes):
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute("INSERT INTO case_documents (case_id, filename, kind, size_bytes, status, progress, "
                               "created_at, updated_at) VALUES (?, ?, ?, ?, 'queued', 0, ?, ?)",
                               (case_id, filename, kind, size_bytes, now, now))
            conn.execute("UPDATE cases SET updated_at = ? WHERE id = ?", (now, case_id))
            return dict(conn.execute(f"SELECT {DOC_COLUMNS} FROM case_documents WHERE id = ?",
                                     (cur.lastrowid,)).fetchone())

    def update_document(self, doc_id, **fields):
        """Progress from the processing job: any of status, progress, detail,
        pages, ocr_pages, chars, error. False when the document was deleted
        meanwhile (the job then stops)."""
        unknown = set(fields) - {"status", "progress", "detail", "pages", "ocr_pages", "chars", "error"}
        if unknown:
            raise ValueError(f"unknown document fields: {sorted(unknown)}")
        sets = [f"{k} = ?" for k in fields] + ["updated_at = ?"]
        with self._connect() as conn:
            return conn.execute(f"UPDATE case_documents SET {', '.join(sets)} WHERE id = ?",
                                (*fields.values(), time.time(), doc_id)).rowcount > 0

    def delete_document(self, user_id, case_id, doc_id):
        with self._connect() as conn:
            return conn.execute("DELETE FROM case_documents WHERE id = ? AND case_id = ? AND case_id IN "
                                "(SELECT id FROM cases WHERE user_id = ?)", (doc_id, case_id, user_id)).rowcount > 0

    def add_chunks(self, doc_id, case_id, chunks):
        """chunks: [{seq, page, text, dense (float32 bytes), sparse ({token_id: weight})}].
        False (nothing stored) when the document was deleted meanwhile."""
        with self._connect() as conn:
            if conn.execute("SELECT 1 FROM case_documents WHERE id = ?", (doc_id,)).fetchone() is None:
                return False
            conn.executemany("INSERT INTO case_chunks (document_id, case_id, seq, page, text, dense, sparse) "
                             "VALUES (?, ?, ?, ?, ?, ?, ?)",
                             [(doc_id, case_id, c["seq"], c.get("page"), c["text"], c["dense"],
                               json.dumps(c["sparse"])) for c in chunks])
            return True

    def case_chunks(self, user_id, case_id):
        """Every chunk of the case's ready documents, for searching it:
        [{id, document_id, filename, seq, page, text, dense (bytes), sparse (dict)}]."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT k.id, k.document_id, d.filename, k.seq, k.page, k.text, k.dense, k.sparse "
                "FROM case_chunks k JOIN case_documents d ON d.id = k.document_id JOIN cases c ON c.id = k.case_id "
                "WHERE k.case_id = ? AND c.user_id = ? AND d.status = 'ready' ORDER BY k.document_id, k.seq",
                (case_id, user_id)).fetchall()
        return [dict(r, sparse={int(t): w for t, w in json.loads(r["sparse"]).items()}) for r in rows]

    def case_texts(self, user_id, case_id):
        """The text of every chunk of the case's ready documents, in reading
        order, without the vectors: [{document_id, filename, seq, page, text}]."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT k.document_id, d.filename, k.seq, k.page, k.text "
                "FROM case_chunks k JOIN case_documents d ON d.id = k.document_id JOIN cases c ON c.id = k.case_id "
                "WHERE k.case_id = ? AND c.user_id = ? AND d.status = 'ready' ORDER BY k.document_id, k.seq",
                (case_id, user_id)).fetchall()
        return [dict(r) for r in rows]

    def save_case_analysis(self, case_id, content, meta):
        """The case's comparison with precedents; a newer one replaces it.
        False when the case was deleted meanwhile."""
        with self._connect() as conn:
            if conn.execute("SELECT 1 FROM cases WHERE id = ?", (case_id,)).fetchone() is None:
                return False
            conn.execute("INSERT OR REPLACE INTO case_analyses (case_id, created_at, content, meta) VALUES (?, ?, ?, ?)",
                         (case_id, time.time(), content, _dumps(meta)))
            return True

    def get_case_analysis(self, user_id, case_id):
        """{created_at, content, meta} of the case's latest analysis, or None."""
        with self._connect() as conn:
            row = conn.execute("SELECT a.created_at, a.content, a.meta FROM case_analyses a "
                               "JOIN cases c ON c.id = a.case_id WHERE a.case_id = ? AND c.user_id = ?",
                               (case_id, user_id)).fetchone()
        return None if row is None else {"created_at": row["created_at"], "content": row["content"],
                                         "meta": _loads(row["meta"])}

    def fail_unfinished_documents(self, message):
        """At startup: documents a restart interrupted can't resume (their
        upload is gone), so they end as errors. Returns how many."""
        with self._connect() as conn:
            return conn.execute("UPDATE case_documents SET status = 'error', error = ?, updated_at = ? "
                                "WHERE status NOT IN (?, ?)", (message, time.time(), *DOC_DONE_STATES)).rowcount

    # ---- usage stats ----

    def record_llm_usage(self, user_id, source, model, prompt_tokens, completion_tokens, elapsed_sec=None):
        with self._connect() as conn:
            conn.execute("INSERT INTO llm_usage (user_id, created_at, source, model, prompt_tokens, "
                         "completion_tokens, elapsed_sec) VALUES (?, ?, ?, ?, ?, ?, ?)",
                         (user_id, time.time(), source, model, int(prompt_tokens or 0),
                          int(completion_tokens or 0), elapsed_sec))

    def usage_summary(self, since=0.0):
        """Totals since a time (seconds): registered users, users who called
        the LLM, calls and tokens -- overall and per source."""
        with self._connect() as conn:
            users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            total = conn.execute("SELECT COUNT(DISTINCT user_id), COUNT(*), COALESCE(SUM(prompt_tokens), 0), "
                                 "COALESCE(SUM(completion_tokens), 0) FROM llm_usage WHERE created_at >= ?",
                                 (since,)).fetchone()
            rows = conn.execute("SELECT source, COUNT(*), SUM(prompt_tokens), SUM(completion_tokens) "
                                "FROM llm_usage WHERE created_at >= ? GROUP BY source ORDER BY source",
                                (since,)).fetchall()
        return {"users": users, "active_users": total[0], "calls": total[1], "prompt_tokens": total[2],
                "completion_tokens": total[3],
                "by_source": {r[0]: {"calls": r[1], "prompt_tokens": r[2], "completion_tokens": r[3]}
                              for r in rows}}


def _upgrade(conn):
    """Bring the database to SCHEMA_VERSION (see the module docstring) and
    return the version it is at afterwards."""
    have = conn.execute("PRAGMA user_version").fetchone()[0]
    fresh = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'users'").fetchone() is None
    if fresh:
        conn.executescript(f"BEGIN; {SCHEMA}\nPRAGMA user_version = {SCHEMA_VERSION}; COMMIT;")
        return SCHEMA_VERSION
    if have > SCHEMA_VERSION:
        # A newer release has added to it and this one was rolled back to.
        # Additive changes leave everything this code uses in place, so carry
        # on -- and leave the version alone for when the newer one returns.
        print(f"[db] database schema v{have} is newer than this release's v{SCHEMA_VERSION}; "
              "using it as is (schema changes are additive)", flush=True)
        conn.executescript(SCHEMA)
        return have
    for version in range(have + 1, SCHEMA_VERSION + 1):
        conn.executescript(f"BEGIN; {MIGRATIONS.get(version, '')}\nPRAGMA user_version = {version}; COMMIT;")
    conn.executescript(SCHEMA)  # tables/indexes added since, without a version bump
    return SCHEMA_VERSION


class _Closing:
    """sqlite3's own context manager commits/rolls back but never closes;
    this does both, so each Store call really is one short-lived connection."""

    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self.conn

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.conn.commit()
            else:
                self.conn.rollback()
        finally:
            self.conn.close()
