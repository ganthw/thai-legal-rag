"""
Unit tests for the database schema version (db.SCHEMA_VERSION / MIGRATIONS /
PRAGMA user_version): fresh databases, databases from before user_version,
migrations running once and in order, and a database left newer by a release
that was rolled back. Uses throwaway files only.

Run from rag_webapp/:
    python -m unittest discover -s tests -v
"""
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["RAG_ENV_FILE"] = os.devnull
import db  # noqa: E402


def user_version(path):
    conn = sqlite3.connect(path)
    try:
        return conn.execute("PRAGMA user_version").fetchone()[0]
    finally:
        conn.close()


def columns(path, table):
    conn = sqlite3.connect(path)
    try:
        return [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
    finally:
        conn.close()


class SchemaVersionTest(unittest.TestCase):
    def setUp(self):
        fast_hash = patch("db.PBKDF2_ITERATIONS", 1000)
        fast_hash.start()
        self.addCleanup(fast_hash.stop)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "app.db"

    def test_fresh_database_starts_at_the_current_version(self):
        store = db.Store(self.path)
        self.assertEqual(store.schema_version, db.SCHEMA_VERSION)
        self.assertEqual(user_version(self.path), db.SCHEMA_VERSION)

    def test_database_from_before_user_version_is_marked_without_losing_data(self):
        # what production had up to v2.0.1: the tables, user_version 0
        conn = sqlite3.connect(self.path)
        conn.executescript(db.SCHEMA)
        conn.close()
        self.assertEqual(user_version(self.path), 0)
        db.Store(self.path).create_user("alice", "secret1")
        self.assertEqual(user_version(self.path), db.SCHEMA_VERSION)
        self.assertIsNotNone(db.Store(self.path).verify_user("alice", "secret1"))

    def test_older_database_gets_missing_tables(self):
        conn = sqlite3.connect(self.path)
        conn.executescript(db.SCHEMA.split("CREATE TABLE IF NOT EXISTS cases")[0])  # before case files existed
        conn.close()
        db.Store(self.path)
        conn = sqlite3.connect(self.path)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        conn.close()
        self.assertTrue({"cases", "case_documents", "case_chunks", "case_analyses"} <= tables)

    def test_migrations_run_once_in_order_and_keep_rows(self):
        store = db.Store(self.path)
        user = store.create_user("bob", "secret1")
        store.create_chat(user["id"], "old chat", None)
        migrations = {
            db.SCHEMA_VERSION + 1: "ALTER TABLE chats ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0;",
            db.SCHEMA_VERSION + 2: "CREATE INDEX IF NOT EXISTS chats_pinned ON chats(pinned);",
        }
        with patch("db.SCHEMA_VERSION", db.SCHEMA_VERSION + 2), patch("db.MIGRATIONS", migrations):
            upgraded = db.Store(self.path)
            self.assertEqual(upgraded.schema_version, db.SCHEMA_VERSION)
            self.assertEqual(user_version(self.path), db.SCHEMA_VERSION)
            db.Store(self.path)  # opening again must not re-run ALTER TABLE (it would fail)
            self.assertIn("pinned", columns(self.path, "chats"))
            self.assertEqual(len(upgraded.list_chats(user["id"])), 1)

    def test_failed_migration_leaves_database_at_the_last_good_version(self):
        db.Store(self.path)
        start = user_version(self.path)
        migrations = {
            start + 1: "ALTER TABLE chats ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0;",
            start + 2: "ALTER TABLE no_such_table ADD COLUMN x INTEGER;",
        }
        with patch("db.SCHEMA_VERSION", start + 2), patch("db.MIGRATIONS", migrations):
            with self.assertRaises(sqlite3.OperationalError):
                db.Store(self.path)
        self.assertEqual(user_version(self.path), start + 1)
        self.assertIn("pinned", columns(self.path, "chats"))

    def test_database_newer_than_the_release_is_used_as_is(self):
        # after `deploy.sh rollback`: the newer release added a column and bumped the version
        db.Store(self.path)
        conn = sqlite3.connect(self.path)
        conn.executescript(f"ALTER TABLE chats ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0;"
                           f"PRAGMA user_version = {db.SCHEMA_VERSION + 3};")
        conn.close()
        with patch("builtins.print"):
            store = db.Store(self.path)
        self.assertEqual(store.schema_version, db.SCHEMA_VERSION + 3)
        self.assertEqual(user_version(self.path), db.SCHEMA_VERSION + 3)  # not lowered
        user = store.create_user("carol", "secret1")
        store.create_chat(user["id"], "works", None)
        self.assertEqual(len(store.list_chats(user["id"])), 1)


if __name__ == "__main__":
    unittest.main()
