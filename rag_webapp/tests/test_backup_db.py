"""
Unit tests for backup_db.py: the snapshot holds the same data, old snapshots
are pruned, and a missing database is an error. Uses throwaway files only.

Run from rag_webapp/:
    python -m unittest discover -s tests -v
"""
import gzip
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["RAG_ENV_FILE"] = os.devnull
import backup_db  # noqa: E402
import db  # noqa: E402


class BackupTest(unittest.TestCase):
    def setUp(self):
        fast_hash = patch("db.PBKDF2_ITERATIONS", 1000)
        fast_hash.start()
        self.addCleanup(fast_hash.stop)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.src = self.tmp / "app.db"
        self.store = db.Store(self.src)
        self.store.create_user("alice", "secret1")

    def restore(self, gz):
        out = self.tmp / "restored.db"
        out.write_bytes(gzip.decompress(gz.read_bytes()))
        return out

    def test_snapshot_has_the_data(self):
        out = backup_db.backup(self.src, self.tmp / "backups")
        self.assertTrue(out.name.startswith("app-") and out.name.endswith(".db.gz"))
        restored = db.Store(self.restore(out))
        self.assertEqual([u["username"] for u in restored.list_users()], ["alice"])
        self.assertIsNotNone(restored.verify_user("alice", "secret1"))

    def test_snapshot_includes_uncheckpointed_wal_writes(self):
        holder = sqlite3.connect(self.src)  # an open reader stops the WAL being checkpointed away
        self.addCleanup(holder.close)
        holder.execute("SELECT 1 FROM users").fetchall()
        self.store.create_user("bob", "secret2")
        out = backup_db.backup(self.src, self.tmp / "backups")
        names = [u["username"] for u in db.Store(self.restore(out)).list_users()]
        self.assertEqual(sorted(names), ["alice", "bob"])

    def test_keeps_only_the_newest(self):
        dest = self.tmp / "backups"
        dest.mkdir()
        for day in ("20261001", "20261002", "20261003"):
            (dest / f"app-{day}-030000.db.gz").write_bytes(b"old")
        (dest / "unrelated.txt").write_text("keep me")
        out = backup_db.backup(self.src, dest, keep=2)
        left = sorted(p.name for p in dest.iterdir())
        self.assertEqual(left, ["app-20261003-030000.db.gz", out.name, "unrelated.txt"])

    def test_missing_database_fails(self):
        with self.assertRaises(FileNotFoundError):
            backup_db.backup(self.tmp / "nope.db", self.tmp / "backups")
        self.assertFalse((self.tmp / "nope.db").exists())  # read-only open must not create it


if __name__ == "__main__":
    unittest.main()
