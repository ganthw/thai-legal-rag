"""
Snapshot of the accounts/history database (RAG_DB_PATH, default data/app.db)
into a gzipped file, keeping only the newest few. Safe while server.py is
running: it uses SQLite's online-backup API (a consistent copy even in WAL
mode, unlike copying the file), and checks the copy before keeping it.

    python backup_db.py                       # -> data/backups/app-YYYYmmdd-HHMMSS.db.gz
    python backup_db.py --dir DIR --keep 30   # default dir: RAG_BACKUP_DIR or data/backups; keep 14

Restore: stop the server, `gunzip -c <file> > data/app.db`, start it again.
"""
import argparse
import gzip
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import db

DEFAULT_KEEP = 14
PREFIX, SUFFIX = "app-", ".db.gz"


def default_dir():
    return Path(os.environ.get("RAG_BACKUP_DIR") or db.DB_PATH.parent / "backups")


def backup(src, dest_dir, keep=DEFAULT_KEEP):
    """Write one snapshot of `src` into `dest_dir`, prune old ones; returns the new file."""
    src, dest_dir = Path(src), Path(dest_dir)
    if not src.exists():
        raise FileNotFoundError(f"no database at {src}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / f"{PREFIX}{time.strftime('%Y%m%d-%H%M%S')}{SUFFIX}"
    with tempfile.TemporaryDirectory(dir=dest_dir) as tmp:
        copy = Path(tmp) / "app.db"
        source = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True, timeout=30)
        target = sqlite3.connect(copy)
        try:
            source.backup(target)
            ok = target.execute("PRAGMA integrity_check").fetchone()[0]
        finally:
            source.close()
            target.close()
        if ok != "ok":
            raise RuntimeError(f"integrity_check on the copy failed: {ok}")
        partial = out.with_name(out.name + ".part")  # never leave a half-written .db.gz behind
        with open(copy, "rb") as f_in, gzip.open(partial, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        partial.replace(out)
    for old in sorted(dest_dir.glob(f"{PREFIX}*{SUFFIX}"))[:-keep]:
        old.unlink()
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Back up the webapp database")
    parser.add_argument("--dir", type=Path, default=None, help="default: RAG_BACKUP_DIR or data/backups")
    parser.add_argument("--keep", type=int, default=DEFAULT_KEEP, help=f"snapshots to keep (default {DEFAULT_KEEP})")
    args = parser.parse_args(argv)
    if args.keep < 1:
        parser.error("--keep must be at least 1")
    try:
        out = backup(db.DB_PATH, args.dir or default_dir(), args.keep)
    except (OSError, sqlite3.Error, RuntimeError) as e:
        print(f"backup failed: {e}", file=sys.stderr)
        return 1
    print(f"backup: {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
