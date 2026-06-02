"""
SQLite-backed URL deduplicator.

Prevents re-fetching and re-indexing of already-seen article URLs.
Thread-safe via an internal lock (APScheduler runs jobs in threads).
"""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path


class Deduplicator:
    """Persistent, thread-safe store of seen article URLs."""

    _CREATE_TABLE = """
    CREATE TABLE IF NOT EXISTS seen_urls (
        url      TEXT PRIMARY KEY,
        seen_at  REAL NOT NULL
    )
    """
    _CREATE_INDEX = "CREATE INDEX IF NOT EXISTS idx_seen_at ON seen_urls(seen_at)"

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(self._CREATE_TABLE)
        self._conn.execute(self._CREATE_INDEX)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def is_seen(self, url: str) -> bool:
        with self._lock:
            cur = self._conn.execute("SELECT 1 FROM seen_urls WHERE url = ?", (url,))
            return cur.fetchone() is not None

    def filter_new(self, urls: list[str]) -> list[str]:
        """Return only URLs not yet seen (preserves order)."""
        if not urls:
            return []
        with self._lock:
            placeholders = ",".join("?" * len(urls))
            cur = self._conn.execute(
                f"SELECT url FROM seen_urls WHERE url IN ({placeholders})", urls
            )
            seen = {row[0] for row in cur.fetchall()}
        return [u for u in urls if u not in seen]

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def mark_seen(self, url: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO seen_urls (url, seen_at) VALUES (?, ?)",
                (url, time.time()),
            )
            self._conn.commit()

    def mark_seen_batch(self, urls: list[str]) -> None:
        if not urls:
            return
        now = time.time()
        rows = [(u, now) for u in urls]
        with self._lock:
            self._conn.executemany(
                "INSERT OR IGNORE INTO seen_urls (url, seen_at) VALUES (?, ?)", rows
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def prune_older_than(self, cutoff_timestamp: float) -> int:
        """Delete URLs seen before cutoff_timestamp. Returns count deleted."""
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM seen_urls WHERE seen_at < ?", (cutoff_timestamp,)
            )
            self._conn.commit()
            return cur.rowcount

    def prune_days(self, days: int = 30) -> int:
        cutoff = time.time() - days * 86400
        return self.prune_older_than(cutoff)

    def count(self) -> int:
        with self._lock:
            cur = self._conn.execute("SELECT COUNT(*) FROM seen_urls")
            return cur.fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
