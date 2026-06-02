"""
SQLite-backed tracker for ingest run history and per-source article counts.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from ingestion.models import IngestStats


class IngestTracker:
    _CREATE_RUNS = """
    CREATE TABLE IF NOT EXISTS ingest_runs (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        started_at       REAL    NOT NULL,
        completed_at     REAL,
        articles_fetched INTEGER DEFAULT 0,
        chunks_stored    INTEGER DEFAULT 0
    )
    """
    _CREATE_SOURCES = """
    CREATE TABLE IF NOT EXISTS source_counts (
        source       TEXT    PRIMARY KEY,
        count        INTEGER NOT NULL DEFAULT 0,
        last_updated REAL    NOT NULL
    )
    """

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(self._CREATE_RUNS)
        self._conn.execute(self._CREATE_SOURCES)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def start_run(self) -> int:
        """Insert a new run row, return its id."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO ingest_runs (started_at) VALUES (?)", (time.time(),)
            )
            self._conn.commit()
            return cur.lastrowid  # type: ignore[return-value]

    def complete_run(self, run_id: int, articles: int, chunks: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE ingest_runs SET completed_at=?, articles_fetched=?, chunks_stored=? WHERE id=?",
                (time.time(), articles, chunks, run_id),
            )
            self._conn.commit()

    def increment_source_count(self, source: str, count: int) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO source_counts (source, count, last_updated)
                VALUES (?, ?, ?)
                ON CONFLICT(source) DO UPDATE SET
                    count = count + excluded.count,
                    last_updated = excluded.last_updated
                """,
                (source, count, now),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_last_run(self) -> dict | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT started_at, completed_at, articles_fetched, chunks_stored "
                "FROM ingest_runs ORDER BY id DESC LIMIT 1"
            )
            row = cur.fetchone()
        if row is None:
            return None
        return {
            "started_at": row[0],
            "completed_at": row[1],
            "articles_fetched": row[2],
            "chunks_stored": row[3],
        }

    def get_source_counts(self) -> dict[str, int]:
        with self._lock:
            cur = self._conn.execute("SELECT source, count FROM source_counts")
            return {row[0]: row[1] for row in cur.fetchall()}

    def build_stats(self, total_chunks: int) -> IngestStats:
        last_run = self.get_last_run()
        return IngestStats(
            total_chunks=total_chunks,
            total_articles=sum(self.get_source_counts().values()),
            last_ingest_at=last_run["completed_at"] if last_run else None,
            sources_breakdown=self.get_source_counts(),
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
