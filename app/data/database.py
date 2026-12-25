"""SQLite database access: connection management and schema."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_VERSION = 2

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS projects (
    project_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    source_path TEXT NOT NULL,
    source_filename TEXT NOT NULL DEFAULT '',
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    duration_seconds REAL,
    media_type TEXT NOT NULL DEFAULT '',
    audio_cache_path TEXT NOT NULL DEFAULT '',
    model_id TEXT NOT NULL DEFAULT '',
    model_revision TEXT,
    language_mode TEXT NOT NULL DEFAULT 'darija_multilingual',
    detected_language TEXT,
    app_version TEXT NOT NULL DEFAULT '',
    settings_json TEXT NOT NULL DEFAULT '{}',
    raw_transcript TEXT NOT NULL DEFAULT '',
    edited_transcript TEXT,
    transcription_elapsed_seconds REAL,
    transcript_edited_at TEXT
);

CREATE TABLE IF NOT EXISTS segments (
    project_id TEXT NOT NULL,
    segment_id INTEGER NOT NULL,
    start_seconds REAL,
    end_seconds REAL,
    raw_text TEXT NOT NULL DEFAULT '',
    edited_text TEXT NOT NULL DEFAULT '',
    speaker_id TEXT,
    edited INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (project_id, segment_id),
    FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_projects_updated ON projects(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_segments_project ON segments(project_id);
CREATE TABLE IF NOT EXISTS transcription_runs (
    project_id TEXT PRIMARY KEY REFERENCES projects(project_id) ON DELETE CASCADE,
    source_fingerprint TEXT NOT NULL,
    settings_signature TEXT NOT NULL,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS transcription_chunks (
    project_id TEXT NOT NULL REFERENCES transcription_runs(project_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    start_seconds REAL NOT NULL,
    end_seconds REAL NOT NULL,
    result_json TEXT NOT NULL,
    PRIMARY KEY (project_id, chunk_index)
);
"""


class Database:
    """Thin SQLite wrapper. Creates schema lazily via :meth:`initialize`."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # The connection is shared between the GUI thread (autosave) and the
        # single background worker (extract/transcribe -> persist). All access
        # is serialized through ``self.lock``.
        self.lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")

    def initialize(self) -> None:
        with self.lock:
            with self._conn:
                self._conn.executescript(_SCHEMA_SQL)
                self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self.lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def close(self) -> None:
        with self.lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
