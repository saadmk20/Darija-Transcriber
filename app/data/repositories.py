"""Repositories for projects and transcript segments."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from app.data.database import Database
from app.models.project import Project
from app.models.transcript import Transcript, TranscriptSegment


@dataclass(frozen=True)
class ProjectSummary:
    project_id: str
    source_filename: str
    source_path: str
    created_at: str
    updated_at: str
    has_transcript: bool
    is_edited: bool
    model_id: str


class ProjectRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    # ------------------------------------------------------------------ write
    def save(self, project: Project) -> None:
        """Insert or update a project and replace its segments atomically."""
        segments = project.transcript.segments
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO projects (
                    project_id, created_at, updated_at, source_path, source_filename,
                    file_size_bytes, duration_seconds, media_type, audio_cache_path,
                    model_id, model_revision, language_mode, detected_language,
                    app_version, settings_json, raw_transcript, edited_transcript,
                    transcription_elapsed_seconds, transcript_edited_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    source_path = excluded.source_path,
                    source_filename = excluded.source_filename,
                    file_size_bytes = excluded.file_size_bytes,
                    duration_seconds = excluded.duration_seconds,
                    media_type = excluded.media_type,
                    audio_cache_path = excluded.audio_cache_path,
                    model_id = excluded.model_id,
                    model_revision = excluded.model_revision,
                    language_mode = excluded.language_mode,
                    detected_language = excluded.detected_language,
                    app_version = excluded.app_version,
                    settings_json = excluded.settings_json,
                    raw_transcript = excluded.raw_transcript,
                    edited_transcript = excluded.edited_transcript,
                    transcription_elapsed_seconds = excluded.transcription_elapsed_seconds,
                    transcript_edited_at = excluded.transcript_edited_at
                """,
                (
                    project.project_id,
                    project.created_at,
                    project.updated_at,
                    project.source_path,
                    project.source_filename,
                    int(project.file_size_bytes or 0),
                    project.duration_seconds,
                    project.media_type,
                    project.audio_cache_path,
                    project.model_id,
                    project.model_revision,
                    project.language_mode,
                    project.detected_language,
                    project.app_version,
                    json.dumps(project.settings or {}, ensure_ascii=False, sort_keys=True),
                    project.transcript.raw_transcript,
                    project.transcript.edited_transcript,
                    project.transcription_elapsed_seconds,
                    project.transcript_edited_at,
                ),
            )
            conn.execute("DELETE FROM segments WHERE project_id = ?", (project.project_id,))
            conn.executemany(
                """
                INSERT INTO segments (
                    project_id, segment_id, start_seconds, end_seconds,
                    raw_text, edited_text, speaker_id, edited
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        project.project_id,
                        seg.id,
                        seg.start_seconds,
                        seg.end_seconds,
                        seg.raw_text if seg.raw_text is not None else seg.text,
                        seg.text,
                        seg.speaker_id,
                        1 if seg.edited else 0,
                    )
                    for seg in segments
                ],
            )

    def delete(self, project_id: str) -> bool:
        with self.db.transaction() as conn:
            cur = conn.execute("DELETE FROM projects WHERE project_id = ?", (project_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------- read
    def exists(self, project_id: str) -> bool:
        with self.db.lock:
            row = self.db.connection.execute(
                "SELECT 1 FROM projects WHERE project_id = ?", (project_id,)
            ).fetchone()
            return row is not None

    def get(self, project_id: str) -> Project | None:
        with self.db.lock:
            row = self.db.connection.execute(
                "SELECT * FROM projects WHERE project_id = ?", (project_id,)
            ).fetchone()
            if row is None:
                return None
            seg_rows = self.db.connection.execute(
                "SELECT * FROM segments WHERE project_id = ? ORDER BY segment_id ASC",
                (project_id,),
            ).fetchall()
            return self._row_to_project(row, seg_rows)

    def list_summaries(self) -> list[ProjectSummary]:
        with self.db.lock:
            rows = self.db.connection.execute(
                """
                SELECT project_id, source_filename, source_path, created_at, updated_at,
                       raw_transcript, edited_transcript, model_id
                FROM projects
                ORDER BY updated_at DESC, rowid DESC
                """
            ).fetchall()
        summaries: list[ProjectSummary] = []
        for row in rows:
            raw = row["raw_transcript"] or ""
            edited = row["edited_transcript"]
            summaries.append(
                ProjectSummary(
                    project_id=row["project_id"],
                    source_filename=row["source_filename"] or "",
                    source_path=row["source_path"] or "",
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    has_transcript=bool(raw.strip()),
                    is_edited=edited is not None and edited != raw,
                    model_id=row["model_id"] or "",
                )
            )
        return summaries

    def _row_to_project(self, row: sqlite3.Row, seg_rows: list[sqlite3.Row]) -> Project:
        try:
            settings: dict[str, Any] = json.loads(row["settings_json"] or "{}")
        except json.JSONDecodeError:
            settings = {}
        segments: list[TranscriptSegment] = []
        for r in seg_rows:
            raw_text = r["raw_text"] if r["raw_text"] is not None else r["edited_text"]
            segments.append(
                TranscriptSegment(
                    id=int(r["segment_id"]),
                    text=r["edited_text"] if r["edited_text"] is not None else raw_text,
                    raw_text=raw_text,
                    start_seconds=r["start_seconds"],
                    end_seconds=r["end_seconds"],
                    speaker_id=r["speaker_id"],
                    edited=bool(r["edited"]),
                )
            )
        transcript = Transcript(
            raw_transcript=row["raw_transcript"] or "",
            edited_transcript=row["edited_transcript"],
            segments=segments,
            language_mode=row["language_mode"] or "darija_multilingual",
            detected_language=row["detected_language"],
        )
        return Project(
            project_id=row["project_id"],
            source_path=row["source_path"],
            source_filename=row["source_filename"] or "",
            file_size_bytes=int(row["file_size_bytes"] or 0),
            duration_seconds=row["duration_seconds"],
            media_type=row["media_type"] or "",
            audio_cache_path=row["audio_cache_path"] or "",
            model_id=row["model_id"] or "",
            model_revision=row["model_revision"],
            language_mode=row["language_mode"] or "darija_multilingual",
            detected_language=row["detected_language"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            app_version=row["app_version"] or "",
            settings=settings,
            transcript=transcript,
            transcription_elapsed_seconds=row["transcription_elapsed_seconds"],
            transcript_edited_at=row["transcript_edited_at"],
        )
