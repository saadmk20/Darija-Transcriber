"""Project model: media metadata + provenance + transcript."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import APP_VERSION, DEFAULT_LANGUAGE_MODE
from app.models.transcript import Transcript


def utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string with explicit offset (microsecond precision for ordering)."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def new_project_id() -> str:
    return str(uuid.uuid4())


@dataclass
class Project:
    project_id: str
    source_path: str
    source_filename: str = ""
    file_size_bytes: int = 0
    duration_seconds: float | None = None
    media_type: str = ""
    audio_cache_path: str = ""
    model_id: str = ""
    model_revision: str | None = None
    language_mode: str = DEFAULT_LANGUAGE_MODE
    detected_language: str | None = None
    created_at: str = ""
    updated_at: str = ""
    app_version: str = APP_VERSION
    settings: dict[str, Any] = field(default_factory=dict)
    transcript: Transcript = field(default_factory=Transcript)
    transcription_elapsed_seconds: float | None = None
    transcript_edited_at: str | None = None

    @classmethod
    def create(
        cls,
        source_path: str | Path,
        *,
        source_filename: str = "",
        file_size_bytes: int = 0,
        duration_seconds: float | None = None,
        media_type: str = "",
    ) -> "Project":
        source = Path(source_path)
        now = utc_now_iso()
        return cls(
            project_id=new_project_id(),
            source_path=str(source),
            source_filename=source_filename or source.name,
            file_size_bytes=int(file_size_bytes or 0),
            duration_seconds=duration_seconds,
            media_type=media_type,
            created_at=now,
            updated_at=now,
            app_version=APP_VERSION,
        )

    # ------------------------------------------------------------------ props
    @property
    def source_exists(self) -> bool:
        try:
            return Path(self.source_path).is_file()
        except OSError:
            return False

    @property
    def raw_transcript(self) -> str:
        return self.transcript.raw_transcript

    @property
    def edited_transcript(self) -> str | None:
        return self.transcript.edited_transcript

    @property
    def final_text(self) -> str:
        return self.transcript.final_text

    @property
    def is_transcribed(self) -> bool:
        return bool(self.transcript.raw_transcript) or bool(self.transcript.segments)

    @property
    def is_edited(self) -> bool:
        return self.transcript.is_edited

    # ------------------------------------------------------- normalized schema
    def to_internal_dict(self) -> dict[str, Any]:
        """Normalized transcript/project schema (see BUILD_SPEC section 8)."""
        return {
            "project_id": self.project_id,
            "source_path": self.source_path,
            "audio_cache_path": self.audio_cache_path,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "language_mode": self.language_mode,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "app_version": self.app_version,
            "duration_seconds": self.duration_seconds,
            "raw_transcript": self.raw_transcript,
            "edited_transcript": self.edited_transcript,
            "detected_language": self.detected_language,
            "segments": [
                {
                    "id": s.id,
                    "start_seconds": s.start_seconds,
                    "end_seconds": s.end_seconds,
                    "text": s.text,
                    "raw_text": s.raw_text,
                    "speaker_id": s.speaker_id,
                    "edited": s.edited,
                }
                for s in self.transcript.segments
            ],
        }
