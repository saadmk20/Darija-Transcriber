"""Normalized transcript representation.

A transcript stores the untouched ASR output separately from the user's
edited version. Segments may carry timestamps only when the ASR engine (or a
validated segmentation step) actually produced them; otherwise timestamps are
``None``. The application never invents timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class TimestampUnavailableError(ValueError):
    """Raised when a timed output/format is requested without valid timestamps."""


@dataclass
class TranscriptSegment:
    """One transcript segment.

    ``raw_text`` is the untouched ASR text for the segment; ``text`` is the
    current (possibly user-edited) text. Both timestamps are ``None`` when the
    engine did not return reliable timing for this segment.
    """

    id: int
    text: str
    raw_text: str | None = None
    start_seconds: float | None = None
    end_seconds: float | None = None
    speaker_id: str | None = None
    edited: bool = False

    def __post_init__(self) -> None:
        if self.raw_text is None:
            self.raw_text = self.text
        self.validate()

    def validate(self) -> None:
        if self.start_seconds is None and self.end_seconds is None:
            return
        if self.start_seconds is None or self.end_seconds is None:
            raise ValueError(
                f"Segment {self.id}: both start_seconds and end_seconds must be set, or both None."
            )
        start = float(self.start_seconds)
        end = float(self.end_seconds)
        if start < 0 or end < start:
            raise ValueError(
                f"Segment {self.id}: invalid timestamps start={start}, end={end}."
            )
        self.start_seconds = start
        self.end_seconds = end

    @property
    def has_timestamps(self) -> bool:
        return (
            self.start_seconds is not None
            and self.end_seconds is not None
            and self.end_seconds >= self.start_seconds >= 0
        )

    def set_text(self, text: str) -> None:
        """Apply a user edit while preserving the original ASR text."""
        self.text = text
        self.edited = text != self.raw_text

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "text": self.text,
            "raw_text": self.raw_text,
            "speaker_id": self.speaker_id,
            "edited": self.edited,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TranscriptSegment":
        return cls(
            id=int(data["id"]),
            text=str(data.get("text", "")),
            raw_text=data.get("raw_text"),
            start_seconds=data.get("start_seconds"),
            end_seconds=data.get("end_seconds"),
            speaker_id=data.get("speaker_id"),
            edited=bool(data.get("edited", False)),
        )


@dataclass
class Transcript:
    """Full transcript for one project (raw + edited)."""

    raw_transcript: str = ""
    edited_transcript: str | None = None
    segments: list[TranscriptSegment] = field(default_factory=list)
    language_mode: str = "darija_multilingual"
    detected_language: str | None = None

    @property
    def final_text(self) -> str:
        """Text shown/exported by default: user edits if any, otherwise raw ASR."""
        return self.raw_transcript if self.edited_transcript is None else self.edited_transcript

    @property
    def is_edited(self) -> bool:
        return self.edited_transcript is not None and self.edited_transcript != self.raw_transcript

    @property
    def has_text(self) -> bool:
        return bool(self.final_text.strip())

    @property
    def has_valid_timestamps(self) -> bool:
        return segments_have_valid_timestamps(self.segments)

    @property
    def timed_segments(self) -> list[TranscriptSegment]:
        """Segments with valid timestamps, ordered by start time."""
        timed = [s for s in self.segments if s.has_timestamps]
        return sorted(timed, key=lambda s: (s.start_seconds or 0.0, s.end_seconds or 0.0))

    @classmethod
    def from_single_text(
        cls,
        raw_text: str,
        *,
        language: str | None = None,
        language_mode: str = "darija_multilingual",
    ) -> "Transcript":
        """Build an untimed transcript: one full-text segment, null timestamps."""
        segments = [TranscriptSegment(id=1, text=raw_text, raw_text=raw_text)] if raw_text else []
        return cls(
            raw_transcript=raw_text,
            edited_transcript=None,
            segments=segments,
            language_mode=language_mode,
            detected_language=language,
        )


def segments_have_valid_timestamps(segments: list[TranscriptSegment]) -> bool:
    """Return True only if every non-empty segment has valid timestamps."""
    if not segments:
        return False
    saw_any = False
    for seg in segments:
        if not seg.text.strip():
            continue
        saw_any = True
        if not seg.has_timestamps:
            return False
    return saw_any
