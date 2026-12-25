"""Timestamp utilities: formatting, validation, SRT/VTT generation.

MoulSot v0.3 does not produce timestamps for Arabic/Darija (the optional
Qwen3-ForcedAligner lists 11 languages and does not include Arabic), so the
MVP stores ``None`` timestamps and only allows timed exports when every
segment carries validated timestamps.
"""

from __future__ import annotations

from typing import Iterable

from app.models.transcript import (
    TimestampUnavailableError,
    TranscriptSegment,
    segments_have_valid_timestamps,
)


def format_clock(seconds: float) -> str:
    """Format seconds as ``HH:MM:SS`` (for UI labels)."""
    total = max(0.0, float(seconds))
    hours, rem = divmod(int(round(total)), 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as SRT ``HH:MM:SS,mmm``."""
    if seconds < 0:
        raise ValueError("Timestamp cannot be negative")
    ms_total = int(round(seconds * 1000))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_vtt_timestamp(seconds: float) -> str:
    """Format seconds as WebVTT ``HH:MM:SS.mmm``."""
    return format_srt_timestamp(seconds).replace(",", ".")


def ensure_timed_segments(segments: Iterable[TranscriptSegment]) -> list[TranscriptSegment]:
    """Validate and return segments ordered by start time.

    Raises ``TimestampUnavailableError`` when timestamps are missing/invalid.
    Empty segments are dropped.
    """
    items = [s for s in segments if s.text.strip()]
    if not items:
        raise TimestampUnavailableError("No transcript segments are available for timed export.")
    if not segments_have_valid_timestamps(items):
        raise TimestampUnavailableError(
            "This transcript has no validated segment timestamps. Timed formats (SRT/VTT) "
            "are disabled; export TXT instead."
        )
    for seg in items:
        assert seg.start_seconds is not None and seg.end_seconds is not None
        if seg.start_seconds < 0 or seg.end_seconds < seg.start_seconds:
            raise TimestampUnavailableError(
                f"Segment {seg.id} has invalid timestamps ({seg.start_seconds}–{seg.end_seconds})."
            )
    ordered = sorted(items, key=lambda s: (s.start_seconds or 0.0, s.end_seconds or 0.0))
    previous_end = 0.0
    for seg in ordered:
        assert seg.start_seconds is not None and seg.end_seconds is not None
        if seg.start_seconds + 1e-6 < previous_end:
            raise TimestampUnavailableError(
                f"Segment {seg.id} overlaps the previous segment; timestamps are not reliable."
            )
        previous_end = seg.end_seconds
    return ordered


def segments_to_srt(segments: Iterable[TranscriptSegment]) -> str:
    """Render validated segments as SubRip text."""
    timed = ensure_timed_segments(segments)
    blocks: list[str] = []
    for index, seg in enumerate(timed, start=1):
        assert seg.start_seconds is not None and seg.end_seconds is not None
        blocks.append(
            f"{index}\n"
            f"{format_srt_timestamp(seg.start_seconds)} --> {format_srt_timestamp(seg.end_seconds)}\n"
            f"{seg.text.strip()}"
        )
    return "\n\n".join(blocks)


def segments_to_vtt(segments: Iterable[TranscriptSegment]) -> str:
    """Render validated segments as WebVTT."""
    timed = ensure_timed_segments(segments)
    cues: list[str] = []
    for seg in timed:
        assert seg.start_seconds is not None and seg.end_seconds is not None
        cues.append(
            f"{format_vtt_timestamp(seg.start_seconds)} --> {format_vtt_timestamp(seg.end_seconds)}\n"
            f"{seg.text.strip()}"
        )
    return "WEBVTT\n\n" + "\n\n".join(cues)


def merge_segments(
    segments: Iterable[TranscriptSegment],
    *,
    gap_threshold_seconds: float = 0.6,
    max_chars: int = 160,
) -> list[TranscriptSegment]:
    """Merge adjacent timed segments separated by small gaps.

    Only operates on segments that already carry validated timestamps; it
    never synthesizes timing. Returns a new list.
    """
    timed = ensure_timed_segments(segments)
    merged: list[TranscriptSegment] = []
    for seg in timed:
        if (
            merged
            and merged[-1].end_seconds is not None
            and seg.start_seconds is not None
            and (seg.start_seconds - merged[-1].end_seconds) <= gap_threshold_seconds
            and len(merged[-1].text) + len(seg.text) + 1 <= max_chars
        ):
            prev = merged[-1]
            prev.text = f"{prev.text.rstrip()} {seg.text.lstrip()}"
            prev.raw_text = f"{(prev.raw_text or '').rstrip()} {(seg.raw_text or '').lstrip()}"
            prev.end_seconds = seg.end_seconds
        else:
            merged.append(
                TranscriptSegment(
                    id=len(merged) + 1,
                    text=seg.text,
                    raw_text=seg.raw_text,
                    start_seconds=seg.start_seconds,
                    end_seconds=seg.end_seconds,
                    speaker_id=seg.speaker_id,
                    edited=seg.edited,
                )
            )
    return merged
