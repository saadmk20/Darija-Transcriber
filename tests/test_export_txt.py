"""Tests for TXT export (Unicode fidelity), JSON export, and timestamp-gated SRT/VTT."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.engine.timestamps import (
    format_srt_timestamp,
    format_vtt_timestamp,
    merge_segments,
    segments_to_srt,
    segments_to_vtt,
)
from app.models.project import Project
from app.models.transcript import TimestampUnavailableError, Transcript, TranscriptSegment
from app.services.export_service import ExportError, export_json, export_srt, export_txt, export_vtt

MIXED_TEXT = (
    "السلام عليكم، مرحبا بيكم.\n"
    "اليوم غانهدرو على la technologie و el proyecto الجديد.\n"
    "Azwu-nnegh s tamaẓight ⵣ 3.14%"
)


def _project(raw: str, edited: str | None = None) -> Project:
    project = Project.create(r"C:\media\clip.mp4", source_filename="clip.mp4", duration_seconds=10.0, media_type="video")
    segments = [TranscriptSegment(id=1, text=edited if edited is not None else raw, raw_text=raw, edited=edited is not None)]
    project.transcript = Transcript(raw_transcript=raw, edited_transcript=edited, segments=segments)
    return project


def test_export_txt_preserves_unicode_multilingual_text(tmp_path: Path) -> None:
    project = _project(MIXED_TEXT)
    out = tmp_path / "transcript.txt"
    result = export_txt(project, out)
    assert result == out
    raw_bytes = out.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")  # plain UTF-8, no BOM needed
    assert out.read_text(encoding="utf-8") == MIXED_TEXT + "\n"


def test_export_txt_prefers_edited_transcript(tmp_path: Path) -> None:
    project = _project("original ASR output", "user corrected output")
    out = tmp_path / "corrected.txt"
    export_txt(project, out)
    assert out.read_text(encoding="utf-8") == "user corrected output\n"
    assert project.transcript.raw_transcript == "original ASR output"


def test_export_txt_normalizes_crlf_and_empty_raises(tmp_path: Path) -> None:
    out = tmp_path / "crlf.txt"
    export_txt(_project("line one\r\nline two\rline three"), out)
    assert out.read_bytes() == b"line one\nline two\nline three\n"

    with pytest.raises(ExportError, match="no transcript"):
        export_txt(_project("   "), tmp_path / "empty.txt")
    assert not (tmp_path / "empty.txt").exists()


def test_untimed_transcript_cannot_export_srt_or_vtt(tmp_path: Path) -> None:
    project = _project("plain ASR text with no timing")
    srt_path = tmp_path / "out.srt"
    vtt_path = tmp_path / "out.vtt"
    with pytest.raises(TimestampUnavailableError):
        export_srt(project, srt_path)
    with pytest.raises(TimestampUnavailableError):
        export_vtt(project, vtt_path)
    # Nothing fabricated / no partial files written.
    assert not srt_path.exists() and not vtt_path.exists()


def _timed_transcript() -> Transcript:
    segments = [
        TranscriptSegment(id=2, text="second line", raw_text="second", start_seconds=2.5, end_seconds=4.0),
        TranscriptSegment(id=1, text="first line", raw_text="first", start_seconds=0.0, end_seconds=2.5),
    ]
    return Transcript(raw_transcript="first second", edited_transcript="first line second line", segments=segments)


def test_validated_timestamps_export_srt_and_vtt(tmp_path: Path) -> None:
    transcript = _timed_transcript()
    assert transcript.has_valid_timestamps is True

    srt_path = export_srt(transcript, tmp_path / "out.srt")
    srt = srt_path.read_text(encoding="utf-8")
    assert srt == (
        "1\n"
        "00:00:00,000 --> 00:00:02,500\n"
        "first line\n"
        "\n"
        "2\n"
        "00:00:02,500 --> 00:00:04,000\n"
        "second line\n"
    )

    vtt_path = export_vtt(transcript, tmp_path / "out.vtt")
    vtt = vtt_path.read_text(encoding="utf-8")
    assert vtt.startswith("WEBVTT\n")
    assert "00:00:00.000 --> 00:00:02.500\nfirst line" in vtt
    assert "00:00:02.500 --> 00:00:04.000\nsecond line" in vtt


def test_partially_timed_transcript_is_rejected() -> None:
    segments = [
        TranscriptSegment(id=1, text="timed", start_seconds=0.0, end_seconds=1.0),
        TranscriptSegment(id=2, text="untimed"),
    ]
    with pytest.raises(TimestampUnavailableError):
        segments_to_srt(segments)
    with pytest.raises(TimestampUnavailableError):
        segments_to_vtt(segments)


def test_overlapping_segments_are_rejected_as_unreliable() -> None:
    segments = [
        TranscriptSegment(id=1, text="a", start_seconds=0.0, end_seconds=3.0),
        TranscriptSegment(id=2, text="b", start_seconds=2.0, end_seconds=4.0),
    ]
    with pytest.raises(TimestampUnavailableError, match="overlaps"):
        segments_to_srt(segments)


def test_timestamp_formatting_helpers() -> None:
    assert format_srt_timestamp(0) == "00:00:00,000"
    assert format_srt_timestamp(3661.234) == "01:01:01,234"
    assert format_vtt_timestamp(3661.234) == "01:01:01.234"
    with pytest.raises(ValueError):
        format_srt_timestamp(-0.1)


def test_merge_segments_only_merges_timed_adjacent_text() -> None:
    segments = [
        TranscriptSegment(id=1, text="hello", start_seconds=0.0, end_seconds=1.0),
        TranscriptSegment(id=2, text="world", start_seconds=1.3, end_seconds=2.0),
        TranscriptSegment(id=3, text="later", start_seconds=5.0, end_seconds=6.0),
    ]
    merged = merge_segments(segments, gap_threshold_seconds=0.6)
    assert [(m.text, m.start_seconds, m.end_seconds) for m in merged] == [
        ("hello world", 0.0, 2.0),
        ("later", 5.0, 6.0),
    ]
    assert [m.id for m in merged] == [1, 2]


def test_export_json_uses_normalized_schema_with_readable_unicode(tmp_path: Path) -> None:
    project = _project(MIXED_TEXT, "edited: " + MIXED_TEXT)
    project.model_id = "atlasia/moulsot.v0.3"
    project.model_revision = "8ae8d752ab4218c84e59a7b2ce69becb30cc6393"
    out = export_json(project, tmp_path / "project.json")
    raw = out.read_text(encoding="utf-8")
    data = json.loads(raw)
    assert data["project_id"] == project.project_id
    assert data["model_id"] == "atlasia/moulsot.v0.3"
    assert data["raw_transcript"] == MIXED_TEXT
    assert data["edited_transcript"].startswith("edited: ")
    assert data["segments"][0]["start_seconds"] is None
    assert data["segments"][0]["end_seconds"] is None
    assert "السلام عليكم" in raw  # not \u-escaped
