"""Tests for FFmpeg discovery, media probing, and non-destructive extraction."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from app.engine.audio_preprocess import validate_asr_wav
from app.engine.media_extract import (
    ExtractionError,
    FFmpegTools,
    MediaProbeError,
    NoAudioStreamError,
    UnsupportedMediaError,
    extract_asr_audio,
    probe_media,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_probe_audio_wav(asr_wav: Path, ffmpeg_tools: FFmpegTools) -> None:
    info = probe_media(asr_wav, ffmpeg_tools)
    assert info.media_type == "audio"
    assert info.has_audio is True
    assert info.filename == asr_wav.name
    assert info.size_bytes == asr_wav.stat().st_size
    assert info.duration_seconds == pytest.approx(1.0, abs=0.05)
    assert info.sample_rate == 16000
    assert info.channels == 1
    assert info.audio_codec == "pcm_s16le"
    assert info.video_codec == ""


def test_probe_missing_file_raises(ffmpeg_tools: FFmpegTools, tmp_path: Path) -> None:
    with pytest.raises(MediaProbeError, match="not found"):
        probe_media(tmp_path / "nope.wav", ffmpeg_tools)


def test_probe_unsupported_extension_raises(tmp_path: Path, ffmpeg_tools: FFmpegTools) -> None:
    txt = tmp_path / "notes.txt"
    txt.write_text("hello", encoding="utf-8")
    with pytest.raises(UnsupportedMediaError, match="Unsupported file type"):
        probe_media(txt, ffmpeg_tools)


def test_probe_empty_file_raises(tmp_path: Path, ffmpeg_tools: FFmpegTools) -> None:
    empty = tmp_path / "empty.mp3"
    empty.write_bytes(b"")
    with pytest.raises(MediaProbeError, match="empty"):
        probe_media(empty, ffmpeg_tools)


def test_probe_corrupt_media_raises(corrupt_mp4: Path, ffmpeg_tools: FFmpegTools) -> None:
    with pytest.raises(MediaProbeError, match="Could not read media file"):
        probe_media(corrupt_mp4, ffmpeg_tools)


def test_extract_from_audio_converts_to_asr_format(
    stereo_44k_wav: Path, tmp_path: Path, ffmpeg_tools: FFmpegTools
) -> None:
    before = _sha256(stereo_44k_wav)
    out = tmp_path / "cache" / "proj1" / "audio.wav"
    seen: list[float | None] = []
    result = extract_asr_audio(
        stereo_44k_wav, out, ffmpeg_tools=ffmpeg_tools, progress=seen.append
    )
    info = validate_asr_wav(out)
    assert info.sample_rate == 16000
    assert info.channels == 1
    assert info.sample_width_bytes == 2
    assert info.duration_seconds == pytest.approx(1.2, abs=0.05)
    assert result.duration_seconds == pytest.approx(1.2, abs=0.05)
    assert Path(result.output_path) == out.resolve()
    assert out.stat().st_size > 0
    assert seen and seen[-1] == 1.0
    # Non-destructive: the source file is untouched.
    assert _sha256(stereo_44k_wav) == before
    # No leftover partial files.
    assert not list(out.parent.glob("*.partial-*"))


def test_extract_from_video_with_audio(
    video_with_audio: Path, tmp_path: Path, ffmpeg_tools: FFmpegTools
) -> None:
    info = probe_media(video_with_audio, ffmpeg_tools)
    assert info.media_type == "video"
    assert info.has_audio is True
    assert info.video_codec
    before = _sha256(video_with_audio)
    out = tmp_path / "audio.wav"
    result = extract_asr_audio(video_with_audio, out, ffmpeg_tools=ffmpeg_tools)
    wav = validate_asr_wav(out)
    assert wav.duration_seconds == pytest.approx(1.2, abs=0.2)
    assert result.duration_seconds == wav.duration_seconds
    assert _sha256(video_with_audio) == before


def test_video_without_audio_is_rejected(
    video_without_audio: Path, tmp_path: Path, ffmpeg_tools: FFmpegTools
) -> None:
    info = probe_media(video_without_audio, ffmpeg_tools)
    assert info.media_type == "video"
    assert info.has_audio is False
    with pytest.raises(NoAudioStreamError, match="no audio track"):
        extract_asr_audio(video_without_audio, tmp_path / "out.wav", ffmpeg_tools=ffmpeg_tools)


def test_extraction_failure_on_corrupt_media_leaves_no_output(
    corrupt_mp4: Path, tmp_path: Path, ffmpeg_tools: FFmpegTools
) -> None:
    out = tmp_path / "out.wav"
    with pytest.raises(ExtractionError):
        extract_asr_audio(corrupt_mp4, out, ffmpeg_tools=ffmpeg_tools, duration_hint=1.0)
    assert not out.exists()
    assert not list(tmp_path.glob("*.partial-*"))


def test_refuses_to_overwrite_source(asr_wav: Path, ffmpeg_tools: FFmpegTools) -> None:
    with pytest.raises(ExtractionError, match="overwrite"):
        extract_asr_audio(asr_wav, asr_wav, ffmpeg_tools=ffmpeg_tools)
