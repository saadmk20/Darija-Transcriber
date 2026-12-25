"""Tests for WAV inspection and ASR input validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.engine.audio_preprocess import (
    ASR_SAMPLE_RATE,
    AudioFormatError,
    format_duration,
    inspect_wav,
    validate_asr_wav,
)
from tests.conftest import write_tone_wav


def test_inspect_wav_reads_expected_header(asr_wav: Path) -> None:
    info = inspect_wav(asr_wav)
    assert info.sample_rate == 16000
    assert info.channels == 1
    assert info.sample_width_bytes == 2
    assert info.duration_seconds == pytest.approx(1.0, abs=0.01)
    assert info.is_asr_ready is True
    assert "16000 Hz" in info.describe()


def test_validate_asr_wav_accepts_expected_format(asr_wav: Path) -> None:
    info = validate_asr_wav(asr_wav)
    assert info.sample_rate == ASR_SAMPLE_RATE
    assert info.frames == 16000


def test_validate_asr_wav_rejects_wrong_sample_rate(stereo_44k_wav: Path) -> None:
    with pytest.raises(AudioFormatError, match="16000 Hz"):
        validate_asr_wav(stereo_44k_wav)


def test_validate_asr_wav_rejects_stereo(tmp_path: Path) -> None:
    stereo = write_tone_wav(tmp_path / "stereo.wav", sample_rate=16000, channels=2)
    with pytest.raises(AudioFormatError, match="mono"):
        validate_asr_wav(stereo)


def test_validate_asr_wav_rejects_8bit(tmp_path: Path) -> None:
    low = write_tone_wav(tmp_path / "8bit.wav", sample_rate=16000, channels=1, sample_width=1)
    with pytest.raises(AudioFormatError, match="16-bit"):
        validate_asr_wav(low)


def test_validate_asr_wav_rejects_empty_audio(tmp_path: Path) -> None:
    empty = write_tone_wav(tmp_path / "empty.wav", seconds=0.0)
    with pytest.raises(AudioFormatError, match="empty"):
        validate_asr_wav(empty)


def test_inspect_wav_rejects_missing_and_corrupt(tmp_path: Path) -> None:
    with pytest.raises(AudioFormatError, match="not found"):
        inspect_wav(tmp_path / "missing.wav")
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"RIFF-not-really-a-wave-file")
    with pytest.raises(AudioFormatError, match="readable PCM WAV"):
        inspect_wav(bad)


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(None, "--:--"), (-1, "--:--"), (0, "00:00"), (65, "01:05"), (3661, "01:01:01")],
)
def test_format_duration(seconds, expected) -> None:
    assert format_duration(seconds) == expected
