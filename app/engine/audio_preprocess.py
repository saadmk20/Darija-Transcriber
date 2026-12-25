"""Audio preprocessing/validation utilities.

The ASR input contract for MoulSot v0.3 (Qwen3-ASR, ``qwen-asr`` 0.0.6) is
mono, 16 kHz PCM WAV (the package internally resamples to 16 kHz and mixes to
mono; providing the target format up front avoids surprises and keeps
memory use predictable).
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

ASR_SAMPLE_RATE = 16000
ASR_CHANNELS = 1
ASR_SAMPLE_WIDTH_BYTES = 2  # 16-bit PCM
ASR_SAMPLE_FORMAT = "pcm_s16le"


class AudioFormatError(ValueError):
    """Raised when a WAV file does not meet the ASR input contract."""


@dataclass(frozen=True)
class WavInfo:
    path: str
    sample_rate: int
    channels: int
    sample_width_bytes: int
    frames: int
    duration_seconds: float

    @property
    def is_asr_ready(self) -> bool:
        return (
            self.sample_rate == ASR_SAMPLE_RATE
            and self.channels == ASR_CHANNELS
            and self.sample_width_bytes == ASR_SAMPLE_WIDTH_BYTES
        )

    def describe(self) -> str:
        return (
            f"{self.sample_rate} Hz, {self.channels} ch, "
            f"{self.sample_width_bytes * 8}-bit, {self.duration_seconds:.2f}s"
        )


def inspect_wav(path: str | Path) -> WavInfo:
    """Read WAV header information without loading PCM data into memory."""
    p = Path(path)
    if not p.is_file():
        raise AudioFormatError(f"Audio file not found: {p}")
    try:
        with wave.open(str(p), "rb") as wf:
            sample_rate = wf.getframerate()
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            frames = wf.getnframes()
    except (wave.Error, EOFError, OSError) as exc:
        raise AudioFormatError(f"Not a readable PCM WAV file: {p} ({exc})") from exc
    duration = frames / float(sample_rate) if sample_rate else 0.0
    return WavInfo(
        path=str(p),
        sample_rate=sample_rate,
        channels=channels,
        sample_width_bytes=sample_width,
        frames=frames,
        duration_seconds=duration,
    )


def validate_asr_wav(path: str | Path) -> WavInfo:
    """Verify that ``path`` is a non-empty 16 kHz mono 16-bit PCM WAV."""
    info = inspect_wav(path)
    if info.frames <= 0 or info.duration_seconds <= 0:
        raise AudioFormatError(f"Audio file is empty: {info.path}")
    if info.sample_rate != ASR_SAMPLE_RATE:
        raise AudioFormatError(
            f"Expected {ASR_SAMPLE_RATE} Hz audio, got {info.sample_rate} Hz: {info.path}"
        )
    if info.channels != ASR_CHANNELS:
        raise AudioFormatError(
            f"Expected mono audio, got {info.channels} channels: {info.path}"
        )
    if info.sample_width_bytes != ASR_SAMPLE_WIDTH_BYTES:
        raise AudioFormatError(
            f"Expected 16-bit PCM audio, got {info.sample_width_bytes * 8}-bit: {info.path}"
        )
    return info


def format_duration(seconds: float | None) -> str:
    """Format seconds as ``HH:MM:SS`` or ``MM:SS`` for UI display."""
    if seconds is None or seconds < 0:
        return "--:--"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"
