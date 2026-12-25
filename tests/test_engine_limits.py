"""Tests for the duration-scaled generation cap (runaway-repetition guard).

The cap now scales *up* with audio duration so long recordings transcribe
fully instead of being truncated at the configured ceiling. ``configured``
(Settings -> Max new tokens) acts as a minimum floor, not a hard ceiling:
short files get the duration budget (which bounds runaway repetition loops),
long files get proportionally more tokens.
"""

from __future__ import annotations

import wave
from pathlib import Path
from types import SimpleNamespace

from app.engine.asr_interface import ASRSettings
from app.engine.moulsot_engine import MoulsotEngine, effective_max_new_tokens


def _write_silence_wav(path: Path, seconds: float, sample_rate: int = 16000) -> Path:
    frames = int(round(seconds * sample_rate))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * frames)
    return path


def test_effective_max_new_tokens_scales_with_audio_duration() -> None:
    # Tiny audio: configured floor wins.
    assert effective_max_new_tokens(4096, 1.0) == 4096
    assert effective_max_new_tokens(4096, 22.125) == 4096
    assert effective_max_new_tokens(4096, 40.4375) == 4096
    # Long audio: the duration budget grows beyond the configured floor so
    # transcripts are not truncated mid-sentence.
    assert effective_max_new_tokens(4096, 1200.0) == 9648   # 1200*8 + 48
    assert effective_max_new_tokens(512, 1200.0) == 9648
    # A small configured floor is raised for longer audio.
    assert effective_max_new_tokens(64, 40.0) == 368         # 40*8 + 48
    assert effective_max_new_tokens(4096, 0.0) == 4096


class _FakeModel:
    def __init__(self) -> None:
        self.max_new_tokens = 4096
        self.calls: list[dict[str, object]] = []

    def transcribe(self, *, audio: str, language: str | None = None):
        self.calls.append(
            {"audio": audio, "language": language, "max_new_tokens": self.max_new_tokens}
        )
        return [SimpleNamespace(text="نص تجريبي", language="Arabic", time_stamps=None)]


def _engine_with_fake_model(max_new_tokens: int) -> tuple[MoulsotEngine, _FakeModel]:
    engine = MoulsotEngine(
        ASRSettings(max_new_tokens=max_new_tokens, max_inference_batch_size=1, language="Arabic")
    )
    fake = _FakeModel()
    fake.max_new_tokens = max_new_tokens
    engine._model = fake
    engine._device = "cpu"
    engine._dtype = "float32"
    engine._resolved_revision = "test-revision"
    engine._status = "ready"
    return engine, fake


def test_transcribe_applies_duration_scaled_cap_for_short_audio(tmp_path: Path) -> None:
    # 40.4375s: duration budget 372 < configured 4096 -> configured floor wins.
    wav = _write_silence_wav(tmp_path / "clip_40s.wav", 40.4375)
    engine, fake = _engine_with_fake_model(4096)

    result = engine.transcribe(str(wav))

    assert fake.calls == [
        {"audio": str(wav), "language": "Arabic", "max_new_tokens": 4096}
    ]
    assert fake.max_new_tokens == 4096
    assert result.text == "نص تجريبي"
    assert result.has_timestamps is False


def test_transcribe_raises_cap_for_long_audio(tmp_path: Path) -> None:
    # 1200s: duration budget 9648 > configured 4096 -> cap grows so the
    # transcript is not truncated at ~40s.
    wav = _write_silence_wav(tmp_path / "clip_20min.wav", 1200.0)
    engine, fake = _engine_with_fake_model(4096)

    engine.transcribe(str(wav))

    assert fake.calls == [
        {"audio": str(wav), "language": "Arabic", "max_new_tokens": 9648}
    ]
    assert fake.max_new_tokens == 9648


def test_transcribe_respects_small_user_floor(tmp_path: Path) -> None:
    # 12s: duration budget 144 > small configured floor 64 -> raised to 144.
    wav = _write_silence_wav(tmp_path / "clip_12s.wav", 12.0)
    small_engine, small_fake = _engine_with_fake_model(64)
    small_engine.transcribe(str(wav))
    assert small_fake.calls[0]["max_new_tokens"] == 144

    # 12s with default 4096 -> 4096 (floor wins).
    default_engine, default_fake = _engine_with_fake_model(4096)
    default_engine.transcribe(str(wav))
    assert default_fake.calls[0]["max_new_tokens"] == 4096

    # Both engines leave the user's setting untouched.
    assert small_engine.settings.max_new_tokens == 64
    assert default_engine.settings.max_new_tokens == 4096
