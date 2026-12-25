"""Split validated PCM audio into contiguous, bounded inference inputs."""

from __future__ import annotations

import array
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from app.engine.audio_preprocess import validate_asr_wav

CHUNK_SECONDS = 30
BOUNDARY_SEARCH_SECONDS = 1.5


@dataclass(frozen=True)
class AudioChunk:
    path: Path
    start_seconds: float
    end_seconds: float


def _quiet_boundary(data: bytes, rate: int, first: int, last: int) -> int:
    """Choose the quietest short window near the planned boundary."""
    samples = array.array("h")
    samples.frombytes(data)
    if sys.byteorder != "little":
        samples.byteswap()
    window = max(1, rate // 20)
    candidates = range(first, max(first + 1, last - window + 1), window)
    return min(candidates, key=lambda i: (sum(abs(v) for v in samples[i:i + window]), -i)) + window // 2


def iter_audio_chunks(source: str | Path, directory: str | Path) -> Iterator[AudioChunk]:
    """Yield WAV files covering every source frame exactly once."""
    validate_asr_wav(source)
    directory = Path(directory)
    with wave.open(str(source), "rb") as wav:
        rate = wav.getframerate()
        total = wav.getnframes()
        start = 0
        size = rate * CHUNK_SECONDS
        search = int(rate * BOUNDARY_SEARCH_SECONDS)
        index = 0
        while start < total:
            end = min(start + size, total)
            if end < total:
                wav.setpos(end - search)
                tail = wav.readframes(search)
                end = end - search + _quiet_boundary(tail, rate, 0, len(tail) // 2)
            wav.setpos(start)
            path = directory / f"chunk-{index:05d}.wav"
            with wave.open(str(path), "wb") as output:
                output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                remaining = end - start
                while remaining:
                    data = wav.readframes(min(remaining, rate))
                    if not data:
                        raise EOFError("Audio ended before the declared frame count.")
                    output.writeframesraw(data)
                    remaining -= len(data) // 2
            yield AudioChunk(path, start / rate, end / rate)
            path.unlink(missing_ok=True)
            start = end
            index += 1
