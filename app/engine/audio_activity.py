"""Conservative PCM silence detection and frame-accurate audio slicing."""
from __future__ import annotations

import array
import sys
import wave
from pathlib import Path


def is_near_silent(path: str | Path) -> bool:
    """Only skip audio whose every sample is extremely quiet.

    This deliberately keeps noisy and uncertain audio for the recognizer.
    """
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            return False
        for data in iter(lambda: wav.readframes(wav.getframerate()), b""):
            samples = array.array("h", data)
            if sys.byteorder != "little":
                samples.byteswap()
            if any(abs(value) >= 32 for value in samples):
                return False
    return True


def slice_audio(source: str | Path, destination: str | Path, start: float, end: float) -> None:
    with wave.open(str(source), "rb") as wav:
        rate = wav.getframerate()
        first = max(0, round(start * rate))
        last = min(wav.getnframes(), round(end * rate))
        if last <= first:
            raise ValueError("The selected audio range is empty.")
        wav.setpos(first)
        with wave.open(str(destination), "wb") as output:
            output.setparams((wav.getnchannels(), wav.getsampwidth(), rate, 0, "NONE", "not compressed"))
            remaining = last - first
            while remaining:
                data = wav.readframes(min(remaining, rate))
                if not data:
                    raise EOFError("Audio ended before the selected range.")
                output.writeframesraw(data)
                remaining -= len(data) // (wav.getsampwidth() * wav.getnchannels())
