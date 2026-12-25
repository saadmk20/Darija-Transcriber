"""Shared pytest fixtures/helpers for the Darija Transcription Studio test suite."""

from __future__ import annotations

import math
import os
import struct
import wave
from pathlib import Path
from typing import Callable

import pytest

from app.config import AppPaths, default_data_dir
from app.data.database import Database
from app.data.repositories import ProjectRepository
from app.engine.media_extract import FFmpegTools, find_ffmpeg_info
from app.services.project_service import ProjectService


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-asr-smoke",
        action="store_true",
        default=False,
        help="Run the real MoulSot v0.3 smoke test (slow; needs GPU/model and DARIJA_TEST_WAV)",
    )


def write_tone_wav(
    path: Path,
    *,
    seconds: float = 1.0,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
    frequency: float = 440.0,
) -> Path:
    """Create a small PCM WAV tone with the requested format."""
    frames = int(seconds * sample_rate)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        if sample_width == 1:
            data = bytearray()
            for i in range(frames):
                v = int(128 + 60 * math.sin(2 * math.pi * frequency * i / sample_rate))
                data.extend([v] * channels)
            wf.writeframes(bytes(data))
            return path
        max_val = (2 ** (8 * sample_width - 1)) - 1
        amp = int(max_val * 0.25)
        buf = bytearray()
        for i in range(frames):
            sample = int(amp * math.sin(2 * math.pi * frequency * i / sample_rate))
            if sample_width == 2:
                packed = struct.pack("<h", max(-32768, min(32767, sample)))
            elif sample_width == 4:
                packed = struct.pack("<i", sample)
            else:
                packed = struct.pack("<h", max(-32768, min(32767, sample // 256)))
            buf.extend(packed * channels)
        wf.writeframes(bytes(buf))
    return path


@pytest.fixture
def app_paths(tmp_path: Path) -> AppPaths:
    paths = AppPaths.from_data_dir(tmp_path / "appdata")
    paths.ensure_directories()
    return paths


@pytest.fixture
def project_stack(app_paths: AppPaths):
    """Return (paths, db, repository, service) backed by a temp SQLite DB."""
    db = Database(app_paths.db_path)
    db.initialize()
    repo = ProjectRepository(db)
    service = ProjectService(app_paths, repo)
    try:
        yield app_paths, db, repo, service
    finally:
        db.close()


@pytest.fixture
def asr_wav(tmp_path: Path) -> Path:
    return write_tone_wav(tmp_path / "tone_16k_mono.wav", seconds=1.0, sample_rate=16000, channels=1)


@pytest.fixture
def stereo_44k_wav(tmp_path: Path) -> Path:
    return write_tone_wav(tmp_path / "tone_44k_stereo.wav", seconds=1.2, sample_rate=44100, channels=2)


@pytest.fixture
def ffmpeg_tools() -> FFmpegTools:
    tools = find_ffmpeg_info(tools_dir=default_data_dir() / "tools")
    if tools is None or tools.ffprobe is None:
        pytest.skip("FFmpeg/FFprobe not available on this machine")
    return tools


def _make_video(ffmpeg: Path, output: Path, *, with_audio: bool) -> bool:
    cmd = [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=160x120:rate=10",
    ]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100"]
    cmd += ["-t", "1.2", "-c:v", "mpeg4", "-pix_fmt", "yuv420p"]
    if with_audio:
        cmd += ["-c:a", "aac", "-shortest"]
    else:
        cmd += ["-an"]
    cmd += [str(output)]
    import subprocess

    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0 and output.is_file() and output.stat().st_size > 0


@pytest.fixture
def video_with_audio(tmp_path: Path, ffmpeg_tools: FFmpegTools) -> Path:
    out = tmp_path / "clip_with_audio.mp4"
    if not _make_video(ffmpeg_tools.ffmpeg, out, with_audio=True):
        pytest.skip("Could not generate test video with FFmpeg")
    return out


@pytest.fixture
def video_without_audio(tmp_path: Path, ffmpeg_tools: FFmpegTools) -> Path:
    out = tmp_path / "clip_silent.mp4"
    if not _make_video(ffmpeg_tools.ffmpeg, out, with_audio=False):
        pytest.skip("Could not generate test video without FFmpeg")
    return out


@pytest.fixture
def corrupt_mp4(tmp_path: Path) -> Path:
    p = tmp_path / "corrupt.mp4"
    p.write_bytes(b"this is definitely not a valid mp4 container" * 20)
    return p


@pytest.fixture
def asr_smoke_enabled(request: pytest.FixtureRequest) -> bool:
    return bool(request.config.getoption("--run-asr-smoke")) or os.environ.get("RUN_ASR_SMOKE") == "1"
