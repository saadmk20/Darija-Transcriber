"""Real-model smoke test for MoulSot v0.3 through the qwen-asr package.

Skipped unless ``--run-asr-smoke`` or ``RUN_ASR_SMOKE=1`` is set, a test clip
is provided via ``DARIJA_TEST_WAV`` (or ``samples/darija_clip.wav``), and the
model is cached/available.

Example:
    $env:RUN_ASR_SMOKE="1"; $env:DARIJA_TEST_WAV="C:\\path\\clip.wav"
    .venv\\Scripts\\python -m pytest tests/test_asr_smoke.py -s
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from app.config import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION
from app.engine.asr_interface import ASRSettings, ModelLoadError
from app.engine.audio_preprocess import AudioFormatError, validate_asr_wav
from app.engine.moulsot_engine import MoulsotEngine, find_cached_model_path

ROOT = Path(__file__).resolve().parents[1]


def test_local_model_dir_validation_fails_fast(tmp_path: Path) -> None:
    engine = MoulsotEngine(ASRSettings(local_model_dir=str(tmp_path / "missing-model")))
    with pytest.raises(ModelLoadError, match="does not exist"):
        engine.load()
    assert engine.status == "error"
    assert "does not exist" in engine.status_message


def test_cached_model_lookup_returns_path_or_none() -> None:
    path = find_cached_model_path(DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION)
    if path is not None:
        assert Path(path).is_dir()
        assert (Path(path) / "config.json").is_file()
        assert (Path(path) / "model.safetensors").is_file()


@pytest.mark.smoke
def test_moulsot_real_smoke(asr_smoke_enabled: bool, tmp_path: Path) -> None:
    if not asr_smoke_enabled:
        pytest.skip("Real ASR smoke test disabled; pass --run-asr-smoke or set RUN_ASR_SMOKE=1")

    clip = os.environ.get("DARIJA_TEST_WAV") or str(ROOT / "samples" / "darija_clip.wav")
    if not Path(clip).is_file():
        pytest.skip(f"No test clip found (set DARIJA_TEST_WAV or place {clip})")

    # Prepare a conforming 16 kHz mono WAV if the clip is some other format.
    wav_path = Path(clip)
    try:
        info = validate_asr_wav(wav_path)
    except AudioFormatError:
        from app.config import default_data_dir
        from app.engine.media_extract import extract_asr_audio, probe_media, require_ffmpeg

        tools = require_ffmpeg(tools_dir=default_data_dir() / "tools")
        media = probe_media(wav_path, tools)
        assert media.has_audio, "test clip has no audio track"
        out = tmp_path / "smoke_input.wav"
        extract_asr_audio(wav_path, out, ffmpeg_tools=tools, duration_hint=media.duration_seconds)
        info = validate_asr_wav(out)
        wav_path = out

    settings = ASRSettings()  # auto device, auto dtype (bfloat16 on CUDA), Arabic token
    engine = MoulsotEngine(settings)
    try:
        started = time.perf_counter()
        engine.load()
        load_seconds = time.perf_counter() - started
        assert engine.status == "ready", engine.status_message
        assert engine.is_loaded
        assert engine.resolved_revision and len(engine.resolved_revision) == 40

        result = engine.transcribe(str(wav_path))
    finally:
        engine.unload()

    print("\n--- MoulSot v0.3 smoke result ---")
    print(f"model={result.model_id} revision={result.model_revision}")
    print(f"device={result.device} dtype={result.dtype} load={load_seconds:.2f}s")
    print(f"audio={info.duration_seconds:.2f}s inference={result.elapsed_seconds:.2f}s")
    print(f"peak_vram_allocated={result.peak_vram_allocated_bytes} peak_vram_reserved={result.peak_vram_reserved_bytes}")
    print(f"language={result.language!r} chars={len(result.text)}")
    print(f"text={result.text}")

    assert result.text.strip(), "Model returned an empty transcript"
    assert result.model_id == DEFAULT_MODEL_ID
    assert result.model_revision == DEFAULT_MODEL_REVISION
    assert result.elapsed_seconds > 0
    assert result.has_timestamps is False
    assert len(result.segments) == 1
    assert result.segments[0].start_seconds is None
    assert result.segments[0].end_seconds is None
    assert result.segments[0].raw_text == result.text
    assert result.raw_output["result"]["time_stamps"] is None
    if result.device.startswith("cuda"):
        assert result.peak_vram_allocated_bytes and result.peak_vram_allocated_bytes > 3_000_000_000
    assert engine.status == "not_loaded"
