"""Unit tests for the Q8_0 GGUF / llama.cpp engine (no GPU, no real weights).

Covers file discovery, output parsing, repetition collapsing, command
building, and the transcribe() flow with an injected fake runner.

Discovery is isolated from the real ``models/`` tree via an autouse fixture so
tests never depend on (or touch) the developer's downloaded weights.
"""

from __future__ import annotations

import os
import subprocess
import wave
from pathlib import Path

import pytest

from app.engine import llamacpp_engine as mod
from app.engine.asr_interface import (
    BACKEND_LLAMACPP_Q8,
    BACKEND_TRANSFORMERS,
    ASRSettings,
    ModelLoadError,
    TranscriptionError,
)
from app.engine.engine_factory import create_asr_engine
from app.engine.llamacpp_engine import (
    LlamaCppEngine,
    collapse_repetitions,
    effective_context_tokens,
    find_gguf_files,
    find_llama_cli,
    parse_mtmd_output,
)

CLI_NAME = "llama-mtmd-cli.exe" if os.name == "nt" else "llama-mtmd-cli"
MODEL_NAME = "moulsot.v0.3.Q8_0.gguf"
MMPROJ_NAME = "moulsot.v0.3.mmproj-Q8_0.gguf"
VERSION_LINE = "version: 1.2.0-dev (build 13681, commit 1d113fe07)"


@pytest.fixture(autouse=True)
def isolate_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent auto-discovery from finding the real models/ or PATH binaries."""
    monkeypatch.setattr(mod, "_search_roots", lambda data_dir: [])
    monkeypatch.setattr(mod.shutil, "which", lambda name: None)
    for var in ("DARIJA_GGUF_DIR", "MOULSOT_GGUF_DIR", "DARIJA_LLAMA_DIR", "LLAMA_CPP_DIR"):
        monkeypatch.delenv(var, raising=False)


def _make_gguf_dir(root: Path) -> Path:
    d = root / "moulsot-q8"
    d.mkdir(parents=True)
    (d / MODEL_NAME).write_bytes(b"fake-model")
    (d / MMPROJ_NAME).write_bytes(b"fake-mmproj")
    return d


def _make_llama_dir(root: Path) -> Path:
    d = root / "llama.cpp" / "bin"
    d.mkdir(parents=True)
    (d / CLI_NAME).write_bytes(b"fake-cli")
    return d


def _write_silence_wav(path: Path, seconds: float = 1.0) -> Path:
    frames = int(round(seconds * 16000))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * frames)
    return path


def _fake_completed(stdout: str = "", stderr: str = "", returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(
        args=[], returncode=returncode, stdout=stdout.encode("utf-8"), stderr=stderr.encode("utf-8")
    )


def _ready_engine(tmp_path: Path, transcribe_runner, **settings_kwargs) -> LlamaCppEngine:
    """Build a loaded engine whose runner answers --version and delegates the rest."""
    gguf_dir = _make_gguf_dir(tmp_path / "models")
    llama_dir = _make_llama_dir(tmp_path / "runtime")
    settings = ASRSettings(gguf_dir=str(gguf_dir), llama_cpp_dir=str(llama_dir), **settings_kwargs)

    def runner(cmd, timeout):
        if "--version" in cmd:
            return _fake_completed(VERSION_LINE)
        return transcribe_runner(cmd, timeout)

    engine = LlamaCppEngine(settings, data_dir=tmp_path / "data", runner=runner)
    engine.load()
    return engine


# --------------------------------------------------------------- discovery


def test_find_gguf_files_explicit_dir(tmp_path: Path) -> None:
    d = _make_gguf_dir(tmp_path)
    found = find_gguf_files(str(d))
    assert found is not None
    model, mmproj = found
    assert model.name == MODEL_NAME
    assert mmproj.name == MMPROJ_NAME


def test_find_gguf_files_prefers_q8(tmp_path: Path) -> None:
    d = tmp_path / "g"
    d.mkdir()
    (d / "moulsot.v0.3.Q4_K_M.gguf").write_bytes(b"x")
    (d / MODEL_NAME).write_bytes(b"y")
    (d / "moulsot.v0.3.mmproj-f16.gguf").write_bytes(b"x")
    (d / MMPROJ_NAME).write_bytes(b"y")
    found = find_gguf_files(str(d))
    assert found is not None
    model, mmproj = found
    assert model.name == MODEL_NAME
    assert mmproj.name == MMPROJ_NAME


def test_find_gguf_files_missing_returns_none(tmp_path: Path) -> None:
    assert find_gguf_files(str(tmp_path / "nope"), data_dir=tmp_path / "empty") is None


def test_find_gguf_files_env_var(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = _make_gguf_dir(tmp_path)
    monkeypatch.setenv("DARIJA_GGUF_DIR", str(d))
    found = find_gguf_files("", data_dir=tmp_path / "empty-data")
    assert found is not None
    assert found[0].name == MODEL_NAME


def test_find_gguf_files_root_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "root"
    _make_gguf_dir(root / "models")
    monkeypatch.setattr(mod, "_search_roots", lambda data_dir: [root])
    found = find_gguf_files("", data_dir=tmp_path / "empty")
    assert found is not None and found[0].name == MODEL_NAME


def test_find_llama_cli_explicit_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = _make_llama_dir(tmp_path)
    found = find_llama_cli(str(d))
    assert found is not None
    cli, runtime_dir = found
    assert cli.name == CLI_NAME
    assert runtime_dir == d

    monkeypatch.setenv("DARIJA_LLAMA_DIR", str(d))
    found2 = find_llama_cli("", data_dir=tmp_path / "empty")
    assert found2 is not None and found2[0].name == CLI_NAME


def test_find_llama_cli_root_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "root"
    _make_llama_dir(root / "models")
    monkeypatch.setattr(mod, "_search_roots", lambda data_dir: [root])
    found = find_llama_cli("", data_dir=tmp_path / "empty")
    assert found is not None and found[0].name == CLI_NAME


def test_find_llama_cli_missing_returns_none(tmp_path: Path) -> None:
    assert find_llama_cli(str(tmp_path / "nope"), data_dir=tmp_path / "empty") is None


# ---------------------------------------------------------------- parsing


def test_parse_mtmd_output_standard() -> None:
    text, lang = parse_mtmd_output("\n\nlanguage Arabic<asr_text>السلام عليكم\n\n\n")
    assert lang == "Arabic"
    assert text == "السلام عليكم"


def test_parse_mtmd_output_without_tag() -> None:
    text, lang = parse_mtmd_output("language French\nbonjour")
    assert lang == "French"
    assert text == "bonjour"


def test_parse_mtmd_output_plain_text() -> None:
    text, lang = parse_mtmd_output("just some transcript")
    assert lang is None
    assert text == "just some transcript"


def test_parse_mtmd_output_none_language_is_empty() -> None:
    text, lang = parse_mtmd_output("language None<asr_text>ignored")
    assert text == ""
    assert lang is None


def test_parse_mtmd_output_strips_ansi() -> None:
    text, lang = parse_mtmd_output("\x1b[32mlanguage Arabic<asr_text>ok\x1b[0m")
    assert lang == "Arabic"
    assert text == "ok"


def test_collapse_repetitions_pattern() -> None:
    collapsed = collapse_repetitions("مرحبا " * 30)
    assert collapsed.count("مرحبا") < 5
    assert collapse_repetitions("normal text without loops") == "normal text without loops"


def test_effective_context_tokens() -> None:
    assert effective_context_tokens(0) == mod.MIN_CONTEXT_TOKENS
    assert effective_context_tokens(40.44) == mod.MIN_CONTEXT_TOKENS
    assert effective_context_tokens(600) == 600 * 16 + mod.CONTEXT_MARGIN_TOKENS
    assert effective_context_tokens(100000) == mod.MAX_CONTEXT_TOKENS


# ----------------------------------------------------------- command build


def test_build_command_uses_caps_and_marker() -> None:
    engine = LlamaCppEngine(ASRSettings(max_new_tokens=4096, device="cuda"))
    paths = mod.LlamaCppPaths(
        cli=Path("cli.exe"),
        runtime_dir=Path("bin"),
        model=Path("m.gguf"),
        mmproj=Path("mm.gguf"),
        gguf_dir=Path("."),
    )
    cmd = engine._build_command(paths, "audio.wav", 40.44, 99, 4096)
    assert cmd[0] == "cli.exe"
    assert "-m" in cmd and "m.gguf" in cmd
    assert "--mmproj" in cmd and "mm.gguf" in cmd
    assert "--audio" in cmd and "audio.wav" in cmd
    assert cmd[cmd.index("-p") + 1] == mod.MEDIA_MARKER
    assert cmd[cmd.index("-n") + 1] == "4096"
    assert cmd[cmd.index("-ngl") + 1] == "99"
    assert "--temp" in cmd and cmd[cmd.index("--temp") + 1] == "0"
    assert "--no-warmup" in cmd


def test_build_command_cpu_has_no_gpu_layers() -> None:
    engine = LlamaCppEngine(ASRSettings(device="cpu"))
    paths = mod.LlamaCppPaths(Path("c"), Path("b"), Path("m"), Path("mm"), Path("."))
    cmd = engine._build_command(paths, "a.wav", 10, engine._gpu_layers(False), 96)
    assert cmd[cmd.index("-ngl") + 1] == "0"


# --------------------------------------------------------------- transcribe


def test_transcribe_parses_output_and_provenance(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def runner(cmd, timeout):
        calls.append(cmd)
        return _fake_completed("\n\nlanguage Arabic<asr_text>نتغدا مرحبا\n\n")

    engine = _ready_engine(tmp_path, runner, max_new_tokens=4096, device="cuda")
    wav = _write_silence_wav(tmp_path / "clip.wav", 40.44)
    result = engine.transcribe(str(wav))

    assert result.text == "نتغدا مرحبا"
    assert result.language == "Arabic"
    assert result.has_timestamps is False
    assert len(result.segments) == 1
    assert result.segments[0].start_seconds is None
    assert result.model_id == "atlasia/moulsot.v0.3"
    assert result.dtype.startswith("q8_0")
    assert result.device == "cuda"
    assert result.elapsed_seconds > 0
    assert result.peak_vram_allocated_bytes is None
    raw = result.raw_output
    assert raw["gguf"]["model_file"] == MODEL_NAME
    assert raw["gguf"]["model_sha256"] == mod.Q8_MODEL_SHA256
    assert raw["sampling"]["max_new_tokens"] == 4096  # configured floor wins for short files
    assert raw["sampling"]["gpu_layers"] == 99
    assert len(calls) == 1


def test_transcribe_cpu_device(tmp_path: Path) -> None:
    def runner(cmd, timeout):
        return _fake_completed("language Arabic<asr_text>ok")

    engine = _ready_engine(tmp_path, runner, device="cpu")
    wav = _write_silence_wav(tmp_path / "clip.wav", 5)
    result = engine.transcribe(str(wav))
    assert result.device == "cpu"


def test_transcribe_retries_on_cpu_after_cuda_failure(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def runner(cmd, timeout):
        calls.append(list(cmd))
        if len(calls) == 1:
            return _fake_completed("", "error: CUDA device init failed", 1)
        return _fake_completed("language Arabic<asr_text>ok")

    engine = _ready_engine(tmp_path, runner, device="auto")
    wav = _write_silence_wav(tmp_path / "clip.wav", 5)
    result = engine.transcribe(str(wav))
    assert len(calls) == 2
    assert calls[0][calls[0].index("-ngl") + 1] == "99"
    assert calls[1][calls[1].index("-ngl") + 1] == "0"
    assert result.device == "cpu"
    assert result.text == "ok"


def test_transcribe_nonzero_exit_raises(tmp_path: Path) -> None:
    def runner(cmd, timeout):
        return _fake_completed("", "some fatal llama.cpp error", 1)

    engine = _ready_engine(tmp_path, runner, device="cpu")
    wav = _write_silence_wav(tmp_path / "clip.wav", 5)
    with pytest.raises(TranscriptionError, match="llama.cpp transcription failed"):
        engine.transcribe(str(wav))


def test_transcribe_oom_raises(tmp_path: Path) -> None:
    from app.engine.asr_interface import ASROutOfMemoryError

    def runner(cmd, timeout):
        return _fake_completed("", "CUDA error: out of memory", 1)

    engine = _ready_engine(tmp_path, runner, device="cpu")
    wav = _write_silence_wav(tmp_path / "clip.wav", 5)
    with pytest.raises(ASROutOfMemoryError):
        engine.transcribe(str(wav))


def test_transcribe_timeout_raises(tmp_path: Path) -> None:
    def runner(cmd, timeout):
        raise subprocess.TimeoutExpired(cmd, timeout)

    engine = _ready_engine(tmp_path, runner, device="cpu")
    wav = _write_silence_wav(tmp_path / "clip.wav", 5)
    with pytest.raises(TranscriptionError, match="timed out"):
        engine.transcribe(str(wav))


def test_transcribe_rejects_bad_wav(tmp_path: Path) -> None:
    def runner(cmd, timeout):  # pragma: no cover - must not be called
        raise AssertionError("runner should not be called for an invalid WAV")

    engine = _ready_engine(tmp_path, runner)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"RIFF....WAVEfmt not-a-wav")
    with pytest.raises(TranscriptionError):
        engine.transcribe(str(bad))


def test_load_missing_weights_raises_actionable_error(tmp_path: Path) -> None:
    def runner(cmd, timeout):  # pragma: no cover - must not be called
        raise AssertionError("runner should not be called")

    settings = ASRSettings(
        gguf_dir=str(tmp_path / "missing-gguf"),
        llama_cpp_dir=str(tmp_path / "missing-llama"),
    )
    engine = LlamaCppEngine(settings, data_dir=tmp_path / "data", runner=runner)
    with pytest.raises(ModelLoadError, match="Q8_0 GGUF"):
        engine.load()
    assert engine.status == "error"


def test_load_missing_runtime_raises_actionable_error(tmp_path: Path) -> None:
    def runner(cmd, timeout):  # pragma: no cover - must not be called
        raise AssertionError("runner should not be called")

    gguf_dir = _make_gguf_dir(tmp_path / "models")
    settings = ASRSettings(gguf_dir=str(gguf_dir), llama_cpp_dir=str(tmp_path / "missing-llama"))
    engine = LlamaCppEngine(settings, data_dir=tmp_path / "data", runner=runner)
    with pytest.raises(ModelLoadError, match="llama-mtmd-cli"):
        engine.load()


def test_load_runtime_version_failure_raises(tmp_path: Path) -> None:
    def runner(cmd, timeout):
        return _fake_completed("", "failed to load CUDA backend", 1)

    gguf_dir = _make_gguf_dir(tmp_path / "models")
    llama_dir = _make_llama_dir(tmp_path / "runtime")
    settings = ASRSettings(gguf_dir=str(gguf_dir), llama_cpp_dir=str(llama_dir))
    engine = LlamaCppEngine(settings, data_dir=tmp_path / "data", runner=runner)
    with pytest.raises(ModelLoadError, match="llama-mtmd-cli failed to start"):
        engine.load()
    assert engine.status == "error"


# ---------------------------------------------------------------- factory


def test_factory_selects_backends() -> None:
    gg = create_asr_engine(ASRSettings(backend=BACKEND_LLAMACPP_Q8))
    assert isinstance(gg, LlamaCppEngine)
    tr = create_asr_engine(ASRSettings(backend=BACKEND_TRANSFORMERS))
    assert type(tr).__name__ == "MoulsotEngine"
    with pytest.raises(ModelLoadError, match="Unknown ASR backend"):
        create_asr_engine(ASRSettings(backend="whisper"))
