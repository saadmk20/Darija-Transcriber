import subprocess
import wave

import pytest

from app.engine.asr_interface import ASRSettings, BACKEND_FIHRIA
from app.engine.engine_factory import create_asr_engine
from app.engine.fihria_engine import (
    FIHRIA_MODEL, FIHRIA_PROJECTOR, FIHRIA_MODEL_ID, FIHRIA_REVISION,
    FihriaEngine, find_fihria_files,
)
from app.engine.asr_interface import ModelLoadError
from app.services.settings_service import AppSettings


def test_fihria_requires_matching_pair(tmp_path):
    (tmp_path / FIHRIA_MODEL).write_bytes(b"model")
    (tmp_path / "mmproj-moulsot.gguf").write_bytes(b"wrong projector")
    assert find_fihria_files(str(tmp_path)) is None
    (tmp_path / FIHRIA_PROJECTOR).write_bytes(b"projector")
    assert find_fihria_files(str(tmp_path)) == (tmp_path / FIHRIA_MODEL, tmp_path / FIHRIA_PROJECTOR)


def test_fihria_factory_command_and_provenance(tmp_path, monkeypatch):
    (tmp_path / FIHRIA_MODEL).write_bytes(b"model")
    (tmp_path / FIHRIA_PROJECTOR).write_bytes(b"projector")
    cli = tmp_path / "llama-mtmd-cli.exe"
    cli.touch()
    audio = tmp_path / "audio.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(16000 * 2))
    commands = []

    def runner(cmd, timeout):
        commands.append(cmd)
        output = b"version: build 13681" if "--version" in cmd else "language Darija<asr_text>سلام".encode()
        return subprocess.CompletedProcess(cmd, 0, output, b"")

    settings = ASRSettings(backend=BACKEND_FIHRIA, fihria_dir=str(tmp_path), llama_cpp_dir=str(tmp_path))
    assert isinstance(create_asr_engine(settings), FihriaEngine)
    engine = FihriaEngine(settings, runner=runner)
    monkeypatch.setattr(engine, "_verify_pair", lambda pair: None)
    result = engine.transcribe(str(audio))
    command = commands[-1]
    assert command[command.index("-p") + 1] == " "
    assert command[command.index("-c") + 1] == "8192"
    assert command[command.index("-n") + 1] == "512"
    assert "--jinja" in command
    assert result.text == "سلام"
    assert result.model_id == FIHRIA_MODEL_ID
    assert result.model_revision == FIHRIA_REVISION
    assert result.raw_output["gguf"]["model_file"] == FIHRIA_MODEL


def test_fihria_rejects_old_runtime(tmp_path, monkeypatch):
    (tmp_path / FIHRIA_MODEL).write_bytes(b"model")
    (tmp_path / FIHRIA_PROJECTOR).write_bytes(b"projector")
    (tmp_path / "llama-mtmd-cli.exe").touch()
    engine = FihriaEngine(
        ASRSettings(fihria_dir=str(tmp_path), llama_cpp_dir=str(tmp_path)),
        runner=lambda cmd, timeout: subprocess.CompletedProcess(cmd, 0, b"build 9000", b""),
    )
    monkeypatch.setattr(engine, "_verify_pair", lambda pair: None)
    with pytest.raises(ModelLoadError, match="9199"):
        engine.load()


def test_fihria_rejects_wrong_weights(tmp_path):
    (tmp_path / FIHRIA_MODEL).write_bytes(b"wrong")
    (tmp_path / FIHRIA_PROJECTOR).write_bytes(b"wrong")
    engine = FihriaEngine(ASRSettings(fihria_dir=str(tmp_path)))
    with pytest.raises(ModelLoadError, match="checksum mismatch"):
        engine.load()


def test_fihria_settings_roundtrip(tmp_path):
    settings = AppSettings.from_dict({"engine_backend": BACKEND_FIHRIA, "fihria_dir": str(tmp_path)})
    assert settings.asr_settings().fihria_dir == str(tmp_path)
    assert settings.asr_settings().backend == BACKEND_FIHRIA
    assert settings.asr_settings().model_id == FIHRIA_MODEL_ID
    assert settings.asr_settings().model_revision == FIHRIA_REVISION
