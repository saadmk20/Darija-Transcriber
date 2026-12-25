"""User settings persistence (JSON in the app data directory)."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from app.config import (
    DEFAULT_ASR_LANGUAGE,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
)
from app.engine.asr_interface import (
    BACKEND_CHOICES,
    BACKEND_LLAMACPP_Q8,
    ASRSettings,
)

logger = logging.getLogger(__name__)


@dataclass
class AppSettings:
    """All user-configurable settings."""

    ffmpeg_path: str = ""
    # Engine backend: "llamacpp_q8" (default, MoulSot Q8_0 GGUF via llama.cpp)
    # or "transformers" (MoulSot BF16 via qwen-asr/PyTorch).
    engine_backend: str = BACKEND_LLAMACPP_Q8
    gguf_dir: str = ""  # folder with Q8_0 GGUF + mmproj (empty = auto-detect)
    fihria_dir: str = ""
    llama_cpp_dir: str = ""  # folder with llama-mtmd-cli (empty = auto-detect)
    model_id: str = DEFAULT_MODEL_ID
    model_revision: str = DEFAULT_MODEL_REVISION
    local_model_dir: str = ""
    local_files_only: bool = False
    device: str = "auto"  # auto | cuda | cpu
    dtype: str = "auto"  # auto | bfloat16 | float16 | float32
    language: str = DEFAULT_ASR_LANGUAGE  # "Arabic" or "auto"
    max_new_tokens: int = 4096
    max_inference_batch_size: int = 1
    # Diagnostics logging is opt-in; transcript/audio content is never logged by default.
    diagnostics_logging: bool = False
    model_preset: str = ""
    models_dir: str = ""
    setup_completed: bool = False

    def asr_settings(self) -> ASRSettings:
        dtype = self.dtype if self.dtype in ("auto", "bfloat16", "float16", "float32") else "auto"
        device = self.device if self.device in ("auto", "cuda", "cpu") else "auto"
        backend = self.engine_backend if self.engine_backend in BACKEND_CHOICES else BACKEND_LLAMACPP_Q8
        model_id = self.model_id or DEFAULT_MODEL_ID
        revision = (self.model_revision or None) if not self.local_model_dir else None
        if backend == "fihria_1_7b":
            from app.engine.fihria_engine import FIHRIA_MODEL_ID, FIHRIA_REVISION

            model_id, revision = FIHRIA_MODEL_ID, FIHRIA_REVISION
        gguf_dir, fihria_dir = self.gguf_dir.strip(), self.fihria_dir.strip()
        if self.model_preset:
            from app.services.model_catalog import CATALOG
            from app.config import default_data_dir
            preset = CATALOG.get(self.model_preset)
            if preset:
                root = Path(self.models_dir).expanduser() if self.models_dir else default_data_dir() / 'models'
                folder = str(preset.folder(root))
                backend = 'fihria_1_7b' if preset.family == 'fihria' else BACKEND_LLAMACPP_Q8
                model_id, revision = preset.repo, preset.revision
                if preset.family == 'fihria':
                    fihria_dir = folder
                else:
                    gguf_dir = folder
        return ASRSettings(
            model_id=model_id,
            model_revision=revision,
            local_model_dir=self.local_model_dir.strip(),
            device=device,  # type: ignore[arg-type]
            dtype=dtype,  # type: ignore[arg-type]
            language=self.language or DEFAULT_ASR_LANGUAGE,
            max_new_tokens=max(1, int(self.max_new_tokens)),
            max_inference_batch_size=max(1, int(self.max_inference_batch_size)),
            local_files_only=bool(self.local_files_only),
            backend=backend,
            gguf_dir=gguf_dir,
            fihria_dir=fihria_dir,
            llama_cpp_dir=self.llama_cpp_dir.strip(),
            model_preset=self.model_preset,
        )

    def load_key(self) -> tuple[Any, ...]:
        return (self.ffmpeg_path, *self.asr_settings().load_key())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AppSettings":
        data = data or {}
        valid = {f.name for f in fields(cls)}
        defaults = cls()
        kwargs: dict[str, Any] = {}
        for name in valid:
            if name not in data:
                continue
            value = data[name]
            default = getattr(defaults, name)
            try:
                if isinstance(default, bool):
                    if isinstance(value, str):
                        value = value.strip().lower() in ("1", "true", "yes", "on")
                    else:
                        value = bool(value)
                elif isinstance(default, int):
                    value = int(value)
                elif isinstance(default, str):
                    value = str(value)
                kwargs[name] = value
            except (TypeError, ValueError):
                continue
        settings = cls(**kwargs)
        from app.services.model_catalog import CATALOG
        if settings.model_preset and settings.model_preset not in CATALOG:
            settings.model_preset = ''
            settings.setup_completed = False
        return settings


class SettingsService:
    def __init__(self, settings_path: str | Path) -> None:
        self.path = Path(settings_path)
        self._settings: AppSettings | None = None

    def load(self) -> AppSettings:
        if self._settings is not None:
            return self._settings
        if self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self._settings = AppSettings.from_dict(raw if isinstance(raw, dict) else {})
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Could not read settings (%s); using defaults.", exc)
                self._settings = AppSettings()
        else:
            self._settings = AppSettings()
        return self._settings

    def save(self, settings: AppSettings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(
            json.dumps(settings.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)
        self._settings = settings

    def update(self, settings: AppSettings) -> AppSettings:
        self.save(settings)
        return settings
