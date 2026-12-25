"""Application-wide constants and path resolution.

Everything user-generated lives under a single data directory (default:
``%LOCALAPPDATA%\\DarijaTranscriber`` on Windows). Source media is never
copied into that directory; only the SQLite database, settings, logs and
extracted ASR audio cache are stored there.
"""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

APP_NAME = "DarijaTranscriber"
APP_DISPLAY_NAME = "Darija Transcription Studio"
APP_VERSION = "0.1.0"
ORGANIZATION_NAME = "DarijaTranscriber"

# Verified against https://huggingface.co/atlasia/moulsot.v0.3 (model card download 2026-12-24).
DEFAULT_MODEL_ID = "atlasia/moulsot.v0.3"
DEFAULT_MODEL_REVISION = "8ae8d752ab4218c84e59a7b2ce69becb30cc6393"
DEFAULT_LANGUAGE_MODE = "darija_multilingual"
DEFAULT_ASR_LANGUAGE = "Arabic"  # Qwen3-ASR language token used by the MoulSot model card

# Data-directory override is intended for tests and portable installs.
DATA_DIR_ENV = "DARIJA_TRANSCRIBER_HOME"


def default_data_dir() -> Path:
    """Return the per-user application data directory."""
    override = os.environ.get(DATA_DIR_ENV)
    if override:
        return Path(override).expanduser().resolve()
    if platform.system() == "Windows":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / APP_NAME
    return Path.home() / ".local" / "share" / "darija-transcriber"


def bundled_tools_dir() -> Path | None:
    """Return the read-only ``tools`` directory shipped inside a frozen build, if any.

    PyInstaller sets ``sys._MEIPASS`` to the bundle directory (``_internal`` in a
    onedir build). Source checkouts and tests are never frozen, so this returns
    ``None`` there.
    """
    bundle_root = getattr(sys, "_MEIPASS", None)
    if not bundle_root:
        return None
    candidate = Path(bundle_root) / "tools"
    return candidate if candidate.is_dir() else None


@dataclass(frozen=True)
class AppPaths:
    """Resolved filesystem locations used by the application."""

    data_dir: Path
    db_path: Path
    settings_path: Path
    cache_dir: Path
    log_dir: Path
    tools_dir: Path

    @classmethod
    def from_data_dir(cls, data_dir: str | os.PathLike[str] | None = None) -> "AppPaths":
        root = Path(data_dir).expanduser().resolve() if data_dir else default_data_dir()
        return cls(
            data_dir=root,
            db_path=root / "darija_transcriber.sqlite3",
            settings_path=root / "settings.json",
            cache_dir=root / "cache" / "audio",
            log_dir=root / "logs",
            tools_dir=root / "tools",
        )

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def project_cache_dir(self, project_id: str) -> Path:
        return self.cache_dir / project_id

    def project_audio_path(self, project_id: str) -> Path:
        return self.project_cache_dir(project_id) / "audio.wav"
