"""File picker, drag-and-drop validation, and display formatting helpers."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QWidget

from app.engine.media_extract import (
    AUDIO_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    UnsupportedMediaError,
    media_type_for_extension,
)


def _pattern(exts: set[str]) -> str:
    return " ".join(f"*{e}" for e in sorted(exts))


MEDIA_FILE_FILTER = ";;".join(
    [
        f"Audio and video files ({_pattern(SUPPORTED_EXTENSIONS)})",
        f"Audio files ({_pattern(AUDIO_EXTENSIONS)})",
        f"Video files ({_pattern(SUPPORTED_EXTENSIONS - AUDIO_EXTENSIONS)})",
        "All files (*)",
    ]
)


def choose_media_file(parent: QWidget | None = None, start_dir: str = "") -> str | None:
    path, _ = QFileDialog.getOpenFileName(
        parent,
        "Open media file",
        start_dir,
        MEDIA_FILE_FILTER,
    )
    return path or None


def validate_media_path(path: str | Path) -> Path:
    """Quick local validation before probing with FFprobe.

    Raises ``UnsupportedMediaError`` for unsupported extensions and
    ``FileNotFoundError`` for missing files.
    """
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")
    if media_type_for_extension(p.suffix) is None:
        raise UnsupportedMediaError(
            f"Unsupported file type '{p.suffix or '(none)'}' for '{p.name}'. "
            "Choose a WAV, MP3, M4A, FLAC, OGG, AAC, MP4, MKV, MOV, AVI or WebM file."
        )
    return p


def first_supported_path(paths: list[str]) -> str | None:
    """Return the first local path from a drag-and-drop payload."""
    for raw in paths:
        p = Path(raw)
        if p.is_file() and media_type_for_extension(p.suffix) is not None:
            return str(p)
    return None


def format_size(size_bytes: int | None) -> str:
    if size_bytes is None or size_bytes < 0:
        return "—"
    size = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"
