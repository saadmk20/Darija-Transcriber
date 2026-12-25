"""Transcript export: TXT (MVP), JSON, and validated-timestamp SRT/VTT."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Union

from app.engine.timestamps import segments_to_srt, segments_to_vtt
from app.models.project import Project
from app.models.transcript import TimestampUnavailableError, Transcript

ExportTarget = Union[Project, Transcript]


class ExportError(ValueError):
    """Raised when a transcript cannot be exported."""


def _final_text(target: ExportTarget) -> str:
    if isinstance(target, Project):
        return target.final_text
    return target.final_text


def _segments(target: ExportTarget):
    return target.transcript.segments if isinstance(target, Project) else target.segments


def _atomic_write_text(path: str | os.PathLike[str], text: str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, destination)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return destination


def export_txt(target: ExportTarget, destination: str | os.PathLike[str]) -> Path:
    """Export the final (edited if present, otherwise raw) transcript as UTF-8 TXT."""
    text = _final_text(target)
    if not text.strip():
        raise ExportError("There is no transcript to export yet.")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.endswith("\n"):
        normalized += "\n"
    return _atomic_write_text(destination, normalized)


def export_json(project: Project, destination: str | os.PathLike[str]) -> Path:
    """Export project metadata and segments, including available timestamps, as UTF-8 JSON."""
    if not project.final_text.strip():
        raise ExportError("There is no transcript to export yet.")
    payload = json.dumps(project.to_internal_dict(), ensure_ascii=False, indent=2)
    return _atomic_write_text(destination, payload + "\n")


def export_markdown(target: ExportTarget, destination: str | os.PathLike[str]) -> Path:
    """Export the final transcript as Markdown, retaining available audio ranges."""
    from app.engine.audio_preprocess import format_duration

    if not _final_text(target).strip():
        raise ExportError("There is no transcript to export yet.")
    title = Path(target.source_filename).stem if isinstance(target, Project) else "Transcript"
    lines = [f"# {title or 'Transcript'}", ""]
    segments = _segments(target)
    if segments and all(s.has_timestamps for s in segments if s.text.strip()):
        for segment in segments:
            if segment.text.strip():
                lines.extend([f"**{format_duration(segment.start_seconds)} – {format_duration(segment.end_seconds)}**",
                              "", segment.text, ""])
    else:
        lines.append(_final_text(target))
    return _atomic_write_text(destination, "\n".join(lines).rstrip() + "\n")


def export_srt(target: ExportTarget, destination: str | os.PathLike[str]) -> Path:
    """Export SubRip only when validated segment timestamps exist."""
    content = segments_to_srt(_segments(target))
    return _atomic_write_text(destination, content + "\n")


def export_vtt(target: ExportTarget, destination: str | os.PathLike[str]) -> Path:
    """Export WebVTT only when validated segment timestamps exist."""
    content = segments_to_vtt(_segments(target))
    return _atomic_write_text(destination, content + "\n")


__all__ = [
    "ExportError",
    "TimestampUnavailableError",
    "export_json",
    "export_markdown",
    "export_srt",
    "export_txt",
    "export_vtt",
]
