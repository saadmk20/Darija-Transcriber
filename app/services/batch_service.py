"""Sequential batch transcription with independent saved projects."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from app.engine.asr_interface import ASREngine, PartialCallback, ProgressCallback
from app.engine.media_extract import probe_media, require_ffmpeg
from app.services.transcription_service import TranscriptionService


@dataclass
class BatchResult:
    completed: list[str] = field(default_factory=list)
    errors: list[tuple[str, str]] = field(default_factory=list)
    stopped: bool = False


def transcribe_batch(
    paths: list[str], service: TranscriptionService, engine: ASREngine, *,
    ffmpeg_path: str = "", progress: ProgressCallback | None = None,
    partial: PartialCallback | None = None, stop: threading.Event | None = None,
    on_item: Callable[[int, str, str, str], None] | None = None,
    project_ids: list[str] | None = None,
) -> BatchResult:
    result = BatchResult()
    if not paths:
        return result
    tools = require_ffmpeg(ffmpeg_path or None, service.paths.tools_dir)
    if not engine.is_loaded:
        engine.load(progress=lambda phase, _: progress(phase, None) if progress else None)
    for index, path in enumerate(paths):
        if stop and stop.is_set():
            result.stopped = True
            if on_item:
                for pending in range(index, len(paths)):
                    on_item(pending, "Stopped", "", project_ids[pending] if project_ids else "")
            break
        name = Path(path).name
        prefix = f"File {index + 1}/{len(paths)} · {name}"
        project = None
        try:
            if on_item:
                on_item(index, "Running", "", project_ids[index] if project_ids else "")
            if progress:
                progress(prefix, index / len(paths))
            media = probe_media(path, tools)
            if not media.has_audio:
                raise ValueError("Media has no audio track.")
            project = service.project_service.get(project_ids[index]) if project_ids and project_ids[index] else None
            if project is None:
                project = service.project_service.create_project(media, path)
            if on_item:
                on_item(index, "Running", "", project.project_id)
            service.transcribe(
                project, engine, ffmpeg_path=ffmpeg_path,
                progress=lambda phase, _, i=index, p=prefix: progress(
                    f"{p} · {phase}", i / len(paths)
                ) if progress else None,
                partial=lambda text, n=name: partial(f"{n}\n\n{text}") if partial else None,
            )
            result.completed.append(project.project_id)
            if on_item:
                on_item(index, "Completed", "", project.project_id)
        except Exception as exc:
            result.errors.append((name, str(exc)))
            if on_item:
                on_item(index, "Failed", str(exc), project.project_id if project else "")
        if progress:
            progress(prefix, (index + 1) / len(paths))
    return result
