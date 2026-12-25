"""Transcription orchestration: media validation, extraction, ASR, persistence."""

from __future__ import annotations

import logging
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.config import AppPaths
from app.data.checkpoints import CheckpointStore, source_fingerprint
from app.engine.asr_interface import ASREngine, ASRResult, PartialCallback
from app.engine.audio_chunks import CHUNK_SECONDS
from app.engine.audio_preprocess import AudioFormatError, format_duration, validate_asr_wav
from app.engine.media_extract import (
    ExtractionResult,
    MediaInfo,
    probe_media,
    require_ffmpeg,
)
from app.engine import media_extract
from app.models.project import Project
from app.services.project_service import ProjectService
from app.services.chunk_transcription import transcribe_chunks
from app.engine.audio_activity import slice_audio

logger = logging.getLogger(__name__)

PhaseCallback = Callable[[str, float | None], None]


@dataclass
class PreparedAudio:
    media: MediaInfo
    extraction: ExtractionResult
    reused_cache: bool = False


class TranscriptionService:
    def __init__(self, paths: AppPaths, project_service: ProjectService) -> None:
        self.paths = paths
        self.project_service = project_service

    @property
    def checkpoints(self) -> CheckpointStore:
        return CheckpointStore(self.project_service.repository.db)

    def _safe_progress(self, progress: PhaseCallback | None, phase: str, fraction: float | None) -> None:
        if progress is not None:
            try:
                progress(phase, fraction)
            except Exception:  # progress UI failures must never break transcription
                logger.debug("Progress callback raised", exc_info=True)

    def prepare_audio(
        self,
        project: Project,
        ffmpeg_path: str = "",
        progress: PhaseCallback | None = None,
    ) -> PreparedAudio:
        """Validate the source media and make sure 16 kHz mono cached audio exists."""
        source = project.source_path
        fingerprint = source_fingerprint(source)
        self._safe_progress(progress, "Checking media file…", None)
        tools = require_ffmpeg(ffmpeg_path or None, self.paths.tools_dir)
        media = probe_media(source, tools)
        if not media.has_audio:
            raise media_extract.NoAudioStreamError(
                f"'{media.filename}' has no audio track, so there is nothing to transcribe."
            )

        # Persist refreshed media metadata.
        project.source_path = media.path
        project.source_filename = media.filename
        project.file_size_bytes = media.size_bytes
        project.duration_seconds = media.duration_seconds
        project.media_type = media.media_type

        cache_path = self.paths.project_audio_path(project.project_id)
        reused = False
        extraction: ExtractionResult | None = None
        if (project.audio_cache_path == str(cache_path) and cache_path.is_file()
                and project.settings.get("source_sha256") == fingerprint):
            try:
                wav_info = validate_asr_wav(cache_path)
                reused = True
                extraction = ExtractionResult(
                    source_path=media.path,
                    output_path=str(cache_path),
                    duration_seconds=wav_info.duration_seconds,
                    elapsed_seconds=0.0,
                    file_size_bytes=cache_path.stat().st_size,
                )
                self._safe_progress(progress, "Using cached extracted audio", 1.0)
            except AudioFormatError:
                extraction = None
                reused = False
        if extraction is None:
            self._safe_progress(progress, "Extracting audio (FFmpeg)…", 0.0)
            extraction = media_extract.extract_asr_audio(
                source,
                cache_path,
                ffmpeg_tools=tools,
                duration_hint=media.duration_seconds,
                progress=lambda frac: self._safe_progress(progress, "Extracting audio (FFmpeg)…", frac),
            )
        project.audio_cache_path = extraction.output_path
        project.settings["source_sha256"] = fingerprint
        if media.duration_seconds is None:
            media = MediaInfo(**{**media.__dict__, "duration_seconds": extraction.duration_seconds})
            project.duration_seconds = extraction.duration_seconds
        self.project_service.save(project)
        logger.info(
            "Prepared audio for project %s: %.2fs, extraction=%.2fs, cached=%s",
            project.project_id,
            extraction.duration_seconds,
            extraction.elapsed_seconds,
            reused,
        )
        return PreparedAudio(media=media, extraction=extraction, reused_cache=reused)

    def transcribe(
        self,
        project: Project,
        engine: ASREngine,
        ffmpeg_path: str = "",
        progress: PhaseCallback | None = None,
        partial: PartialCallback | None = None,
        stop=None,
    ) -> tuple[Project, ASRResult]:
        """Full pipeline: prepare audio -> ensure model loaded -> transcribe -> save."""
        prepared = self.prepare_audio(project, ffmpeg_path, progress)

        if not getattr(engine, "is_loaded", False):
            self._safe_progress(progress, "Loading selected model…", None)
            engine.load(progress=lambda phase, frac: self._safe_progress(progress, phase, None))

        self._safe_progress(progress, "Transcribing audio…", None)
        settings = getattr(engine, "settings", None)
        def file_identity(path):
            if not path:
                return None
            file = Path(path)
            if not file.is_file():
                return str(file)
            stat = file.stat()
            return (str(file), stat.st_size, stat.st_mtime_ns)

        signature = json.dumps({
            "version": 1, "chunk_seconds": CHUNK_SECONDS,
            "engine": type(engine).__name__, "settings": settings.load_key() if settings else None,
            "language": getattr(settings, "language", None),
            "model": file_identity(getattr(engine, "model_path", "")),
            "projection": file_identity(getattr(engine, "projection_path", "")),
            "runtime": getattr(engine, "runtime_version", None),
            "device": getattr(engine, "device", None), "dtype": getattr(engine, "dtype", None),
            "revision": getattr(engine, "resolved_revision", None),
        }, sort_keys=True, default=str)
        self.checkpoints.begin(project.project_id, project.settings["source_sha256"], signature)
        result = self._transcribe_audio(
            prepared.extraction.output_path, prepared.extraction.duration_seconds,
            engine, progress, partial, self.checkpoints, project.project_id, stop,
        )
        self.project_service.apply_asr_result(project, result)
        self.checkpoints.finish(project.project_id)
        logger.info(
            "Transcription finished for %s (%s): %.2fs elapsed",
            project.source_filename or project.project_id,
            format_duration(project.duration_seconds),
            result.elapsed_seconds,
        )
        return project, result

    def _transcribe_audio(self, path, duration, engine, progress, partial, checkpoint=None, project_id=None, stop=None):
        return transcribe_chunks(path, duration, engine, progress, partial, checkpoint, project_id, stop)

    def retranscribe_range(self, project: Project, start: float, end: float, engine: ASREngine,
                           ffmpeg_path: str = "", progress=None, partial=None) -> str:
        prepared = self.prepare_audio(project, ffmpeg_path, progress)
        if not 0 <= start < end <= prepared.extraction.duration_seconds + 0.0001:
            raise ValueError("The selected range is outside the recording.")
        if not engine.is_loaded:
            engine.load(progress=lambda phase, frac: self._safe_progress(progress, phase, None))
        previous = engine.partial_callback
        try:
            with tempfile.TemporaryDirectory(prefix="darija-range-") as directory:
                path = Path(directory) / "selected.wav"
                slice_audio(prepared.extraction.output_path, path, start, end)
                engine.partial_callback = partial
                result = engine.transcribe(str(path), progress=progress)
                return result.text.strip()
        finally:
            engine.partial_callback = previous

