"""Project lifecycle: create, save, edit, reopen, delete, cache cleanup."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from app.config import AppPaths
from app.data.repositories import ProjectRepository, ProjectSummary
from app.engine.asr_interface import ASRResult
from app.engine.media_extract import MediaInfo
from app.models.project import Project, utc_now_iso
from app.models.transcript import Transcript

logger = logging.getLogger(__name__)


class ProjectService:
    def __init__(self, paths: AppPaths, repository: ProjectRepository) -> None:
        self.paths = paths
        self.repository = repository

    # --------------------------------------------------------------- lifecycle
    def create_project(self, media: MediaInfo | None, source_path: str | Path) -> Project:
        """Create (and persist) a project row for a newly opened media file."""
        if media is not None:
            project = Project.create(
                media.path,
                source_filename=media.filename,
                file_size_bytes=media.size_bytes,
                duration_seconds=media.duration_seconds,
                media_type=media.media_type,
            )
        else:
            project = Project.create(source_path)
        project.updated_at = utc_now_iso()
        self.repository.save(project)
        return project

    def save(self, project: Project) -> Project:
        project.updated_at = utc_now_iso()
        self.repository.save(project)
        return project

    def get(self, project_id: str) -> Project | None:
        return self.repository.get(project_id)

    def list_summaries(self) -> list[ProjectSummary]:
        return self.repository.list_summaries()

    def delete_project(self, project_id: str, *, delete_cache: bool = True) -> bool:
        """Delete project data (after caller confirmation) and its audio cache."""
        deleted = self.repository.delete(project_id)
        if delete_cache:
            self.delete_project_cache(project_id)
        return deleted

    # ----------------------------------------------------------------- editing
    def update_edited_transcript(self, project_id: str, text: str) -> Project | None:
        """Autosave a user edit; raw ASR text is preserved untouched."""
        project = self.repository.get(project_id)
        if project is None:
            return None
        transcript = project.transcript
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        transcript.edited_transcript = None if normalized == transcript.raw_transcript else normalized
        # Keep the untimed single segment in sync with the full-text editor.
        if len(transcript.segments) == 1 and not transcript.segments[0].has_timestamps:
            transcript.segments[0].set_text(normalized)
        now = utc_now_iso()
        project.transcript_edited_at = now if transcript.is_edited else None
        project.updated_at = now
        self.repository.save(project)
        return project

    def update_segment_text(self, project_id: str, segment_id: int, text: str) -> Project | None:
        """Update one timed segment's text; also refreshes ``edited_transcript``."""
        project = self.repository.get(project_id)
        if project is None:
            return None
        transcript = project.transcript
        changed = False
        for seg in transcript.segments:
            if seg.id == segment_id:
                seg.set_text(text.replace("\r\n", "\n").replace("\r", "\n"))
                changed = True
                break
        if not changed:
            return project
        joined = "\n".join(s.text for s in transcript.segments).strip("\n")
        transcript.edited_transcript = None if joined == transcript.raw_transcript else joined
        now = utc_now_iso()
        project.transcript_edited_at = now if transcript.is_edited else None
        project.updated_at = now
        self.repository.save(project)
        return project

    def apply_asr_result(self, project: Project, result: ASRResult) -> Project:
        """Store raw ASR output, provenance, and normalized segments."""
        project.transcript = Transcript(
            raw_transcript=result.text,
            edited_transcript=None,
            segments=list(result.segments),
            language_mode=project.language_mode or "darija_multilingual",
            detected_language=result.language or None,
        )
        project.detected_language = result.language or None
        project.model_id = result.model_id
        project.model_revision = result.model_revision
        project.transcription_elapsed_seconds = result.elapsed_seconds
        project.transcript_edited_at = None
        asr_meta = project.settings.setdefault("asr", {})
        if isinstance(asr_meta, dict):
            asr_meta.update(
                {
                    "device": result.device,
                    "dtype": result.dtype,
                    "elapsed_seconds": result.elapsed_seconds,
                    "peak_vram_allocated_bytes": result.peak_vram_allocated_bytes,
                    "peak_vram_reserved_bytes": result.peak_vram_reserved_bytes,
                    "has_timestamps": result.has_timestamps,
                    "raw_output": result.raw_output,
                }
            )
        project.updated_at = utc_now_iso()
        self.repository.save(project)
        logger.info(
            "Saved transcription for project %s (model=%s revision=%s elapsed=%.2fs)",
            project.project_id,
            project.model_id,
            project.model_revision,
            result.elapsed_seconds,
        )
        return project

    # --------------------------------------------------------------- cache mgmt
    def delete_project_cache(self, project_id: str) -> None:
        cache_dir = self.paths.project_cache_dir(project_id)
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)

    def clear_audio_cache(self) -> tuple[int, int]:
        """Delete all cached extracted audio (never source media).

        Returns ``(files_removed, bytes_freed)``.
        """
        removed = 0
        freed = 0
        cache_root = self.paths.cache_dir
        if not cache_root.exists():
            return 0, 0
        for child in list(cache_root.iterdir()):
            try:
                if child.is_file():
                    size = child.stat().st_size
                    child.unlink()
                    removed += 1
                    freed += size
                elif child.is_dir():
                    for f in child.rglob("*"):
                        if f.is_file():
                            freed += f.stat().st_size
                            removed += 1
                    shutil.rmtree(child, ignore_errors=True)
            except OSError as exc:
                logger.warning("Could not remove cache item %s: %s", child, exc)
        return removed, freed

    def cache_audio_exists(self, project: Project) -> bool:
        try:
            return bool(project.audio_cache_path) and Path(project.audio_cache_path).is_file()
        except OSError:
            return False
