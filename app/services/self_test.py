"""Headless end-to-end diagnostic used to verify a packaged installation.

Invoked by ``DarijaTranscriber.exe --self-test <audio-file>`` (and by
``python -m app.main --self-test <audio-file>``). It runs the real pipeline:
FFmpeg probe/extraction, MoulSot v0.3 load/inference, SQLite persistence,
read-back and TXT export. A short-lived test project is created and deleted
again; the source media is only read.

A JSON report is written to ``<data_dir>/logs/self_test_report.json``. For
privacy, reports and logs contain character counts and hashes, never the
transcript text itself (the exported TXT is written separately as proof that
export works).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import APP_VERSION, AppPaths
from app.data.database import Database
from app.data.repositories import ProjectRepository
from app.engine.asr_interface import ASREngine
from app.engine.engine_factory import create_asr_engine
from app.engine.media_extract import ffmpeg_version, probe_media, require_ffmpeg
from app.services.export_service import export_txt
from app.services.project_service import ProjectService
from app.services.settings_service import SettingsService
from app.services.transcription_service import TranscriptionService

logger = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_self_test(audio_path: str | os.PathLike[str], paths: AppPaths) -> int:
    """Run the diagnostic and return a process exit code (0 = pass)."""
    paths.ensure_directories()
    report_path = paths.log_dir / "self_test_report.json"
    export_path = paths.log_dir / "self_test_transcript.txt"
    report: dict[str, Any] = {
        "ok": False,
        "started_at": _utc_now(),
        "app_version": APP_VERSION,
        "frozen": bool(getattr(sys, "frozen", False)),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "data_dir": str(paths.data_dir),
    }
    started = time.perf_counter()
    db: Database | None = None
    engine: ASREngine | None = None
    project_id: str | None = None
    project_service: ProjectService | None = None
    source = Path(audio_path).expanduser()
    try:
        if not source.is_file():
            raise FileNotFoundError(f"Audio file not found: {source}")
        source = source.resolve()
        before = source.stat()
        report["source"] = {
            "path": str(source),
            "name": source.name,
            "size_bytes": before.st_size,
            "mtime_ns": before.st_mtime_ns,
            "sha256_before": _sha256_file(source),
        }

        settings = SettingsService(paths.settings_path).load()
        tools = require_ffmpeg(settings.ffmpeg_path or None, paths.tools_dir)
        report["ffmpeg"] = {
            "path": str(tools.ffmpeg),
            "ffprobe": str(tools.ffprobe) if tools.ffprobe else None,
            "version": ffmpeg_version(tools.ffmpeg),
        }
        logger.info("Self-test: probing %s with %s", source.name, tools.ffmpeg)
        media = probe_media(source, tools)
        if not media.has_audio:
            raise RuntimeError("The test file has no audio stream.")

        db = Database(paths.db_path)
        db.initialize()
        project_service = ProjectService(paths, ProjectRepository(db))
        transcription = TranscriptionService(paths, project_service)
        actual_settings = settings.asr_settings()
        engine = create_asr_engine(actual_settings, data_dir=paths.data_dir)

        project = project_service.create_project(media, media.path)
        project_id = project.project_id

        def progress(phase: str, fraction: float | None) -> None:
            logger.info("Self-test progress: %s (%s)", phase, "indeterminate" if fraction is None else f"{fraction:.0%}")

        project, result = transcription.transcribe(
            project, engine, ffmpeg_path=settings.ffmpeg_path, progress=progress
        )

        report["model"] = {
            "backend": actual_settings.backend,
            "model_id": actual_settings.model_id,
            "requested_revision": actual_settings.model_revision,
            "resolved_revision": engine.resolved_revision,
            "path": engine.model_path,
            "device": engine.device,
            "dtype": engine.dtype,
            "load_seconds": engine.load_seconds,
            "local_model_dir": actual_settings.local_model_dir,
        }
        report["transcription"] = {
            "elapsed_seconds": result.elapsed_seconds,
            "duration_seconds": project.duration_seconds,
            "real_time_factor": (
                result.elapsed_seconds / project.duration_seconds
                if project.duration_seconds
                else None
            ),
            "language": result.language,
            "char_count": len(result.text),
            "text_sha256": hashlib.sha256(result.text.encode("utf-8")).hexdigest(),
            "has_timestamps": result.has_timestamps,
            "peak_vram_allocated_bytes": result.peak_vram_allocated_bytes,
            "peak_vram_reserved_bytes": result.peak_vram_reserved_bytes,
        }
        if not result.text.strip():
            raise RuntimeError("MoulSot returned an empty transcript.")

        reloaded = project_service.get(project_id)
        if reloaded is None or not reloaded.is_transcribed:
            raise RuntimeError("Transcript was not persisted to SQLite.")
        if reloaded.transcript.raw_transcript != result.text:
            raise RuntimeError("Persisted raw transcript differs from ASR output.")
        if reloaded.transcript.edited_transcript is not None:
            raise RuntimeError("Freshly saved transcript unexpectedly has edits.")
        if reloaded.model_id != actual_settings.model_id:
            raise RuntimeError("Persisted model id does not match settings.")
        if engine.resolved_revision and reloaded.model_revision != engine.resolved_revision:
            raise RuntimeError("Persisted model revision does not match the loaded model.")
        if not Path(reloaded.audio_cache_path).is_file():
            raise RuntimeError("Extracted audio cache file is missing.")

        export_txt(reloaded, export_path)
        exported = export_path.read_text(encoding="utf-8")
        if exported != reloaded.final_text + "\n":
            raise RuntimeError("Exported TXT does not match the stored transcript.")
        report["storage"] = {
            "db_path": str(paths.db_path),
            "project_id": project_id,
            "persisted_chars": len(reloaded.transcript.raw_transcript),
            "audio_cache_path": reloaded.audio_cache_path,
            "transcript_export_path": str(export_path),
            "transcript_export_chars": len(exported),
        }

        after = source.stat()
        sha_after = _sha256_file(source)
        report["source"]["size_bytes_after"] = after.st_size
        report["source"]["mtime_ns_after"] = after.st_mtime_ns
        report["source"]["sha256_after"] = sha_after
        if (
            after.st_size != before.st_size
            or after.st_mtime_ns != before.st_mtime_ns
            or sha_after != report["source"]["sha256_before"]
        ):
            raise RuntimeError("Source media changed during self-test.")
        report["ok"] = True
    except Exception as exc:  # diagnostic: always produce a report
        report["error"] = f"{type(exc).__name__}: {exc}"
        logger.exception("Self-test failed")
    finally:
        if project_service is not None and project_id is not None:
            try:
                project_service.delete_project(project_id, delete_cache=True)
                report["cleanup"] = {
                    "project_deleted": project_service.get(project_id) is None,
                    "cache_removed": not paths.project_cache_dir(project_id).exists(),
                }
            except Exception as exc:  # pragma: no cover - cleanup is best-effort
                report["cleanup_error"] = f"{type(exc).__name__}: {exc}"
        if engine is not None:
            try:
                engine.unload()
            except Exception:  # pragma: no cover
                pass
        if db is not None:
            try:
                db.close()
            except Exception:  # pragma: no cover
                pass
        report["finished_at"] = _utc_now()
        report["total_seconds"] = round(time.perf_counter() - started, 3)
        try:
            tmp = report_path.with_name(report_path.name + ".tmp")
            tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, report_path)
            report["report_path"] = str(report_path)
            # Rewrite once so the report includes its own path.
            tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, report_path)
        except OSError as exc:
            logger.error("Could not write self-test report: %s", exc)

    status = "PASSED" if report.get("ok") else "FAILED"
    logger.info("Self-test %s (report: %s)", status, report_path)
    stream = sys.stdout
    if stream is not None:
        try:
            print(f"Self-test {status}: {report_path}")
        except Exception:
            pass
    return 0 if report.get("ok") else 1


__all__ = ["run_self_test"]
