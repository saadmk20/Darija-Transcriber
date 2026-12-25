"""Tests for SQLite project/transcript persistence, autosave, and missing media."""

from __future__ import annotations

import threading
from pathlib import Path

from app.data.database import Database
from app.data.repositories import ProjectRepository
from app.engine.asr_interface import ASRResult
from app.engine.media_extract import MediaInfo
from app.models.project import Project
from app.models.transcript import Transcript, TranscriptSegment
from app.services.project_service import ProjectService
from app.services.settings_service import AppSettings, SettingsService


def _media_info(path: Path, duration: float = 12.5) -> MediaInfo:
    return MediaInfo(
        path=str(path.resolve()),
        filename=path.name,
        size_bytes=path.stat().st_size if path.exists() else 12345,
        duration_seconds=duration,
        media_type="audio",
        has_audio=True,
        extension=path.suffix.lower(),
        audio_codec="mp3",
        sample_rate=44100,
        channels=1,
    )


def test_project_roundtrip_preserves_metadata_and_untimed_segments(project_stack, tmp_path: Path) -> None:
    paths, db, repo, service = project_stack
    source = tmp_path / "clip.mp3"
    source.write_bytes(b"fake-audio-bytes")
    project = service.create_project(_media_info(source), source)
    project.audio_cache_path = str(paths.project_audio_path(project.project_id))
    service.apply_asr_result(
        project,
        ASRResult(
            text="السلام عليكم مرحبا بيكم",
            language="Arabic",
            segments=[TranscriptSegment(id=1, text="السلام عليكم مرحبا بيكم")],
            model_id="atlasia/moulsot.v0.3",
            model_revision="8ae8d752ab4218c84e59a7b2ce69becb30cc6393",
            device="cuda:0",
            dtype="bfloat16",
            elapsed_seconds=8.13,
            peak_vram_allocated_bytes=4_280_000_000,
        ),
    )

    loaded = service.get(project.project_id)
    assert loaded is not None
    assert loaded.source_path == str(source.resolve())
    assert loaded.source_filename == "clip.mp3"
    assert loaded.file_size_bytes == len(b"fake-audio-bytes")
    assert loaded.duration_seconds == 12.5
    assert loaded.media_type == "audio"
    assert loaded.model_id == "atlasia/moulsot.v0.3"
    assert loaded.model_revision == "8ae8d752ab4218c84e59a7b2ce69becb30cc6393"
    assert loaded.transcript.raw_transcript == "السلام عليكم مرحبا بيكم"
    assert loaded.transcript.edited_transcript is None
    assert loaded.transcript.final_text == "السلام عليكم مرحبا بيكم"
    assert loaded.transcription_elapsed_seconds == 8.13
    assert loaded.settings["asr"]["device"] == "cuda:0"
    assert loaded.settings["asr"]["has_timestamps"] is False
    assert len(loaded.transcript.segments) == 1
    seg = loaded.transcript.segments[0]
    assert seg.start_seconds is None and seg.end_seconds is None
    assert seg.raw_text == "السلام عليكم مرحبا بيكم"
    assert seg.edited is False
    assert loaded.transcript.has_valid_timestamps is False


def test_autosave_separates_raw_and_edited_transcript_across_restart(project_stack, tmp_path: Path) -> None:
    paths, db, repo, service = project_stack
    source = tmp_path / "clip.wav"
    source.write_bytes(b"wav")
    project = service.create_project(_media_info(source), source)
    raw = "السلام عليكم بغيت نشارك معكم موضوع مهم"
    service.apply_asr_result(
        project,
        ASRResult(text=raw, language="Arabic", segments=[TranscriptSegment(id=1, text=raw)]),
    )

    edited = "السلام عليكم، بغيت نشارك معاكم موضوع مهم بزاف"
    service.update_edited_transcript(project.project_id, edited)

    # Simulate an app restart: brand-new DB connection/repository/service.
    db2 = Database(paths.db_path)
    db2.initialize()
    try:
        repo2 = ProjectRepository(db2)
        reopened = repo2.get(project.project_id)
        assert reopened is not None
        assert reopened.transcript.raw_transcript == raw
        assert reopened.transcript.edited_transcript == edited
        assert reopened.transcript.final_text == edited
        assert reopened.transcript.is_edited is True
        assert reopened.transcript.segments[0].raw_text == raw
        assert reopened.transcript.segments[0].text == edited
        assert reopened.transcript.segments[0].edited is True
        assert reopened.transcript_edited_at is not None
        assert reopened.updated_at >= reopened.created_at
    finally:
        db2.close()

    # Editing back to the exact raw text clears the "edited" state.
    service.update_edited_transcript(project.project_id, raw)
    reloaded = service.get(project.project_id)
    assert reloaded is not None
    assert reloaded.transcript.edited_transcript is None
    assert reloaded.transcript.is_edited is False
    assert reloaded.transcript.final_text == raw


def test_timed_segments_roundtrip_and_validation(project_stack, tmp_path: Path) -> None:
    paths, db, repo, service = project_stack
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"mp4")
    project = service.create_project(_media_info(source, duration=6.0), source)
    segments = [
        TranscriptSegment(id=1, text="first", raw_text="first", start_seconds=0.0, end_seconds=2.5),
        TranscriptSegment(id=2, text="second edited", raw_text="second", start_seconds=2.5, end_seconds=5.9, edited=True),
    ]
    project.transcript = Transcript(raw_transcript="first second", edited_transcript="first second edited", segments=segments)
    service.save(project)

    loaded = service.get(project.project_id)
    assert loaded is not None
    assert loaded.transcript.has_valid_timestamps is True
    assert [(s.start_seconds, s.end_seconds) for s in loaded.transcript.segments] == [(0.0, 2.5), (2.5, 5.9)]
    assert loaded.transcript.segments[1].edited is True

    updated = service.update_segment_text(project.project_id, 2, "second edited again")
    assert updated is not None
    assert updated.transcript.segments[1].text == "second edited again"
    assert updated.transcript.segments[1].raw_text == "second"
    assert updated.transcript.edited_transcript == "first\nsecond edited again"

    # Invalid timing is rejected at the model level (no fabricated timestamps).
    import pytest

    with pytest.raises(ValueError):
        TranscriptSegment(id=3, text="bad", start_seconds=1.0, end_seconds=None)
    with pytest.raises(ValueError):
        TranscriptSegment(id=3, text="bad", start_seconds=5.0, end_seconds=2.0)


def test_missing_source_media_keeps_transcript(project_stack, tmp_path: Path) -> None:
    paths, db, repo, service = project_stack
    source = tmp_path / "moved.wav"
    source.write_bytes(b"data")
    project = service.create_project(_media_info(source), source)
    service.apply_asr_result(project, ASRResult(text="نص محفوظ", language="Arabic"))
    assert project.source_exists is True

    source.unlink()
    reopened = service.get(project.project_id)
    assert reopened is not None
    assert reopened.source_exists is False
    assert reopened.transcript.raw_transcript == "نص محفوظ"
    assert reopened.final_text == "نص محفوظ"
    assert reopened.to_internal_dict()["source_path"] == str(source.resolve())


def test_delete_project_removes_db_and_cache_but_not_source(project_stack, tmp_path: Path) -> None:
    paths, db, repo, service = project_stack
    source = tmp_path / "keep_me.wav"
    source.write_bytes(b"original")
    project = service.create_project(_media_info(source), source)
    cache_dir = paths.project_cache_dir(project.project_id)
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "audio.wav").write_bytes(b"cached-audio")
    project.audio_cache_path = str(cache_dir / "audio.wav")
    service.save(project)

    other = service.create_project(_media_info(source), source)
    (paths.project_cache_dir(other.project_id)).mkdir(parents=True, exist_ok=True)
    (paths.project_cache_dir(other.project_id) / "audio.wav").write_bytes(b"other")

    assert service.delete_project(project.project_id, delete_cache=True) is True
    assert service.get(project.project_id) is None
    assert not cache_dir.exists()
    assert source.exists() and source.read_bytes() == b"original"
    assert paths.project_cache_dir(other.project_id).exists()

    removed, freed = service.clear_audio_cache()
    assert removed == 1 and freed == len(b"other")
    assert not paths.project_cache_dir(other.project_id).exists()
    assert service.get(other.project_id) is not None
    assert source.exists()


def test_list_summaries_flags_and_order(project_stack, tmp_path: Path) -> None:
    paths, db, repo, service = project_stack
    source = tmp_path / "a.wav"
    source.write_bytes(b"a")
    first = service.create_project(_media_info(source), source)
    service.apply_asr_result(first, ASRResult(text="raw text", language="Arabic"))
    second = service.create_project(_media_info(source), source)
    service.apply_asr_result(second, ASRResult(text="raw two", language="Arabic"))
    service.update_edited_transcript(second.project_id, "edited two")

    summaries = service.list_summaries()
    assert len(summaries) == 2
    by_id = {s.project_id: s for s in summaries}
    assert by_id[first.project_id].has_transcript is True
    assert by_id[first.project_id].is_edited is False
    assert by_id[second.project_id].is_edited is True
    assert by_id[second.project_id].model_id == ""
    assert summaries[0].project_id == second.project_id  # most recently updated first


def test_database_access_from_worker_thread_is_safe(project_stack, tmp_path: Path) -> None:
    """Background transcription workers persist through the shared service."""
    paths, db, repo, service = project_stack
    source = tmp_path / "clip.wav"
    source.write_bytes(b"x")
    project = service.create_project(_media_info(source), source)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            for i in range(5):
                service.update_edited_transcript(project.project_id, f"edit {i}")
                service.get(project.project_id)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t = threading.Thread(target=worker)
    t.start()
    for _ in range(5):
        service.list_summaries()
    t.join()
    assert not errors
    loaded = service.get(project.project_id)
    assert loaded is not None and loaded.final_text == "edit 4"


def test_settings_service_roundtrip_and_defaults(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    svc = SettingsService(path)
    defaults = svc.load()
    assert defaults.model_id == "atlasia/moulsot.v0.3"
    assert defaults.device == "auto" and defaults.dtype == "auto"
    assert defaults.language == "Arabic"
    assert defaults.max_new_tokens == 4096
    assert defaults.asr_settings().language == "Arabic"
    # Q8 GGUF via llama.cpp is the default backend.
    assert defaults.engine_backend == "llamacpp_q8"
    assert defaults.asr_settings().backend == "llamacpp_q8"
    assert defaults.gguf_dir == "" and defaults.llama_cpp_dir == ""

    custom = AppSettings(
        ffmpeg_path=r"C:\tools\ffmpeg.exe",
        engine_backend="transformers",
        gguf_dir=r"E:\models\moulsot-q8",
        llama_cpp_dir=r"E:\models\llama.cpp\bin",
        device="cuda",
        dtype="bfloat16",
        max_new_tokens=1024,
        local_model_dir=r"C:\models\moulsot",
        diagnostics_logging=True,
    )
    svc.save(custom)
    assert path.is_file()
    reloaded = SettingsService(path).load()
    assert reloaded == custom
    assert reloaded.asr_settings().local_model_dir == r"C:\models\moulsot"
    assert reloaded.asr_settings().device == "cuda"
    assert reloaded.asr_settings().backend == "transformers"
    assert reloaded.asr_settings().gguf_dir == r"E:\models\moulsot-q8"
    assert reloaded.asr_settings().llama_cpp_dir == r"E:\models\llama.cpp\bin"

    # Corrupt or partially-invalid files fall back gracefully.
    path.write_text("{not json", encoding="utf-8")
    fallback = SettingsService(path).load()
    assert fallback.model_id == "atlasia/moulsot.v0.3"
    assert fallback.engine_backend == "llamacpp_q8"
    parsed = AppSettings.from_dict({"device": "cuda", "max_new_tokens": "nonsense", "unknown": 1})
    assert parsed.device == "cuda" and parsed.max_new_tokens == 4096
    # An unknown backend string falls back to the Q8 GGUF default.
    bad_backend = AppSettings.from_dict({"engine_backend": "whisper"})
    assert bad_backend.engine_backend == "whisper"
    assert bad_backend.asr_settings().backend == "llamacpp_q8"
