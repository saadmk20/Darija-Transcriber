import threading
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.config import AppPaths
from app.data.checkpoints import CheckpointMismatchError, source_fingerprint
from app.data.database import Database
from app.data.repositories import ProjectRepository
from app.engine.asr_interface import ASRResult, ASRSettings
from app.engine.audio_activity import is_near_silent, slice_audio
from app.services.chunk_transcription import TranscriptionPaused
from app.services.project_service import ProjectService
from app.services.transcription_service import TranscriptionService
from app.models.transcript import Transcript, TranscriptSegment


def write_audio(path, seconds, amplitude=4096):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(int(amplitude).to_bytes(2, "little", signed=True) * round(seconds * 16000))


class Engine:
    is_loaded = True
    partial_callback = None

    def __init__(self, fail_at=None, stop=None):
        self.settings = ASRSettings()
        self.calls = []
        self.fail_at = fail_at
        self.stop = stop

    def transcribe(self, path, progress=None):
        self.calls.append(Path(path).name)
        if len(self.calls) == self.fail_at:
            raise RuntimeError("interrupted")
        if self.stop:
            self.stop.set()
        return ASRResult(text=Path(path).stem, language="Arabic", model_id="test", elapsed_seconds=1)


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    paths = AppPaths.from_data_dir(tmp_path / "data")
    paths.ensure_directories()
    db = Database(paths.db_path)
    db.initialize()
    projects = ProjectService(paths, ProjectRepository(db))
    source = tmp_path / "source.wav"
    write_audio(source, 65)
    project = projects.create_project(None, source)
    project.settings["source_sha256"] = source_fingerprint(source)
    projects.save(project)
    service = TranscriptionService(paths, projects)
    monkeypatch.setattr(service, "prepare_audio", lambda *a, **k: SimpleNamespace(
        extraction=SimpleNamespace(output_path=str(source), duration_seconds=65)))
    yield service, projects, project, source
    db.close()


def test_resume_reuses_saved_chunks_and_keeps_real_ranges(pipeline):
    service, projects, project, _ = pipeline
    first = Engine(fail_at=2)
    with pytest.raises(RuntimeError, match="interrupted"):
        service.transcribe(project, first)
    assert service.checkpoints.status(project.project_id) == "running"
    second = Engine()
    _, result = service.transcribe(projects.get(project.project_id), second)
    assert len(second.calls) == 2
    assert result.raw_output["resumed_chunks"] == 1
    assert result.has_timestamps and len(result.segments) == 3
    assert result.segments[0].start_seconds == 0
    assert result.segments[-1].end_seconds == 65
    assert service.checkpoints.status(project.project_id) == "complete"
    assert projects.get(project.project_id).transcript.has_valid_timestamps


def test_pause_and_incompatible_settings(pipeline):
    service, _, project, _ = pipeline
    stop = threading.Event()
    with pytest.raises(TranscriptionPaused):
        service.transcribe(project, Engine(stop=stop), stop=stop)
    changed = Engine()
    changed.settings.language = "auto"
    with pytest.raises(CheckpointMismatchError):
        service.transcribe(project, changed)
    assert not changed.calls
    service.checkpoints.reset(project.project_id)
    service.transcribe(project, changed)
    assert len(changed.calls) == 3


def test_silence_and_range_slice(tmp_path):
    silent, loud, quiet = (tmp_path / name for name in ("silent.wav", "loud.wav", "quiet.wav"))
    write_audio(silent, 1, 0)
    write_audio(loud, 2, 4096)
    write_audio(quiet, 1, 40)
    assert is_near_silent(silent)
    assert not is_near_silent(loud)
    assert not is_near_silent(quiet)
    output = tmp_path / "slice.wav"
    slice_audio(loud, output, .25, 1.25)
    with wave.open(str(output), "rb") as wav:
        assert wav.getnframes() == 16000
    with pytest.raises(ValueError):
        slice_audio(loud, output, 2, 3)


def test_range_retranscription_preserves_other_edits(pipeline):
    service, projects, project, _ = pipeline
    _, result = service.transcribe(project, Engine())
    projects.update_segment_text(project.project_id, 1, "existing edit")
    text = service.retranscribe_range(project, 30, 31, Engine())
    updated = projects.update_segment_text(project.project_id, 2, text)
    assert updated.transcript.segments[0].text == "existing edit"
    assert updated.transcript.segments[1].raw_text == result.segments[1].raw_text
    assert updated.transcript.raw_transcript == result.text


def test_changed_source_cannot_resume(pipeline):
    service, _, project, _ = pipeline
    with pytest.raises(RuntimeError):
        service.transcribe(project, Engine(fail_at=2))
    project.settings["source_sha256"] = "different"
    with pytest.raises(CheckpointMismatchError):
        service.transcribe(project, Engine())


def test_synced_editor_and_queue():
    from PySide6.QtWidgets import QApplication
    from app.ui.transcript_editor import TranscriptEditor
    from app.ui.batch_queue import BatchQueuePanel

    app = QApplication.instance() or QApplication([])
    editor = TranscriptEditor()
    editor.set_transcript(Transcript(raw_transcript="one\ntwo", segments=[
        TranscriptSegment(1, "one", start_seconds=0, end_seconds=30),
        TranscriptSegment(2, "two", start_seconds=30, end_seconds=45),
    ]))
    requests = []
    editor.retranscribeRequested.connect(lambda *args: requests.append(args))
    editor.highlight_position(35)
    assert editor._active_row == 1
    editor.table.setCurrentCell(1, 1)
    assert editor.range_button.isEnabled()
    editor.range_button.click()
    assert requests == [(2, 30.0, 45.0)]
    queue = BatchQueuePanel()
    queue.set_paths(["one.wav", "two.wav"])
    queue.update_item(0, "Completed", "", "a")
    queue.update_item(1, "Failed", "interrupted", "b")
    assert queue.retry.isEnabled()
    queue.list.setCurrentRow(1)
    assert queue.restart.isEnabled()
    editor.close()
    queue.close()
