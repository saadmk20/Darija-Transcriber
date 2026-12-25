"""Offscreen GUI tests: widget wiring, background workers, autosave, reopen, export.

Runs with ``QT_QPA_PLATFORM=offscreen`` so no display is needed. The ASR engine
is replaced by a deterministic fake (the real model smoke test lives in
``test_asr_smoke.py``); FFmpeg probing/extraction are real.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtCore import QEventLoop, QMimeData, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QDropEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox  # noqa: E402

from app.config import AppPaths  # noqa: E402
from app.engine.asr_interface import ASREngine, ASRResult, ASRSettings  # noqa: E402
from app.engine.audio_preprocess import validate_asr_wav  # noqa: E402
from app.models.transcript import TranscriptSegment  # noqa: E402
from app.ui import main_window as main_window_module  # noqa: E402
from app.ui.file_import import first_supported_path, validate_media_path  # noqa: E402
from app.ui.main_window import MainWindow  # noqa: E402
from app.ui.transcript_editor import TranscriptEditor  # noqa: E402
from tests.conftest import write_tone_wav  # noqa: E402

FAKE_TEXT = "السلام عليكم هذا نص تجريبي"


class FakeEngine(ASREngine):
    """Deterministic in-process stand-in for MoulsotEngine (no GPU/model)."""

    def __init__(self, settings: ASRSettings) -> None:
        self.settings = settings
        self._status = "not_loaded"
        self.is_loaded = False
        self.device = ""
        self.dtype = ""
        self.load_seconds: float | None = None
        self.load_calls = 0
        self.transcribe_calls = 0
        self.load_thread: int | None = None
        self.transcribe_thread: int | None = None

    @property
    def status(self) -> str:
        return self._status

    @property
    def status_message(self) -> str:
        return ""

    def load(self, progress=None) -> None:
        self.load_calls += 1
        self.load_thread = threading.get_ident()
        if progress:
            progress("Loading test engine…", None)
        self._status = "ready"
        self.is_loaded = True
        self.device = "cpu"
        self.dtype = "float32"
        self.load_seconds = 0.01

    def transcribe(self, audio_path: str, language: str | None = None, progress=None) -> ASRResult:
        self.transcribe_calls += 1
        self.transcribe_thread = threading.get_ident()
        validate_asr_wav(audio_path)  # pipeline must hand the engine a conforming WAV
        if progress:
            progress("Transcribing audio…", None)
        return ASRResult(
            text=FAKE_TEXT,
            language="Arabic",
            segments=[TranscriptSegment(id=1, text=FAKE_TEXT)],
            raw_output={"engine": "fake"},
            model_id=self.settings.model_id,
            model_revision=self.settings.model_revision,
            device="cpu",
            dtype="float32",
            elapsed_seconds=0.05,
        )

    def unload(self) -> None:
        self.is_loaded = False
        self._status = "not_loaded"


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication(["pytest"])
    yield app
    app.processEvents()


def wait_until(app: QApplication, predicate, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


@pytest.fixture
def window(qt_app, tmp_path: Path, ffmpeg_tools):
    paths = AppPaths.from_data_dir(tmp_path / "appdata")
    win = MainWindow(paths=paths)
    win.settings.ffmpeg_path = str(ffmpeg_tools.ffmpeg)
    yield win
    if win._busy:
        wait_until(qt_app, lambda: not win._busy, timeout=20)
    win.close()
    win.deleteLater()
    qt_app.processEvents()


def test_media_path_helpers(tmp_path: Path) -> None:
    ok = tmp_path / "a.mp3"
    ok.write_bytes(b"x")
    txt = tmp_path / "notes.txt"
    txt.write_text("hi", encoding="utf-8")
    assert validate_media_path(ok) == ok
    with pytest.raises(FileNotFoundError):
        validate_media_path(tmp_path / "missing.wav")
    with pytest.raises(Exception, match="Unsupported file type"):
        validate_media_path(txt)
    assert first_supported_path([str(txt), str(ok)]) == str(ok)
    assert first_supported_path([str(txt)]) is None


def test_main_window_initial_state(window: MainWindow) -> None:
    assert window.current_project is None
    assert window.action_open.isEnabled()
    assert not window.action_transcribe.isEnabled()
    assert not window.action_save.isEnabled()
    assert not window.action_export.isEnabled()
    assert not window.editor.has_transcript()
    assert window.progress_widget.retry_button.isHidden()


def test_transcript_editor_debounced_autosave_signal(qt_app) -> None:
    editor = TranscriptEditor()
    from app.models.transcript import Transcript

    editor.set_transcript(Transcript(raw_transcript="raw text", segments=[]))
    emitted: list[str] = []
    editor.editCommitted.connect(emitted.append)
    editor.text_edit.setPlainText("edited text")
    assert emitted == []  # debounced, not immediate
    assert wait_until(qt_app, lambda: bool(emitted), timeout=5)
    assert emitted == ["edited text"]
    editor.deleteLater()
    qt_app.processEvents()


def test_open_media_transcribe_edit_reopen_export(qt_app, window: MainWindow, tmp_path: Path, ffmpeg_tools, monkeypatch) -> None:
    wav = write_tone_wav(tmp_path / "clip.wav", seconds=1.0)
    window.open_media_path(str(wav))
    assert wait_until(qt_app, lambda: not window._busy and window.current_project is not None, timeout=30), (
        window.progress_widget.status_label.text()
    )
    project = window.current_project
    assert project is not None
    assert project.source_exists
    assert window._source_has_audio is True
    assert window.action_transcribe.isEnabled()
    assert window.action_save.isEnabled()
    assert not window.action_export.isEnabled()
    assert window.file_name_label.text() == "clip.wav"
    assert window.recent_list.count() == 1

    # Transcribe in a background worker with the fake engine.
    fake = FakeEngine(window.settings.asr_settings())
    window.engine = fake
    gui_thread = threading.get_ident()
    window._on_transcribe()
    assert wait_until(qt_app, lambda: not window._busy and window.editor.has_transcript(), timeout=30), (
        window.progress_widget.status_label.text()
    )
    assert fake.load_calls == 1 and fake.transcribe_calls == 1
    # Model loading and inference ran on the background worker, never the GUI thread.
    assert fake.load_thread is not None and fake.load_thread != gui_thread
    assert fake.transcribe_thread is not None and fake.transcribe_thread != gui_thread
    assert "complete" in window.progress_widget.status_label.text().lower()
    assert window.editor.text_edit.toPlainText() == FAKE_TEXT
    assert window.current_project.project_id == project.project_id
    assert window.current_project.model_id == "atlasia/moulsot.v0.3"
    assert window.action_export.isEnabled()
    assert "Original ASR output" in window.editor.badge.text()
    # The single chunk has a real, coarse audio range.
    assert window.editor.stack.currentIndex() == 1
    assert window.current_project.transcript.has_valid_timestamps is True
    assert window.current_project.transcript.segments[0].start_seconds == 0
    assert window.current_project.transcript.segments[0].end_seconds > 0

    # Edit -> debounce -> autosave -> raw preserved.
    edited = "السلام عليكم، هذا نص تجريبي معدّل"
    window.editor.table.item(0, 1).setText(edited)
    window.editor.flush_pending()
    assert wait_until(qt_app, lambda: window.current_project.final_text == edited, timeout=5)
    saved = window.project_service.get(project.project_id)
    assert saved is not None
    assert saved.transcript.raw_transcript == FAKE_TEXT
    assert saved.transcript.edited_transcript == edited
    assert "Edited transcript" in window.editor.badge.text()

    # Export via the window action with a patched save dialog.
    export_path = tmp_path / "export.txt"
    class TestExportDialog:
        def __init__(self, *args):
            pass

        def exec(self):
            return QDialog.DialogCode.Accepted

        def export_path(self):
            return export_path

    monkeypatch.setattr(main_window_module, "ExportDialog", TestExportDialog)
    monkeypatch.setattr(main_window_module.QMessageBox, "information", staticmethod(lambda *a, **k: None))
    window._on_export()
    assert export_path.read_text(encoding="utf-8") == edited + "\n"

    # Reopen from the saved DB in a brand-new window (simulated restart).
    paths2 = AppPaths.from_data_dir(tmp_path / "appdata")
    window2 = MainWindow(paths=paths2)
    try:
        assert window2.recent_list.count() == 1
        window2.open_project(project.project_id)
        assert window2.editor.text_edit.toPlainText() == edited
        assert window2.current_project is not None
        assert window2.current_project.transcript.raw_transcript == FAKE_TEXT
        assert "Edited transcript" in window2.editor.badge.text()
        # Delete flow removes the project but never the source file.
        monkeypatch.setattr(
            main_window_module.QMessageBox,
            "question",
            staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes),
        )
        window2.recent_list.setCurrentRow(0)
        window2._on_delete_recent()
        assert window2.project_service.get(project.project_id) is None
        assert wav.exists()
    finally:
        window2.close()
        window2.deleteLater()
        qt_app.processEvents()


def test_drop_event_opens_first_supported_file(qt_app, window: MainWindow, tmp_path: Path) -> None:
    wav = write_tone_wav(tmp_path / "dropped.wav", seconds=0.5)
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(wav))])
    event = QDropEvent(
        QPointF(10, 10),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    window.dropEvent(event)
    assert event.isAccepted()
    assert wait_until(qt_app, lambda: not window._busy and window.current_project is not None, timeout=30)
    assert window.current_project is not None
    assert window.current_project.source_filename == "dropped.wav"
    assert window.recent_list.count() == 1


def test_missing_source_reopen_shows_warning_but_keeps_transcript(qt_app, window: MainWindow, tmp_path: Path) -> None:
    wav = write_tone_wav(tmp_path / "gone.wav", seconds=0.5)
    project = window.project_service.create_project(None, wav)
    window.project_service.apply_asr_result(
        project,
        ASRResult(
            text="نص محفوظ",
            language="Arabic",
            segments=[TranscriptSegment(id=1, text="نص محفوظ")],
            model_id="atlasia/moulsot.v0.3",
        ),
    )
    wav.unlink()
    window.open_project(project.project_id)
    assert window.editor.text_edit.toPlainText() == "نص محفوظ"
    assert not window.source_warning_label.isHidden()
    assert "missing" in window.source_warning_label.text().lower()
    assert not window.action_transcribe.isEnabled()
    assert window.action_export.isEnabled()
