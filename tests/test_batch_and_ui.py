import threading
from types import SimpleNamespace

from PySide6.QtWidgets import QApplication, QToolBar

from app.services import batch_service
from app.ui.main_window import MainWindow
from app.ui.media_player import MediaPlayerWidget
from app.config import AppPaths


def test_batch_keeps_successes_and_continues_after_error(monkeypatch):
    removed = []
    projects = SimpleNamespace(
        create_project=lambda media, path: SimpleNamespace(project_id=path),
        delete_project=lambda pid, **kwargs: removed.append(pid),
    )

    class Service:
        paths = SimpleNamespace(tools_dir=None)
        project_service = projects

        def transcribe(self, project, engine, **kwargs):
            if project.project_id == "bad.mp4":
                raise ValueError("decode failed")

    monkeypatch.setattr(batch_service, "require_ffmpeg", lambda *args: object())
    monkeypatch.setattr(batch_service, "probe_media", lambda *args: SimpleNamespace(has_audio=True))
    engine = SimpleNamespace(is_loaded=True)
    result = batch_service.transcribe_batch(["one.wav", "bad.mp4", "two.wav"], Service(), engine)
    assert result.completed == ["one.wav", "two.wav"]
    assert result.errors == [("bad.mp4", "decode failed")]
    assert removed == []  # Failed projects are retained for checkpoint recovery.


def test_batch_stops_between_files(monkeypatch):
    stop = threading.Event()
    monkeypatch.setattr(batch_service, "require_ffmpeg", lambda *args: object())
    monkeypatch.setattr(batch_service, "probe_media", lambda *args: SimpleNamespace(has_audio=True))
    projects = SimpleNamespace(create_project=lambda media, path: SimpleNamespace(project_id=path))

    def transcribe(*args, **kwargs):
        stop.set()

    service = SimpleNamespace(paths=SimpleNamespace(tools_dir=None), project_service=projects,
                              transcribe=transcribe)
    result = batch_service.transcribe_batch(["one.wav", "two.wav"], service,
                                            SimpleNamespace(is_loaded=True), stop=stop)
    assert result.completed == ["one.wav"]
    assert result.stopped


def test_header_and_video_preview_controls(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = MainWindow(AppPaths.from_data_dir(tmp_path))
    window.resize(980, 660)
    window.show()
    app.processEvents()
    toolbar = window.findChild(QToolBar)
    assert all(toolbar.widgetForAction(action).isVisible() for action in (
        window.action_transcribe, window.action_save, window.action_export, window.action_settings
    ))
    assert [a.text() for a in window.open_button.menu().actions()] == ["Open Media", "Open Batch"]
    assert not window.menuBar().actions()
    player = window.player
    player._has_video = True
    player._set_preview(True)
    assert not player.preview_panel.isHidden()
    player._set_preview(False)
    assert player.preview_panel.isHidden()
    assert not player.show_video_button.isHidden()
    window.close()
