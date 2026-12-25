from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox, QPushButton

from app.config import AppPaths
from app.engine.asr_interface import BACKEND_FIHRIA
from app.services.settings_service import AppSettings
from app.ui.settings_dialog import SettingsDialog


def test_inactive_model_path_does_not_block_saving(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = AppSettings(local_model_dir=str(tmp_path / "missing"), max_new_tokens=9000)
    dialog = SettingsDialog(settings, paths=AppPaths.from_data_dir(tmp_path))
    dialog.device_combo.setCurrentIndex(dialog.device_combo.findData("cpu"))
    dialog._on_accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    saved = dialog.get_settings()
    assert saved.device == "cpu"
    assert saved.max_new_tokens == 512
    assert saved.local_model_dir == settings.local_model_dir
    dialog.close()


def test_active_invalid_path_is_reported(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))
    dialog = SettingsDialog(AppSettings(gguf_dir=str(tmp_path / "missing")),
                            paths=AppPaths.from_data_dir(tmp_path))
    dialog._on_accept()
    assert warnings
    assert dialog.advanced_button.isChecked()
    assert dialog.result() != QDialog.DialogCode.Accepted
    dialog.gguf_edit.clear()
    dialog._on_accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    dialog.close()


def test_ffmpeg_browse_updates_path(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    path = tmp_path / "ffmpeg.exe"
    path.touch()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    dialog = SettingsDialog(AppSettings(), paths=AppPaths.from_data_dir(tmp_path))
    dialog.ffmpeg_row.findChild(QPushButton).click()
    assert dialog.ffmpeg_edit.text() == str(path)
    dialog.close()


def test_fihria_is_selectable_and_uses_its_own_path(tmp_path):
    app = QApplication.instance() or QApplication([])
    dialog = SettingsDialog(AppSettings(gguf_dir=str(tmp_path / "missing")),
                            paths=AppPaths.from_data_dir(tmp_path))
    dialog.backend_combo.setCurrentIndex(dialog.backend_combo.findData(BACKEND_FIHRIA))
    assert dialog.gguf_row.isHidden()
    assert not dialog.fihria_row.isHidden()
    dialog.fihria_edit.setText(str(tmp_path))
    dialog._on_accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.get_settings().fihria_dir == str(tmp_path)
    assert dialog.get_settings().engine_backend == BACKEND_FIHRIA
    dialog.close()
