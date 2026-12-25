"""Compact settings for device selection, local setup and storage."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable

from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from app.config import AppPaths
from app.engine.asr_interface import BACKEND_FIHRIA, BACKEND_LLAMACPP_Q8, BACKEND_TRANSFORMERS
from app.engine.fihria_engine import find_fihria_files
from app.engine.llamacpp_engine import find_gguf_files, find_llama_cli
from app.engine.media_extract import find_ffmpeg_info
from app.services.settings_service import AppSettings


class SettingsDialog(QDialog):
    def __init__(
        self, settings: AppSettings, parent: QWidget | None = None, *,
        clear_cache_callback: Callable[[], str] | None = None,
        cache_info: str = "", paths: AppPaths | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(490)
        self._settings = settings
        self._paths = paths or AppPaths.from_data_dir()
        self._clear_cache_callback = clear_cache_callback

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        device_form = QFormLayout()
        self.device_combo = QComboBox()
        for label, value in (("Automatic (recommended)", "auto"), ("NVIDIA GPU", "cuda"), ("CPU (slow)", "cpu")):
            self.device_combo.addItem(label, value)
        self.device_combo.setCurrentIndex(max(0, self.device_combo.findData(settings.device)))
        device_form.addRow("Processing device", self.device_combo)
        self.backend_combo = QComboBox()
        self.backend_combo.addItem("MoulSot Q8 / llama.cpp", BACKEND_LLAMACPP_Q8)
        self.backend_combo.addItem("fihrIA 1.7B Q4 / llama.cpp", BACKEND_FIHRIA)
        self.backend_combo.setCurrentIndex(max(0, self.backend_combo.findData(settings.engine_backend)))
        if settings.model_preset:
            self.backend_combo.setEnabled(False)
            self.backend_combo.setToolTip("Change the selected model from Models in the main window.")
        device_form.addRow("Transcription model", self.backend_combo)
        layout.addLayout(device_form)

        self.setup_status = QLabel()
        self.setup_status.setWordWrap(True)
        layout.addWidget(self.setup_status)
        check = QPushButton("Check local setup")
        check.clicked.connect(self._check_setup)
        layout.addWidget(check)

        self.advanced_button = QPushButton("Advanced paths and engine")
        self.advanced_button.setCheckable(True)
        layout.addWidget(self.advanced_button)
        self.advanced = QGroupBox("Optional configuration")
        form = QFormLayout(self.advanced)
        note = QLabel("Leave paths empty for automatic detection. Change these only if setup fails.")
        note.setWordWrap(True)
        form.addRow(note)
        self.gguf_edit = QLineEdit(settings.gguf_dir)
        self.fihria_edit = QLineEdit(settings.fihria_dir)
        self.llama_edit = QLineEdit(settings.llama_cpp_dir)
        self.local_edit = QLineEdit(settings.local_model_dir)
        self.ffmpeg_edit = QLineEdit(settings.ffmpeg_path)
        self.gguf_row = self._path_row(self.gguf_edit, "Select GGUF model folder")
        self.fihria_row = self._path_row(self.fihria_edit, "Select fihrIA 1.7B model folder")
        self.llama_row = self._path_row(self.llama_edit, "Select llama.cpp folder")
        self.local_row = self._path_row(self.local_edit, "Select PyTorch model folder")
        self.ffmpeg_row = self._path_row(self.ffmpeg_edit, "Select FFmpeg executable", file=True)
        form.addRow("GGUF model folder", self.gguf_row)
        form.addRow("fihrIA model folder", self.fihria_row)
        form.addRow("llama.cpp folder", self.llama_row)
        form.addRow("PyTorch model folder", self.local_row)
        form.addRow("FFmpeg executable", self.ffmpeg_row)
        self.backend_combo.currentIndexChanged.connect(self._update_backend)
        self.backend_combo.currentIndexChanged.connect(self._check_setup)
        self._update_backend()
        layout.addWidget(self.advanced)
        self.advanced.hide()
        self.advanced_button.toggled.connect(self._toggle_advanced)

        storage = QGroupBox("Audio cache")
        storage_layout = QHBoxLayout(storage)
        self.cache_label = QLabel(cache_info or "Extracted audio cache")
        self.cache_label.setWordWrap(True)
        storage_layout.addWidget(self.cache_label, 1)
        clear = QPushButton("Clear cache")
        clear.setEnabled(clear_cache_callback is not None)
        clear.clicked.connect(self._clear_cache)
        storage_layout.addWidget(clear)
        layout.addWidget(storage)
        privacy = QLabel("Recordings and transcripts stay on this device. Clearing the cache keeps saved transcripts.")
        privacy.setWordWrap(True)
        layout.addWidget(privacy)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._check_setup()

    def _path_row(self, edit: QLineEdit, title: str, *, file: bool = False) -> QWidget:
        edit.setPlaceholderText("Auto-detect")
        edit.setClearButtonEnabled(True)
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, 1)
        browse = QPushButton("Browse")

        def select() -> None:
            if file:
                path, _ = QFileDialog.getOpenFileName(self, title, edit.text(), "Executable (*.exe);;All files (*)")
            else:
                path = QFileDialog.getExistingDirectory(self, title, edit.text())
            if path:
                edit.setText(path)
                self._check_setup()

        browse.clicked.connect(select)
        layout.addWidget(browse)
        return row

    def _toggle_advanced(self, visible: bool) -> None:
        self.advanced.setVisible(visible)
        self.adjustSize()

    def _update_backend(self) -> None:
        backend = self.backend_combo.currentData()
        llama = backend in (BACKEND_LLAMACPP_Q8, BACKEND_FIHRIA)
        self.gguf_row.setVisible(backend == BACKEND_LLAMACPP_Q8 and not self._settings.model_preset)
        self.fihria_row.setVisible(backend == BACKEND_FIHRIA and not self._settings.model_preset)
        self.llama_row.setVisible(llama)
        self.local_row.setVisible(not llama)
        # Hide the form labels as well as the fields.
        form = self.advanced.layout() if hasattr(self, "advanced") else None
        if isinstance(form, QFormLayout):
            for row in (self.gguf_row, self.fihria_row, self.llama_row, self.local_row):
                label = form.labelForField(row)
                if label:
                    label.setVisible(not row.isHidden())

    def _check_setup(self) -> None:
        backend = self.backend_combo.currentData()
        if self._settings.model_preset:
            from app.services.model_catalog import CATALOG, installed
            preset = CATALOG[self._settings.model_preset]
            root = Path(self._settings.models_dir) if self._settings.models_dir else self._paths.data_dir / 'models'
            runtime = find_llama_cli(self.llama_edit.text().strip(), data_dir=self._paths.data_dir)
            model_line = f'{preset.name}: {"found" if installed(preset, root) else "missing"} · llama.cpp: {"found" if runtime else "missing"}'
        elif backend in (BACKEND_LLAMACPP_Q8, BACKEND_FIHRIA):
            model = (
                find_fihria_files(self.fihria_edit.text().strip(), data_dir=self._paths.data_dir)
                if backend == BACKEND_FIHRIA else
                find_gguf_files(self.gguf_edit.text().strip(), data_dir=self._paths.data_dir)
            )
            runtime = find_llama_cli(self.llama_edit.text().strip(), data_dir=self._paths.data_dir)
            model_status = "found" if model else "missing"
            runtime_status = "found" if runtime else "missing"
            name = "fihrIA" if backend == BACKEND_FIHRIA else "MoulSot"
            model_line = f"{name} GGUF: {model_status} · llama.cpp: {runtime_status}"
        else:
            local = self.local_edit.text().strip()
            model_line = "PyTorch model: " + (
                "local folder found" if local and (Path(local).expanduser() / "config.json").is_file()
                else "check local folder" if local else "resolved on first use"
            )
        tools = find_ffmpeg_info(self.ffmpeg_edit.text().strip() or None, self._paths.tools_dir)
        ffmpeg = "found" if tools and tools.ffprobe else "missing"
        self.setup_status.setText(f"{model_line}\nFFmpeg / FFprobe: {ffmpeg}")

    def _clear_cache(self) -> None:
        if self._clear_cache_callback is None:
            return
        answer = QMessageBox.question(self, "Clear audio cache",
            "Delete cached extracted audio? Saved transcripts and original files will be kept.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            message = self._clear_cache_callback()
        except Exception as exc:
            QMessageBox.warning(self, "Cache cleanup failed", str(exc))
            return
        self.cache_label.setText(message)
        QMessageBox.information(self, "Audio cache", message)

    def _on_accept(self) -> None:
        paths = []
        backend = self.backend_combo.currentData()
        if backend in (BACKEND_LLAMACPP_Q8, BACKEND_FIHRIA):
            if not self._settings.model_preset:
                paths.append(("fihrIA model folder", self.fihria_edit, "folder") if backend == BACKEND_FIHRIA
                             else ("GGUF model folder", self.gguf_edit, "folder"))
            paths.append(("llama.cpp folder", self.llama_edit, "folder"))
        else:
            paths.append(("PyTorch model folder", self.local_edit, "config"))
        paths.append(("FFmpeg executable", self.ffmpeg_edit, "file"))
        for label, edit, kind in paths:
            value = edit.text().strip()
            if not value:
                continue
            path = Path(value).expanduser()
            valid = path.is_file() if kind == "file" else path.is_dir()
            if kind == "config":
                valid = valid and (path / "config.json").is_file()
            if not valid:
                self.advanced_button.setChecked(True)
                QMessageBox.warning(self, "Invalid path", f"{label} was not found. Select an existing path or clear it for auto-detection.")
                return
        self.accept()

    def get_settings(self) -> AppSettings:
        return replace(
            self._settings, device=str(self.device_combo.currentData()),
            engine_backend=str(self.backend_combo.currentData()),
            gguf_dir=self.gguf_edit.text().strip(), llama_cpp_dir=self.llama_edit.text().strip(),
            fihria_dir=self.fihria_edit.text().strip(),
            local_model_dir=self.local_edit.text().strip(), ffmpeg_path=self.ffmpeg_edit.text().strip(),
            max_new_tokens=512, max_inference_batch_size=1, dtype="auto",
        )
