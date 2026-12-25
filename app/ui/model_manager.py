"""First-run setup and ongoing GGUF model management."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import threading

from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMessageBox, QProgressBar, QPushButton, QVBoxLayout)

from app.services.model_catalog import CATALOG, installed, recommend, scan_hardware
from app.services.model_download import DownloadPaused, install_model
from app.ui.workers import FunctionWorker


def gib(value):
    return f'{value / 1024**3:.1f} GiB'


MEMORY_HINTS = {
    'fihria-06-q4': '~1.6 GB RAM at 8k context',
    'fihria-06-bf16': '~2.4 GB RAM at 8k context',
    'fihria-17-q4': '~2.6 GB RAM at 8k context',
    'fihria-17-bf16': 'Allow several GB of RAM for weights and cache',
    'moulsot-q8': 'Allow several GB of RAM for weights and cache',
}


class ModelManager(QDialog):
    def __init__(self, settings, paths, parent=None, *, first_run=False):
        super().__init__(parent)
        self.settings = settings
        self.result_settings = None
        self._worker = None
        self._stop = None
        self._closing = False
        self.root = Path(settings.models_dir).expanduser() if settings.models_dir else paths.data_dir / 'models'
        self.hardware = scan_hardware(self.root)
        self.recommended = recommend(self.hardware)
        self.setWindowTitle('Set up transcription models' if first_run else 'Model manager')
        self.resize(760, 580)
        layout = QVBoxLayout(self)
        heading = QLabel('Choose a local transcription model')
        heading.setObjectName('brandTitle')
        layout.addWidget(heading)
        hw = self.hardware
        summary = QLabel(f'{hw.cpu} · {hw.cores} logical cores · {gib(hw.ram)} RAM\n'
                         f'{hw.gpu + " · " + gib(hw.vram) + " VRAM" if hw.gpu else "No NVIDIA GPU detected"} · '
                         f'{gib(hw.free_disk)} free at model location')
        summary.setWordWrap(True)
        layout.addWidget(summary)
        from app.engine.llamacpp_engine import find_llama_cli
        runtime = find_llama_cli(settings.llama_cpp_dir, data_dir=paths.data_dir)
        layout.addWidget(QLabel('llama.cpp runtime found' if runtime else 'llama.cpp runtime not found. Configure its path in Settings.'))
        layout.addWidget(QLabel('Model storage folder'))
        folder_row = QHBoxLayout()
        self.folder_label = QLabel(str(self.root))
        self.folder_label.setWordWrap(True)
        folder_row.addWidget(self.folder_label, 1)
        self.browse = QPushButton('Change folder…')
        self.browse.clicked.connect(self._change_folder)
        folder_row.addWidget(self.browse)
        layout.addLayout(folder_row)
        self.list = QListWidget()
        layout.addWidget(self.list, 1)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)
        actions = QHBoxLayout()
        self.download = QPushButton('Download')
        self.import_button = QPushButton('Import folder…')
        self.remove = QPushButton('Remove')
        self.pause = QPushButton('Pause')
        self.pause.hide()
        self.download.clicked.connect(lambda: self._start())
        self.import_button.clicked.connect(self._import)
        self.remove.clicked.connect(self._remove)
        self.pause.clicked.connect(self._pause)
        for button in (self.download, self.import_button, self.remove, self.pause):
            actions.addWidget(button)
        actions.addStretch()
        layout.addLayout(actions)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        footer = QHBoxLayout()
        footer.addStretch()
        self.cancel = QPushButton('Set up later' if first_run else 'Cancel')
        self.use = QPushButton('Use selected model')
        self.cancel.clicked.connect(self._defer if first_run else self.reject)
        self.use.clicked.connect(self._use)
        footer.addWidget(self.cancel)
        footer.addWidget(self.use)
        layout.addLayout(footer)
        self.list.currentItemChanged.connect(lambda *_: self._refresh_detail())
        self._populate(settings.model_preset or self.recommended)

    def _populate(self, key):
        self.list.clear()
        for preset in CATALOG.values():
            status = 'Installed' if installed(preset, self.root) else gib(preset.size)
            recommended = ' · Recommended' if preset.key == self.recommended else ''
            item = QListWidgetItem(f'{preset.name} · {status}{recommended}')
            item.setData(256, preset.key)
            self.list.addItem(item)
            if preset.key == key:
                self.list.setCurrentItem(item)
        if self.list.currentRow() < 0:
            self.list.setCurrentRow(0)
        self._refresh_detail()

    def _preset(self):
        item = self.list.currentItem()
        return CATALOG[item.data(256)] if item else None

    def _refresh_detail(self):
        preset = self._preset()
        if not preset:
            return
        ready = installed(preset, self.root)
        self.detail.setText(f'{preset.description}\n{gib(preset.size)} including projector · '
                            f'{MEMORY_HINTS[preset.key]}. CPU or compatible CUDA. '
                            'Memory estimates vary with context and offloading.')
        self.use.setEnabled(ready and self._worker is None)
        self.download.setEnabled(not ready and self._worker is None)
        self.import_button.setEnabled(not ready and self._worker is None)
        self.remove.setEnabled(ready and preset.key != self.settings.model_preset and self._worker is None)

    def _change_folder(self):
        folder = QFileDialog.getExistingDirectory(self, 'Choose model storage folder', str(self.root))
        if folder:
            key = self._preset().key
            self.root = Path(folder)
            self.hardware = scan_hardware(self.root)
            self.recommended = recommend(self.hardware)
            self.folder_label.setText(str(self.root))
            self._populate(key)

    def _import(self):
        folder = QFileDialog.getExistingDirectory(self, 'Select folder containing the model and projector')
        if folder:
            self._start(Path(folder))

    def _remove(self):
        preset = self._preset()
        if not preset or preset.key == self.settings.model_preset or self._worker:
            return
        answer = QMessageBox.question(self, 'Remove model?', f'Delete the two files for {preset.name} from {preset.folder(self.root)}?',
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.No)
        if answer == QMessageBox.StandardButton.Yes:
            try:
                for spec in (preset.model, preset.projector):
                    (preset.folder(self.root) / spec.name).unlink(missing_ok=True)
            except OSError as exc:
                QMessageBox.warning(self, 'Could not remove model', str(exc))
            self._populate(preset.key)

    def _start(self, source=None):
        if self._worker is not None:
            return
        preset = self._preset()
        if not preset:
            return
        needed = sum(spec.size for spec in (preset.model, preset.projector)
                     if not (preset.folder(self.root) / spec.name).is_file())
        if needed > self.hardware.free_disk:
            QMessageBox.warning(self, 'Not enough disk space', 'Choose another model storage folder with more free space.')
            return
        self._stop = threading.Event()
        self.progress.setValue(0)
        self.progress.show()
        self.pause.show()
        self.list.setEnabled(False)
        self.browse.setEnabled(False)
        self.use.setEnabled(False)
        self.download.setEnabled(False)
        self.import_button.setEnabled(False)
        self.remove.setEnabled(False)
        worker = FunctionWorker(lambda report: install_model(preset, self.root, source=source, stop=self._stop,
                                 progress=lambda f: report('Installing model', f)), self)
        self._worker = worker
        worker.progress.connect(lambda _, f: self.progress.setValue(round(max(0, f) * 100)))
        worker.failed.connect(self._failed)
        worker.finished.connect(self._finished)
        worker.start()

    def _pause(self):
        if self._stop:
            self._stop.set()
            self.pause.setEnabled(False)

    def _failed(self, message):
        if not self._closing and 'paused' not in message.lower():
            QMessageBox.warning(self, 'Model installation failed', message)

    def _finished(self):
        worker, self._worker = self._worker, None
        if worker:
            worker.deleteLater()
        self.pause.hide()
        self.pause.setEnabled(True)
        self.progress.hide()
        self.list.setEnabled(True)
        self.browse.setEnabled(True)
        self._populate(self._preset().key)
        if self._closing:
            super().reject()

    def _use(self):
        preset = self._preset()
        if preset and installed(preset, self.root):
            backend = 'fihria_1_7b' if preset.family == 'fihria' else 'llamacpp_q8'
            self.result_settings = replace(self.settings, model_preset=preset.key, models_dir=str(self.root),
                                           engine_backend=backend, setup_completed=True)
            self.accept()

    def _defer(self):
        if self._worker is None:
            self.result_settings = replace(self.settings, setup_completed=True)
            self.accept()

    def reject(self):
        if self._worker is not None:
            self._closing = True
            self._pause()
            return
        super().reject()

    def closeEvent(self, event):
        if self._worker is not None:
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)
