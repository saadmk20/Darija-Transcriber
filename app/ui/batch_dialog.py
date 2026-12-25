"""Choose an ordered set of local recordings for batch transcription."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel, QListWidget,
    QPushButton, QVBoxLayout,
)

from app.engine.media_extract import UnsupportedMediaError
from app.ui.file_import import MEDIA_FILE_FILTER, validate_media_path


class BatchDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Open batch")
        self.resize(620, 420)
        layout = QVBoxLayout(self)
        note = QLabel("Choose audio or video files. Each file is saved as its own project.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.files = QListWidget()
        self.files.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        layout.addWidget(self.files, 1)
        row = QHBoxLayout()
        add = QPushButton("Add files")
        add.clicked.connect(self.add_files)
        remove = QPushButton("Remove selected")
        remove.clicked.connect(self.remove_selected)
        row.addWidget(add)
        row.addWidget(remove)
        row.addStretch()
        layout.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.start = buttons.addButton("Transcribe batch", QDialogButtonBox.ButtonRole.AcceptRole)
        self.start.setEnabled(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add audio or video files", "", MEDIA_FILE_FILTER)
        existing = set(self.paths())
        for path in paths:
            try:
                normalized = str(validate_media_path(path).resolve())
            except (OSError, ValueError, UnsupportedMediaError):
                continue
            if normalized not in existing:
                self.files.addItem(normalized)
                existing.add(normalized)
        self.start.setEnabled(self.files.count() > 0)

    def remove_selected(self) -> None:
        for item in self.files.selectedItems():
            self.files.takeItem(self.files.row(item))
        self.start.setEnabled(self.files.count() > 0)

    def paths(self) -> list[str]:
        return [self.files.item(i).text() for i in range(self.files.count())]
