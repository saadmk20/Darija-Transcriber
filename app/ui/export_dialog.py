"""Choose an export format and destination."""
from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPushButton, QVBoxLayout,
)


class ExportDialog(QDialog):
    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export transcript")
        self.setMinimumWidth(520)
        source = Path(project.source_path)
        self._stem = source.stem or "transcript"
        self._directory = source.parent if source.parent.exists() else Path.home()
        self.format = QComboBox()
        for label, extension in (("Text (.txt)", ".txt"), ("Markdown (.md)", ".md"),
                                 ("JSON with timestamps (.json)", ".json")):
            self.format.addItem(label, extension)
        if project.transcript.has_valid_timestamps:
            self.format.addItem("SubRip subtitles (.srt)", ".srt")
            self.format.addItem("WebVTT subtitles (.vtt)", ".vtt")
        self.destination = QLineEdit(str(self._directory / (self._stem + '.txt')))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        self.format.currentIndexChanged.connect(self._format_changed)
        row = QHBoxLayout()
        row.addWidget(self.destination, 1)
        row.addWidget(browse)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        export = buttons.addButton("Export", QDialogButtonBox.ButtonRole.AcceptRole)
        export.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Format"))
        layout.addWidget(self.format)
        layout.addWidget(QLabel("Destination"))
        layout.addLayout(row)
        layout.addWidget(buttons)

    def _format_changed(self):
        path = Path(self.destination.text()) if self.destination.text() else self._directory / self._stem
        if path.name:
            self.destination.setText(str(path.with_suffix(self.format.currentData())))

    def _browse(self):
        ext = self.format.currentData()
        path, _ = QFileDialog.getSaveFileName(self, "Choose export destination", self.destination.text(),
                                              f"{ext[1:].upper()} file (*{ext})")
        if path:
            self.destination.setText(path)

    def export_path(self):
        path = Path(self.destination.text().strip()).expanduser()
        return path.with_suffix(self.format.currentData())

    def accept(self):
        if not self.destination.text().strip():
            QMessageBox.warning(self, "Destination required", "Choose a destination file first.")
            return
        try:
            path = self.export_path()
        except ValueError:
            QMessageBox.warning(self, "Invalid destination", "Choose a file name for the export.")
            return
        if path.is_dir():
            QMessageBox.warning(self, "Invalid destination", "Choose a file name, not a folder.")
            return
        if path.exists():
            answer = QMessageBox.question(self, "Replace file?", f"Replace {path}?",
                                          QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                          QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
        super().accept()
