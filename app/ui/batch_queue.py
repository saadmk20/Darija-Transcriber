"""Live batch status and retry controls."""
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QListWidget, QPushButton


class BatchQueuePanel(QWidget):
    retryRequested = Signal()
    restartRequested = Signal(int)
    closeRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.entries = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        header = QHBoxLayout()
        self.title = QLabel("Batch queue")
        header.addWidget(self.title, 1)
        self.retry = QPushButton("Retry unfinished")
        self.retry.clicked.connect(self.retryRequested.emit)
        header.addWidget(self.retry)
        self.restart = QPushButton("Restart selected")
        self.restart.setToolTip("Discard the selected unfinished file's checkpoint and start it again")
        self.restart.setEnabled(False)
        self.restart.clicked.connect(lambda: self.restartRequested.emit(self.list.currentRow()))
        header.addWidget(self.restart)
        close = QPushButton("×")
        close.setToolTip("Hide batch queue")
        close.clicked.connect(self.closeRequested.emit)
        header.addWidget(close)
        layout.addLayout(header)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._selection_changed)
        self.list.setMaximumHeight(130)
        layout.addWidget(self.list)
        self.hide()

    def set_paths(self, paths):
        self.entries = [dict(path=p, status="Queued", detail="", project_id="") for p in paths]
        self.refresh()
        self.show()

    def update_item(self, index, status, detail, project_id):
        if 0 <= index < len(self.entries):
            self.entries[index].update(status=status, detail=detail, project_id=project_id)
            self.refresh()

    def refresh(self):
        self.list.clear()
        for entry in self.entries:
            detail = f" · {entry['detail']}" if entry['detail'] else ""
            self.list.addItem(f"{entry['status']} · {Path(entry['path']).name}{detail}")
        completed = sum(e['status'] == 'Completed' for e in self.entries)
        self.title.setText(f"Batch queue · {completed}/{len(self.entries)} completed")
        self.retry.setEnabled(any(e['status'] in ('Failed', 'Stopped') for e in self.entries))
        self._selection_changed(self.list.currentRow())

    def _selection_changed(self, row):
        self.restart.setEnabled(0 <= row < len(self.entries) and
                                self.entries[row]['status'] in ('Failed', 'Stopped') and
                                bool(self.entries[row]['project_id']))
