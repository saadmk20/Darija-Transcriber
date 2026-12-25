"""Status/progress panel: phase text, progress bar or indeterminate, elapsed time, errors/retry."""

from __future__ import annotations

import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class ProgressWidget(QWidget):
    retry_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._started_at: float | None = None
        self._finished_elapsed: float | None = None

        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("progressStatus")
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(True)
        self.bar.setFormat("%p%")
        self.bar.setFixedHeight(22)
        self.bar.setStyleSheet("""
            QProgressBar { border: 1px solid #40545f; border-radius: 5px;
                background: #263740; color: #ffffff; text-align: center; }
            QProgressBar::chunk { background: #087f79; border-radius: 4px; }
        """)
        self.bar.hide()

        self.elapsed_label = QLabel("")
        self.elapsed_label.setObjectName("progressElapsed")
        self.elapsed_label.setMinimumWidth(120)

        self.retry_button = QPushButton("Retry")
        self.retry_button.setToolTip("Retry the failed operation")
        self.retry_button.hide()
        self.retry_button.clicked.connect(self.retry_requested.emit)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.status_label, 1)
        top.addWidget(self.elapsed_label, 0, Qt.AlignmentFlag.AlignRight)

        bottom = QHBoxLayout()
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.addWidget(self.bar, 1)
        bottom.addWidget(self.retry_button, 0)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 6)
        layout.setSpacing(4)
        layout.addLayout(top)
        layout.addLayout(bottom)

        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._tick)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _fmt_elapsed(seconds: float) -> str:
        seconds = max(0.0, seconds)
        m, s = divmod(int(seconds), 60)
        return f"Elapsed {m:02d}:{s:02d}"

    def _tick(self) -> None:
        if self._started_at is not None:
            self.elapsed_label.setText(self._fmt_elapsed(time.monotonic() - self._started_at))

    # --------------------------------------------------------------------- API
    def set_idle(self, message: str = "Ready") -> None:
        self._timer.stop()
        self._started_at = None
        self._finished_elapsed = None
        self.status_label.setText(message)
        self.elapsed_label.setText("")
        self.bar.hide()
        self.retry_button.hide()

    def begin(self, phase: str) -> None:
        self._started_at = time.monotonic()
        self._finished_elapsed = None
        self.status_label.setText(phase)
        self.elapsed_label.setText("Elapsed 00:00")
        self.retry_button.hide()
        self.bar.setRange(0, 0)  # indeterminate until a measurable fraction arrives
        self.bar.show()
        self._timer.start()

    def set_progress(self, phase: str, fraction: float | None) -> None:
        if self._started_at is None:
            self.begin(phase)
        else:
            self.status_label.setText(phase)
        if fraction is None or fraction < 0:
            if self.bar.maximum() != 0:
                self.bar.setRange(0, 0)
            self.bar.setTextVisible(False)
        else:
            frac = max(0.0, min(1.0, float(fraction)))
            if self.bar.maximum() == 0:
                self.bar.setRange(0, 1000)
            self.bar.setTextVisible(True)
            self.bar.setValue(int(frac * 1000))

    def finish(self, message: str) -> None:
        elapsed = time.monotonic() - self._started_at if self._started_at is not None else None
        self._timer.stop()
        self._started_at = None
        self.status_label.setText(message)
        if elapsed is not None:
            self._finished_elapsed = elapsed
            self.elapsed_label.setText(f"Done in {elapsed:.1f}s")
        self.bar.hide()
        self.retry_button.hide()

    def set_error(self, message: str, *, retry: bool = True) -> None:
        self._timer.stop()
        self._started_at = None
        self.status_label.setText(f"Error: {message}")
        self.elapsed_label.setText("")
        self.bar.hide()
        self.retry_button.setVisible(retry)
