"""Background task workers (Qt threading).

Model loading, media extraction and inference always run off the GUI thread.
Progress and results are delivered back through Qt signals.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)

ProgressFunc = Callable[[str, float | None], None]


class FunctionWorker(QThread):
    """Run ``func(progress)`` in a worker thread and emit progress/result/error."""

    progress = Signal(str, float)  # phase, fraction in [0, 1] or negative for indeterminate
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, func: Callable[[ProgressFunc], Any], parent: Any = None) -> None:
        super().__init__(parent)
        self._func = func

    def emit_progress(self, phase: str, fraction: float | None = None) -> None:
        try:
            self.progress.emit(str(phase), -1.0 if fraction is None else float(fraction))
        except RuntimeError:  # receiver already deleted
            pass

    def run(self) -> None:  # noqa: D401 - QThread entry point
        try:
            result = self._func(self.emit_progress)
        except Exception as exc:
            message = str(exc).strip() or type(exc).__name__
            logger.error("Background task failed: %s", message)
            self.failed.emit(message)
            return
        self.succeeded.emit(result)
