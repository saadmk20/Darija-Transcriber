"""Seek control with a waveform derived from the extracted PCM cache."""
from __future__ import annotations

import array
import sys
import wave

from PySide6.QtCore import Qt, QRectF, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QSlider


class WaveformSlider(QSlider):
    waveformClicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._peaks: list[float] = []
        self._wave_pressed = False
        self.setToolTip("Click to seek and play. Drag to scrub.")
        self.setMinimumHeight(36)

    def set_audio(self, path: str = "") -> None:
        peaks = []
        if path:
            try:
                with wave.open(path, "rb") as wav:
                    if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
                        raise ValueError("Expected mono PCM16")
                    total = wav.getnframes()
                    for i in range(240):
                        start = int(total * i / 240)
                        end = int(total * (i + 1) / 240)
                        wav.setpos(start)
                        samples = array.array("h", wav.readframes(end - start))
                        if sys.byteorder != "little":
                            samples.byteswap()
                        peaks.append(max(max(samples, default=0), -min(samples, default=0)) / 32768)
            except (OSError, ValueError, wave.Error, EOFError):
                peaks = []
        maximum = max(peaks, default=0)
        self._peaks = [v / maximum for v in peaks] if maximum else []
        self.update()

    def paintEvent(self, event):
        if not self._peaks:
            return super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        step = self.width() / len(self._peaks)
        fraction = (self.value() - self.minimum()) / max(1, self.maximum() - self.minimum())
        for i, peak in enumerate(self._peaks):
            height = max(3.0, peak * (self.height() - 6))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#39c5b6" if i / len(self._peaks) <= fraction else "#506671"))
            painter.drawRoundedRect(QRectF(i * step, (self.height() - height) / 2,
                                           max(1.0, step - 1), height), 1, 1)
        painter.end()

    def _seek_at(self, x: float) -> None:
        fraction = max(0, min(1, x / max(1, self.width())))
        self.setSliderPosition(round(self.minimum() + fraction * (self.maximum() - self.minimum())))

    def mousePressEvent(self, event):
        if self.maximum() > self.minimum() and event.button() == Qt.MouseButton.LeftButton:
            self._wave_pressed = True
            self.setSliderDown(True)
            self._seek_at(event.position().x())
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._wave_pressed:
            self._seek_at(event.position().x())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._wave_pressed:
            self._seek_at(event.position().x())
            self._wave_pressed = False
            self.setSliderDown(False)
            self.waveformClicked.emit(self.value())
            event.accept()
        else:
            super().mouseReleaseEvent(event)
