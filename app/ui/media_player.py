"""Audio/video playback controls (Qt Multimedia): play/pause, seek, time display."""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QStyle,
    QVBoxLayout,
    QWidget,
    QToolButton,
)

from app.engine.audio_preprocess import format_duration
from app.ui.theme import icon
from app.ui.waveform import WaveformSlider

logger = logging.getLogger(__name__)


class MediaPlayerWidget(QWidget):
    """Non-blocking playback widget; playback failure never blocks transcription."""

    playbackError = Signal(str)
    positionChanged = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._loaded = False
        self._seeking = False
        self._duration_ms = 0
        self._has_video = False

        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.audio_output.setVolume(0.9)
        self.player.setAudioOutput(self.audio_output)

        self.video_widget = QVideoWidget(self)
        self.video_widget.setMinimumHeight(140)
        self.video_widget.setMaximumHeight(220)
        self.video_widget.hide()
        self.player.setVideoOutput(self.video_widget)
        self.preview_panel = QWidget()
        preview_layout = QVBoxLayout(self.preview_panel)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_header = QHBoxLayout()
        preview_header.addWidget(QLabel("Video preview"))
        preview_header.addStretch()
        close_preview = QToolButton()
        close_preview.setIcon(icon("close"))
        close_preview.setToolTip("Close video preview")
        close_preview.clicked.connect(lambda: self._set_preview(False))
        preview_header.addWidget(close_preview)
        preview_layout.addLayout(preview_header)
        preview_layout.addWidget(self.video_widget)
        self.preview_panel.hide()

        self.play_button = QPushButton("Play")
        self.play_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self.play_button.setToolTip("Play / pause (Space while player focused)")
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(self.toggle_play)

        self.seek_slider = WaveformSlider()
        self.seek_slider.setRange(0, 0)
        self.seek_slider.setSingleStep(1000)
        self.seek_slider.setPageStep(5000)
        self.seek_slider.setEnabled(False)
        self.seek_slider.waveformClicked.connect(self._play_from_waveform)
        self.seek_slider.sliderPressed.connect(self._on_slider_pressed)
        self.seek_slider.sliderReleased.connect(self._on_slider_released)
        self.seek_slider.sliderMoved.connect(self._on_slider_moved)

        self.time_label = QLabel("00:00 / 00:00")
        self.time_label.setMinimumWidth(120)
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.show_video_button = QPushButton("Show video")
        self.show_video_button.clicked.connect(lambda: self._set_preview(True))
        self.show_video_button.hide()
        self.speed = QComboBox()
        for value in (0.75, 1.0, 1.25, 1.5, 2.0):
            self.speed.addItem(f"{value:g}×", value)
        self.speed.setCurrentIndex(1)
        self.speed.setToolTip("Playback speed")
        self.speed.currentIndexChanged.connect(lambda _: self.player.setPlaybackRate(self.speed.currentData()))
        self.volume = QSlider(Qt.Orientation.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(90)
        self.volume.setMaximumWidth(85)
        self.volume.setToolTip("Volume")
        self.volume.valueChanged.connect(lambda value: self.audio_output.setVolume(value / 100))

        self.error_label = QLabel("")
        self.error_label.setObjectName("warningLabel")
        self.error_label.setWordWrap(True)
        self.error_label.hide()

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(self.play_button)
        controls.addWidget(self.seek_slider, 1)
        controls.addWidget(self.time_label)
        controls.addWidget(self.show_video_button)
        controls.addWidget(self.speed)
        controls.addWidget(self.volume)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(4)
        layout.addWidget(self.preview_panel)
        layout.addWidget(self.error_label)
        layout.addLayout(controls)
        self.player.positionChanged.connect(self._on_position_changed)
        self.player.durationChanged.connect(self._on_duration_changed)
        self.player.playbackStateChanged.connect(self._on_state_changed)
        self.player.errorOccurred.connect(self._on_error)

    # ------------------------------------------------------------------ helpers
    def _update_time_label(self, position_ms: int | None = None) -> None:
        if position_ms is None:
            position_ms = self.player.position() if self._loaded else 0
        pos = max(0.0, position_ms / 1000.0)
        dur = self._duration_ms / 1000.0 if self._duration_ms > 0 else None
        self.time_label.setText(f"{format_duration(pos)} / {format_duration(dur)}")

    def _set_button_state(self, playing: bool) -> None:
        if playing:
            self.play_button.setText("Pause")
            self.play_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPause))
        else:
            self.play_button.setText("Play")
            self.play_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))

    def _show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.show()
        self.playbackError.emit(message)

    # --------------------------------------------------------------------- API
    def _set_preview(self, visible: bool) -> None:
        self.preview_panel.setVisible(visible and self._has_video)
        self.video_widget.setVisible(visible and self._has_video)
        self.show_video_button.setVisible(self._has_video and not visible)

    def set_waveform(self, path: str = "") -> None:
        self.seek_slider.set_audio(path)

    def _play_from_waveform(self, position_ms: int) -> None:
        if self._loaded:
            self.player.setPosition(position_ms)
            self.player.play()

    def load(
        self,
        path: str,
        *,
        is_video: bool = False,
        duration_hint: float | None = None,
    ) -> None:
        self.show()
        self.player.stop()
        self.error_label.hide()
        self._duration_ms = int(duration_hint * 1000) if duration_hint and duration_hint > 0 else 0
        self._has_video = bool(is_video)
        self._loaded = True
        self.seek_slider.setRange(0, max(0, self._duration_ms))
        self.seek_slider.setValue(0)
        self.seek_slider.setEnabled(True)
        self.play_button.setEnabled(True)
        self._set_button_state(False)
        self._update_time_label(0)
        self.set_waveform()
        self._set_preview(self._has_video)
        self.player.setSource(QUrl.fromLocalFile(path))

    def unload(self, message: str = "No media loaded") -> None:
        self.setVisible(bool(message))
        self.player.stop()
        self.player.setSource(QUrl())
        self._loaded = False
        self._has_video = False
        self._duration_ms = 0
        self.seek_slider.setRange(0, 0)
        self.seek_slider.setEnabled(False)
        self.play_button.setEnabled(False)
        self._set_button_state(False)
        self.video_widget.hide()
        self._set_preview(False)
        self.set_waveform()
        self.time_label.setText("00:00 / 00:00")
        if message:
            self._show_error(message)
        else:
            self.error_label.hide()

    def toggle_play(self) -> None:
        if not self._loaded:
            return
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            if self.player.mediaStatus() == QMediaPlayer.MediaStatus.EndOfMedia:
                self.player.setPosition(0)
            self.player.play()

    def seek(self, seconds: float) -> None:
        if not self._loaded:
            return
        ms = max(0, int(seconds * 1000))
        if self._duration_ms > 0:
            ms = min(ms, self._duration_ms)
        self.player.setPosition(ms)
        self.seek_slider.setValue(ms)
        self._update_time_label(ms)

    def stop(self) -> None:
        if self._loaded:
            self.player.stop()
            self.seek_slider.setValue(0)
            self._update_time_label(0)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def current_seconds(self) -> float:
        if not self._loaded:
            return 0.0
        return max(0.0, self.player.position() / 1000.0)

    # ------------------------------------------------------------------ signals
    def _on_position_changed(self, position_ms: int) -> None:
        self.positionChanged.emit(position_ms / 1000.0)
        if not self._seeking:
            self.seek_slider.setValue(int(position_ms))
            self._update_time_label(int(position_ms))

    def _on_duration_changed(self, duration_ms: int) -> None:
        if duration_ms > 0:
            self._duration_ms = int(duration_ms)
            self.seek_slider.setRange(0, self._duration_ms)
            self._update_time_label()

    def _on_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        self._set_button_state(state == QMediaPlayer.PlaybackState.PlayingState)

    def _on_error(self, error: QMediaPlayer.Error, error_string: str) -> None:
        if error == QMediaPlayer.Error.NoError:
            return
        logger.warning("Media playback error: %s (%s)", error_string or error, error)
        self._show_error(
            f"Playback unavailable ({error_string or 'format/codec not supported by the system player'}). "
            "Transcription is not affected."
        )
        self._set_button_state(False)

    def _on_slider_pressed(self) -> None:
        self._seeking = True

    def _on_slider_moved(self, value: int) -> None:
        self._update_time_label(value)

    def _on_slider_released(self) -> None:
        self._seeking = False
        value = int(self.seek_slider.value())
        if self._loaded:
            self.player.setPosition(value)
            self._update_time_label(value)
