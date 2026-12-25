"""Main application window for Darija Transcription Studio."""

from __future__ import annotations

import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt, QSize, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.config import APP_DISPLAY_NAME, APP_VERSION, AppPaths, DEFAULT_MODEL_ID
from app.data.database import Database
from app.data.repositories import ProjectRepository
from app.engine.asr_interface import ASREngine, BACKEND_FIHRIA, BACKEND_TRANSFORMERS
from app.engine.audio_preprocess import format_duration
from app.engine.media_extract import (
    MediaError,
    MediaInfo,
    NoAudioStreamError,
    UnsupportedMediaError,
    probe_media,
    require_ffmpeg,
)
from app.engine.engine_factory import create_asr_engine
from app.models.project import Project
from app.models.transcript import TimestampUnavailableError
from app.services.export_service import ExportError, export_json, export_markdown, export_srt, export_txt, export_vtt
from app.services.project_service import ProjectService
from app.services.settings_service import AppSettings, SettingsService
from app.services.transcription_service import TranscriptionService
from app.services.chunk_transcription import TranscriptionPaused
from app.services.batch_service import BatchResult, transcribe_batch
from app.ui.batch_dialog import BatchDialog
from app.ui.export_dialog import ExportDialog
from app.ui.batch_queue import BatchQueuePanel
from app.ui.mixed_text_delegate import configure_text_direction
from app.ui.theme import ASSETS, icon, stylesheet
from app.ui.file_import import (
    choose_media_file,
    first_supported_path,
    format_size,
    validate_media_path,
)
from app.ui.media_player import MediaPlayerWidget
from app.ui.progress_widget import ProgressWidget
from app.ui.settings_dialog import SettingsDialog
from app.ui.model_manager import ModelManager
from app.services.model_catalog import CATALOG
from app.ui.transcript_editor import TranscriptEditor
from app.ui.workers import FunctionWorker, ProgressFunc

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    live_text_ready = Signal(str)
    batch_item_ready = Signal(int, str, str, str)

    def __init__(
        self,
        paths: AppPaths | None = None,
        initial_path: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.paths = paths or AppPaths.from_data_dir()
        self.paths.ensure_directories()

        self.db = Database(self.paths.db_path)
        self.db.initialize()
        self.repository = ProjectRepository(self.db)
        self.project_service = ProjectService(self.paths, self.repository)
        self.settings_service = SettingsService(self.paths.settings_path)
        self.settings: AppSettings = self.settings_service.load()
        self.engine: ASREngine = create_asr_engine(
            self.settings.asr_settings(), data_dir=self.paths.data_dir
        )
        self.transcription_service = TranscriptionService(self.paths, self.project_service)

        self.current_project: Project | None = None
        self._media_info: MediaInfo | None = None
        self._source_has_audio = False
        self._pending_open_path: str = ""

        self._busy = False
        self._worker: FunctionWorker | None = None
        self._worker_kind: str | None = None
        self._worker_success: Callable[[Any], None] | None = None
        self._retry_callback: Callable[[], None] | None = None
        self._batch_stop: threading.Event | None = None
        self._active_batch_indices: list[int] = []
        self._transcription_stop: threading.Event | None = None

        self._build_ui()
        self.live_text_ready.connect(self._show_live_text, Qt.ConnectionType.QueuedConnection)
        self.batch_item_ready.connect(self.batch_queue.update_item, Qt.ConnectionType.QueuedConnection)
        self._refresh_model_status()
        self._refresh_recent_projects()
        self._refresh_project_labels()
        self._update_actions()
        self.progress_widget.set_idle("Open a media file to begin.")

        if initial_path:
            QTimer.singleShot(0, lambda: self.open_media_path(initial_path))

    # ------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        self.setWindowTitle(f"{APP_DISPLAY_NAME} {APP_VERSION}")
        self.resize(1240, 820)
        self.setMinimumSize(980, 660)
        self.setAcceptDrops(True)
        self.setStyleSheet(stylesheet())

        # Toolbar -----------------------------------------------------------
        toolbar = QToolBar("Main toolbar", self)
        toolbar.setObjectName("mainToolbar")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toolbar.setIconSize(QSize(18, 18))
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)

        brand = QWidget()
        brand.setFixedWidth(265)
        brand_row = QHBoxLayout(brand)
        brand_row.setContentsMargins(0, 0, 10, 0)
        logo = QLabel()
        logo.setPixmap(QPixmap(str(ASSETS / "logo.png")).scaled(
            42, 42, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        ))
        brand_row.addWidget(logo)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        title = QLabel("Darija Transcription Studio")
        title.setObjectName("brandTitle")
        subtitle = QLabel("Moroccan speech to text")
        subtitle.setObjectName("brandSubtitle")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        brand_row.addLayout(titles)
        toolbar.addWidget(brand)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)

        self.action_open = QAction(
            icon("folder"), "Open Media", self
        )
        self.action_open.setShortcut(QKeySequence("Ctrl+O"))
        self.action_open.setToolTip("Open an audio or video file (Ctrl+O). You can also drag and drop a file.")
        self.action_open.triggered.connect(self._on_open_media)
        self.action_batch = QAction(icon("folder"), "Open Batch", self)
        self.action_batch.triggered.connect(self._on_open_batch)
        self.addAction(self.action_open)

        self.action_transcribe = QAction(
            icon("play", "#ffffff"), "Transcribe", self
        )
        self.action_transcribe.setShortcut(QKeySequence("F5"))
        self.action_transcribe.setToolTip("Extract audio and transcribe with the selected model (F5)")
        self.action_transcribe.triggered.connect(self._on_transcribe)

        self.action_save = QAction(
            icon("save"), "Save Project", self
        )
        self.action_save.setShortcut(QKeySequence("Ctrl+S"))
        self.action_save.setToolTip("Save the project and transcript to the local database (Ctrl+S)")
        self.action_save.triggered.connect(self._on_save_project)

        self.action_export = QAction(
            icon("export"), "Export", self
        )
        self.action_export.setShortcut(QKeySequence("Ctrl+E"))
        self.action_export.setToolTip("Export the transcript as TXT (Ctrl+E)")
        self.action_export.triggered.connect(self._on_export)

        self.action_settings = QAction(
            icon("settings"), "Settings", self
        )
        self.action_settings.setShortcut(QKeySequence("Ctrl+,"))
        self.action_settings.triggered.connect(self._on_settings)
        self.action_models = QAction(icon("settings"), "Models", self)
        self.action_models.setToolTip("Download, import or switch GGUF models")
        self.action_models.triggered.connect(lambda: self._on_models())

        self.open_button = QToolButton()
        self.open_button.setText("Open")
        self.open_button.setFixedWidth(100)
        self.open_button.setIcon(icon("folder"))
        self.open_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.open_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        open_menu = QMenu(self.open_button)
        open_menu.addAction(self.action_open)
        open_menu.addAction(self.action_batch)
        self.open_button.setMenu(open_menu)
        toolbar.addWidget(self.open_button)
        for action, width in ((self.action_transcribe, 140), (self.action_save, 145),
                              (self.action_export, 105), (self.action_models, 95), (self.action_settings, 115)):
            toolbar.addAction(action)
            toolbar.widgetForAction(action).setFixedWidth(width)
        toolbar.widgetForAction(self.action_transcribe).setObjectName("primaryAction")

        # Sidebar -----------------------------------------------------------
        sidebar = QWidget()
        sidebar.setMinimumWidth(280)
        sidebar.setMaximumWidth(340)
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(10, 10, 10, 10)
        sb.setSpacing(6)

        sb.addWidget(self._section_title("CURRENT MEDIA"))
        self.file_name_label = QLabel("No media open")
        self.file_name_label.setWordWrap(True)
        self.file_name_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.file_meta_label = QLabel("Open or drop an audio/video file.")
        self.file_meta_label.setWordWrap(True)
        self.file_meta_label.setObjectName("hintLabel")
        self.source_warning_label = QLabel("")
        self.source_warning_label.setWordWrap(True)
        self.source_warning_label.setObjectName("warningLabel")
        self.source_warning_label.hide()
        sb.addWidget(self.file_name_label)
        sb.addWidget(self.file_meta_label)
        sb.addWidget(self.source_warning_label)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        sb.addWidget(line)

        self.project_status_label = QLabel("No project open")
        self.project_status_label.setWordWrap(True)
        self.project_id_label = QLabel("")
        self.project_id_label.setObjectName("hintLabel")
        self.project_id_label.setWordWrap(True)
        self.project_id_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.project_status_label.hide()
        self.project_id_label.hide()

        line2 = QFrame()
        line2.setFrameShape(QFrame.Shape.HLine)
        line2.setFrameShadow(QFrame.Shadow.Sunken)
        sb.addWidget(line2)

        sb.addWidget(self._section_title("MODEL"))
        self.model_status_label = QLabel("Model not loaded")
        self.model_status_label.setObjectName("modelStatus")
        self.model_status_label.setWordWrap(True)
        self.model_name_label = model_name = QLabel()
        model_name.setObjectName("hintLabel")
        model_name.setWordWrap(True)
        sb.addWidget(self.model_status_label)
        sb.addWidget(model_name)

        line3 = QFrame()
        line3.setFrameShape(QFrame.Shape.HLine)
        line3.setFrameShadow(QFrame.Shadow.Sunken)
        sb.addWidget(line3)

        sb.addWidget(self._section_title("RECENT PROJECTS"))
        self.recent_list = QListWidget()
        self.recent_list.setMinimumHeight(140)
        self.recent_list.setToolTip("Double-click a saved project to reopen it")
        self.recent_list.itemDoubleClicked.connect(self._on_recent_activated)
        sb.addWidget(self.recent_list, 1)

        recent_buttons = QHBoxLayout()
        recent_buttons.setContentsMargins(0, 0, 0, 0)
        self.open_recent_button = QPushButton("Open Selected")
        self.open_recent_button.clicked.connect(self._on_open_selected_recent)
        self.delete_recent_button = QPushButton("Delete…")
        self.delete_recent_button.setToolTip("Delete the selected saved project (asks for confirmation)")
        self.delete_recent_button.clicked.connect(self._on_delete_recent)
        recent_buttons.addWidget(self.open_recent_button)
        recent_buttons.addWidget(self.delete_recent_button)
        sb.addLayout(recent_buttons)
        self.show_queue_button = QPushButton("Show batch queue")
        self.show_queue_button.setEnabled(False)
        self.show_queue_button.clicked.connect(lambda: self.batch_queue.show())
        sb.addWidget(self.show_queue_button)

        # Center ------------------------------------------------------------
        self.editor = TranscriptEditor()
        self.editor.editCommitted.connect(self._on_edit_committed)
        self.editor.segmentEdited.connect(self._on_segment_edited)
        self.editor.timestampClicked.connect(self._on_timestamp_clicked)
        self.editor.copyRequested.connect(self._on_copy_transcript)
        self.editor.retranscribeRequested.connect(self._on_retranscribe_range)

        self.live_panel = QWidget()
        live_layout = QVBoxLayout(self.live_panel)
        self.live_label = QLabel("Live transcription")
        self.live_preview = QPlainTextEdit()
        configure_text_direction(self.live_preview)
        self.live_preview.setReadOnly(True)
        self.live_preview.setPlaceholderText("Waiting for the model…")
        live_layout.addWidget(self.live_label)
        live_layout.addWidget(self.live_preview, 1)
        self.live_panel.hide()

        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(8, 8, 8, 4)
        self.player = MediaPlayerWidget()
        self.player.positionChanged.connect(self.editor.highlight_position)
        self.player.hide()
        center_layout.addWidget(self.player)
        self.batch_queue = BatchQueuePanel()
        self.batch_queue.retryRequested.connect(self._retry_batch_queue)
        self.batch_queue.restartRequested.connect(self._restart_batch_item)
        self.batch_queue.closeRequested.connect(self.batch_queue.hide)
        center_layout.addWidget(self.batch_queue)
        center_layout.addWidget(self.editor, 1)
        center_layout.addWidget(self.live_panel, 1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(sidebar)
        splitter.addWidget(center)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setChildrenCollapsible(False)

        # Bottom: player + progress ----------------------------------------
        self.progress_widget = ProgressWidget()
        self.progress_widget.retry_requested.connect(self._on_retry_requested)

        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(6, 6, 6, 4)
        root_layout.setSpacing(4)
        root_layout.addWidget(splitter, 1)
        root_layout.addWidget(self.progress_widget)
        self.stop_batch_button = QPushButton("Stop after current file")
        self.stop_batch_button.clicked.connect(self._stop_batch)
        self.stop_batch_button.hide()
        root_layout.addWidget(self.stop_batch_button, 0, Qt.AlignmentFlag.AlignRight)
        self.pause_button = QPushButton("Pause after current chunk")
        self.pause_button.clicked.connect(self._pause_transcription)
        self.pause_button.hide()
        root_layout.addWidget(self.pause_button, 0, Qt.AlignmentFlag.AlignRight)
        self.setCentralWidget(root)

        self.setStatusBar(QStatusBar(self))
        self.statusBar().showMessage(f"Ready · {APP_DISPLAY_NAME} {APP_VERSION}")

    @staticmethod
    def _section_title(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("sectionTitle")
        return label

    # ---------------------------------------------------------------- actions
    def _update_actions(self) -> None:
        has_project = self.current_project is not None
        source_ok = bool(has_project and self.current_project.source_exists)
        self.action_open.setEnabled(not self._busy)
        self.action_batch.setEnabled(not self._busy)
        self.open_button.setEnabled(not self._busy)
        can_transcribe = (
            not self._busy
            and has_project
            and source_ok
            and (self._source_has_audio or self._media_info is None)
        )
        self.action_transcribe.setEnabled(can_transcribe)
        self.action_save.setEnabled(has_project and not self._busy)
        self.action_export.setEnabled(has_project and not self._busy and self.current_project.is_transcribed)
        self.action_settings.setEnabled(not self._busy)
        self.action_models.setEnabled(not self._busy)
        self.open_recent_button.setEnabled(not self._busy and self.recent_list.currentItem() is not None)
        self.delete_recent_button.setEnabled(not self._busy and self.recent_list.currentItem() is not None)

    def _refresh_model_status(self) -> None:
        backend = self.settings.engine_backend
        self.model_name_label.setText(
            "fihrIA-ASR 1.7B · llama.cpp" if backend == BACKEND_FIHRIA else
            "MoulSot v0.3 · PyTorch" if backend == BACKEND_TRANSFORMERS else
            f"MoulSot v0.3 · {DEFAULT_MODEL_ID}"
        )
        if self.settings.model_preset in CATALOG:
            self.model_name_label.setText(CATALOG[self.settings.model_preset].name + ' · llama.cpp')
        status = self.engine.status
        if status == "ready":
            text = f"Ready — {self.engine.device}, {self.engine.dtype}"
            if getattr(self.engine, "load_seconds", None):
                text += f" · loaded in {self.engine.load_seconds:.1f}s"
        elif status == "loading":
            text = self.engine.status_message or "Loading model…"
        elif status == "error":
            text = f"Error — {self.engine.status_message}"
        else:
            text = "Not loaded (loads on first transcription)"
        self.model_status_label.setText(text)

    def _refresh_project_labels(self) -> None:
        project = self.current_project
        if project is None:
            self.file_name_label.setText("No media open")
            self.file_meta_label.setText("Open or drop an audio/video file.")
            self.source_warning_label.hide()
            self.project_status_label.setText("No project open")
            self.project_id_label.setText("")
            return

        self.file_name_label.setText(project.source_filename or Path(project.source_path).name)
        kind = (project.media_type or "media").capitalize()
        parts = [kind, format_size(project.file_size_bytes), format_duration(project.duration_seconds)]
        if self._media_info is not None:
            mi = self._media_info
            if mi.audio_codec:
                parts.append(mi.audio_codec.upper() if len(mi.audio_codec) <= 4 else mi.audio_codec)
            if mi.sample_rate:
                parts.append(f"{mi.sample_rate / 1000:.1f} kHz" if mi.sample_rate >= 1000 else f"{mi.sample_rate} Hz")
            if not mi.has_audio:
                parts.append("NO AUDIO TRACK")
        self.file_meta_label.setText(" · ".join(parts))

        if project.source_exists:
            self.source_warning_label.hide()
            self.source_warning_label.setText("")
        else:
            self.source_warning_label.setText(
                f"Source media is missing:\n{project.source_path}\n"
                "The saved transcript is preserved, but playback and re-transcription "
                "need the original file back at this path."
            )
            self.source_warning_label.show()

        if self.transcription_service.checkpoints.status(project.project_id) == "running":
            status = "Transcription interrupted · select Transcribe to resume"
        elif not project.is_transcribed:
            status = "Saved · Not transcribed"
        elif project.is_edited:
            status = "Transcribed · Edited transcript (autosaved)"
        else:
            status = "Transcribed · Original ASR output"
        if project.transcription_elapsed_seconds is not None:
            status += f"\nASR time: {project.transcription_elapsed_seconds:.1f}s"
        if project.model_id:
            status += f"\nModel: {project.model_id}"
            if project.model_revision:
                status += f" @ {project.model_revision[:10]}"
        self.project_status_label.setText(status)

        pid = project.project_id
        created = (project.created_at or "")[:16].replace("T", " ")
        updated = (project.updated_at or "")[:16].replace("T", " ")
        self.project_id_label.setText(f"ID {pid[:8]}… · created {created} · updated {updated}")

    def _refresh_recent_projects(self) -> None:
        selected_pid = None
        if self.recent_list.currentItem() is not None:
            selected_pid = self.recent_list.currentItem().data(Qt.ItemDataRole.UserRole)
        current_pid = self.current_project.project_id if self.current_project else None
        self.recent_list.blockSignals(True)
        self.recent_list.clear()
        interrupted = self.transcription_service.checkpoints.running_ids()
        for summary in self.project_service.list_summaries():
            name = summary.source_filename or Path(summary.source_path).name or "(unknown file)"
            state = "edited" if summary.is_edited else ("transcribed" if summary.has_transcript else "no transcript")
            if summary.project_id in interrupted:
                state = "resume available"
            stamp = (summary.updated_at or "")[:16].replace("T", " ")
            item = QListWidgetItem(f"{name}\n{stamp} · {state}")
            item.setData(Qt.ItemDataRole.UserRole, summary.project_id)
            item.setToolTip(f"{summary.source_path}\nProject {summary.project_id}")
            self.recent_list.addItem(item)
            if summary.project_id == (selected_pid or current_pid):
                self.recent_list.setCurrentItem(item)
        self.recent_list.blockSignals(False)
        self._update_actions()

    # ------------------------------------------------------------ worker glue
    def _start_worker(
        self,
        kind: str,
        initial_phase: str,
        func: Callable[[ProgressFunc], Any],
        on_success: Callable[[Any], None],
        retry_callback: Callable[[], None] | None = None,
    ) -> bool:
        if self._busy:
            self.statusBar().showMessage("Please wait for the current task to finish.", 4000)
            return False
        self._busy = True
        self._worker_kind = kind
        self._worker_success = on_success
        self._retry_callback = retry_callback
        self.progress_widget.begin(initial_phase)
        worker = FunctionWorker(func, self)
        worker.progress.connect(lambda phase, frac, w=worker: self._on_worker_progress(w, phase, frac))
        worker.succeeded.connect(lambda result, w=worker: self._on_worker_succeeded(w, result))
        worker.failed.connect(lambda message, w=worker: self._on_worker_failed(w, message))
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        self._update_actions()
        worker.start()
        return True

    def _on_worker_progress(self, worker: FunctionWorker, phase: str, fraction: float) -> None:
        if worker is not self._worker:
            return
        frac = None if fraction < 0 else fraction
        self.progress_widget.set_progress(phase, frac)
        if self._worker_kind == "transcribe":
            low = phase.lower()
            if "loading" in low or "resolving" in low or "preparing" in low:
                if self.engine.status != "ready":
                    self.model_status_label.setText(f"{phase}")
            elif self.engine.status == "ready":
                self._refresh_model_status()

    def _on_worker_succeeded(self, worker: FunctionWorker, result: Any) -> None:
        if worker is not self._worker:
            return
        callback = self._worker_success
        self._worker = None
        self._worker_kind = None
        self._worker_success = None
        self._busy = False
        self._retry_callback = None
        self._refresh_model_status()
        if callback is not None:
            try:
                callback(result)
            except Exception as exc:  # pragma: no cover - defensive UI
                logger.exception("Error handling background result")
                self.progress_widget.set_error(f"Unexpected error after task: {exc}", retry=False)
        self._update_actions()

    def _on_worker_failed(self, worker: FunctionWorker, message: str) -> None:
        if worker is not self._worker:
            return
        self.stop_batch_button.hide()
        self.pause_button.hide()
        self._transcription_stop = None
        if self._worker_kind == "batch":
            for index in self._active_batch_indices:
                entry = self.batch_queue.entries[index]
                if entry['status'] in ('Queued', 'Running'):
                    self.batch_queue.update_item(index, "Failed", message, entry['project_id'])
            self._active_batch_indices = []
        self._batch_stop = None
        if self._worker_kind in ("transcribe", "batch") and self.live_preview.toPlainText():
            self.live_label.setText("Incomplete preview · select and copy any text to keep it")
        else:
            self.live_panel.hide()
        self.editor.show()
        self._worker = None
        self._worker_kind = None
        self._worker_success = None
        self._busy = False
        retry = self._retry_callback
        self._refresh_model_status()
        self._refresh_project_labels()
        self.progress_widget.set_error(message, retry=retry is not None)
        self.statusBar().showMessage("Operation failed — see the error above.", 6000)
        self._update_actions()

    def _on_retry_requested(self) -> None:
        if self._busy:
            return
        retry = self._retry_callback
        if retry is not None:
            self._retry_callback = None
            retry()

    # -------------------------------------------------------------- open media
    def _on_open_batch(self) -> None:
        if self._busy:
            return
        dialog = BatchDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted or not dialog.paths():
            return
        self.batch_queue.set_paths(dialog.paths())
        self.show_queue_button.setEnabled(True)
        self._start_batch_queue(list(range(len(self.batch_queue.entries))))

    def _retry_batch_queue(self) -> None:
        if self._busy:
            return
        indices = [i for i, entry in enumerate(self.batch_queue.entries)
                   if entry['status'] in ('Failed', 'Stopped')]
        if indices:
            self._start_batch_queue(indices)

    def _restart_batch_item(self, index: int) -> None:
        if self._busy or not 0 <= index < len(self.batch_queue.entries):
            return
        entry = self.batch_queue.entries[index]
        if entry['status'] not in ('Failed', 'Stopped') or not entry['project_id']:
            return
        answer = QMessageBox.question(self, "Restart selected file?",
                                      "Discard this file's saved transcription checkpoint and start again?",
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.No)
        if answer == QMessageBox.StandardButton.Yes:
            self.transcription_service.checkpoints.reset(entry['project_id'])
            self._start_batch_queue([index])

    def _start_batch_queue(self, indices: list[int]) -> None:
        self._active_batch_indices = list(indices)
        self.editor.flush_pending()
        self._sync_engine_settings()
        entries = [dict(self.batch_queue.entries[i]) for i in indices]
        for i, entry in zip(indices, entries):
            self.batch_queue.update_item(i, "Queued", "", entry['project_id'])
        self.batch_queue.show()
        self._batch_stop = stop = threading.Event()
        self.live_preview.clear()
        self.live_label.setText("Batch transcription · live preview")
        self.editor.hide()
        self.live_panel.show()
        self.stop_batch_button.show()
        self.stop_batch_button.setEnabled(True)
        engine, service, ffmpeg = self.engine, self.transcription_service, self.settings.ffmpeg_path

        def task(progress: ProgressFunc) -> BatchResult:
            return transcribe_batch(
                [e['path'] for e in entries], service, engine, ffmpeg_path=ffmpeg,
                progress=progress, partial=self.live_text_ready.emit, stop=stop,
                project_ids=[e['project_id'] for e in entries],
                on_item=lambda i, status, detail, pid: self.batch_item_ready.emit(indices[i], status, detail, pid),
            )

        self._start_worker("batch", "Preparing batch…", task, self._on_batch_finished)

    def _stop_batch(self) -> None:
        if self._batch_stop:
            self._batch_stop.set()
            self.stop_batch_button.setEnabled(False)
            self.statusBar().showMessage("Batch will stop after the current file.", 5000)

    def _on_batch_finished(self, result: BatchResult) -> None:
        self._active_batch_indices = []
        self._batch_stop = None
        self.stop_batch_button.hide()
        self.live_panel.hide()
        self.editor.show()
        self._refresh_recent_projects()
        if result.completed:
            self.open_project(result.completed[-1])
        self.progress_widget.finish(f"Batch finished · {len(result.completed)} saved")
        if result.errors:
            details = "\n".join(f"{name}: {error}" for name, error in result.errors)
            QMessageBox.warning(self, "Batch results", f"{len(result.completed)} saved. Failed files\n{details}")
        elif result.stopped:
            self.statusBar().showMessage("Batch stopped. Completed projects were saved.", 5000)

    def _on_open_media(self) -> None:
        if self._busy:
            return
        start_dir = ""
        if self.current_project is not None:
            start_dir = str(Path(self.current_project.source_path).parent)
        path = choose_media_file(self, start_dir)
        if path:
            self.open_media_path(path)

    def open_media_path(self, path: str) -> None:
        if self._busy:
            self.statusBar().showMessage("Please wait for the current task to finish.", 4000)
            return
        try:
            p = validate_media_path(path)
        except (FileNotFoundError, UnsupportedMediaError) as exc:
            QMessageBox.warning(self, "Cannot open file", str(exc))
            return
        self.editor.flush_pending()
        self._pending_open_path = str(p)
        ffmpeg_setting = self.settings.ffmpeg_path
        tools_dir = self.paths.tools_dir

        def task(progress: ProgressFunc) -> MediaInfo:
            progress("Reading media info…", None)
            tools = require_ffmpeg(ffmpeg_setting or None, tools_dir)
            return probe_media(p, tools)

        self._start_worker(
            "probe",
            "Reading media info…",
            task,
            self._on_media_probed,
            retry_callback=lambda path_str=str(p): self.open_media_path(path_str),
        )

    def _on_media_probed(self, info: MediaInfo) -> None:
        self._media_info = info
        self._source_has_audio = bool(info.has_audio)
        project = self.project_service.create_project(info, info.path)
        self.current_project = project
        self.editor.set_transcript(None)
        if info.has_audio:
            self.player.load(
                project.source_path,
                is_video=(info.media_type == "video"),
                duration_hint=info.duration_seconds,
            )
            if Path(project.source_path).suffix.lower() == ".wav":
                self.player.set_waveform(project.source_path)
        else:
            self.player.unload(f"'{info.filename}' has no audio track — nothing to transcribe.")
        self._refresh_project_labels()
        self._refresh_recent_projects()
        self._refresh_model_status()
        self._update_actions()
        if info.has_audio:
            self.progress_widget.set_idle(f"Loaded {info.filename}. Click Transcribe to run the selected model.")
        else:
            self.progress_widget.set_idle(
                f"Loaded {info.filename}, but it has no audio track. Choose a file with audio."
            )
        self.statusBar().showMessage(f"Opened {info.filename}", 5000)

    # ------------------------------------------------------------- transcription
    def _sync_engine_settings(self) -> None:
        target = self.settings.asr_settings()
        current_backend = getattr(getattr(self.engine, "settings", None), "backend", None)
        if current_backend != target.backend:
            # Backend switched (e.g. Q8 GGUF <-> BF16 PyTorch): swap the engine.
            if self.engine.is_loaded:
                self.engine.unload()
            self.engine = create_asr_engine(target, data_dir=self.paths.data_dir)
        elif self.engine.is_loaded and self.engine.settings.load_key() != target.load_key():
            self.engine.unload()
            self.engine.settings = target
        elif not self.engine.is_loaded:
            if self.engine.status == "error":
                self.engine = create_asr_engine(target, data_dir=self.paths.data_dir)
            else:
                self.engine.settings = target
        else:
            self.engine.settings = target
        self._refresh_model_status()

    def _on_transcribe(self) -> None:
        if self._busy:
            return
        project = self.current_project
        if project is None:
            QMessageBox.information(
                self,
                "Transcribe",
                "Open an audio or video file (or a saved project) before transcribing.",
            )
            return
        if not project.source_exists:
            QMessageBox.warning(
                self,
                "Source media missing",
                "The original media file could not be found:\n\n"
                f"{project.source_path}\n\n"
                "Transcription needs the source recording. The saved transcript is preserved; "
                "restore the file and try again.",
            )
            return
        if not project.is_transcribed and self._media_info is not None and not self._media_info.has_audio:
            QMessageBox.information(self, "No audio", "This file has no audio track to transcribe.")
            return
        self.editor.flush_pending()
        restart = False
        if self.transcription_service.checkpoints.status(project.project_id) == "running":
            dialog = QMessageBox(self)
            dialog.setWindowTitle("Interrupted transcription")
            dialog.setText("A saved checkpoint is available. Resume the remaining audio or start over?")
            resume = dialog.addButton("Resume", QMessageBox.ButtonRole.AcceptRole)
            start_over = dialog.addButton("Start over", QMessageBox.ButtonRole.DestructiveRole)
            dialog.addButton(QMessageBox.StandardButton.Cancel)
            dialog.exec()
            if dialog.clickedButton() == start_over:
                restart = True
            elif dialog.clickedButton() != resume:
                return
        elif project.is_transcribed:
            answer = QMessageBox.question(
                self,
                "Replace existing transcript?",
                "This project already has a transcript. Re-transcribing will replace the current "
                "transcript and its edits with new ASR output.\n\nContinue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._sync_engine_settings()
        self._start_transcribe_worker(restart=restart)

    def _start_transcribe_worker(self, restart: bool = False) -> None:
        project = self.current_project
        if project is None:
            return
        self._sync_engine_settings()
        engine = self.engine
        service = self.transcription_service
        ffmpeg_setting = self.settings.ffmpeg_path

        # Warn when a long file will run on the CPU device: it can take many
        # minutes and looks "stuck" because there's no per-token progress.
        duration = project.duration_seconds or (self._media_info.duration_seconds if self._media_info else 0)
        if (
            duration > 120
            and getattr(engine, "device", "").lower() == "cpu"
            and getattr(engine, "backend", None) != "transformers"
        ):
            answer = QMessageBox.warning(
                self,
                "Long file on CPU",
                f"This recording is about {duration/60:.1f} minutes long and transcription is "
                "set to run on the CPU. On CPU it can take several minutes and will appear to "
                "do nothing for stretches (the model is encoding the audio).\n\n"
                "For much faster transcription, open Settings and set Device to \"Auto\" or "
                "\"CUDA GPU\" (needs an NVIDIA driver).\n\nContinue on CPU anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        self._transcription_stop = stop = threading.Event()
        self.pause_button.setEnabled(True)
        self.pause_button.show()

        def task(progress: ProgressFunc):
            if restart:
                service.checkpoints.reset(project.project_id)
            try:
                return service.transcribe(
                    project, engine, ffmpeg_path=ffmpeg_setting, progress=progress,
                    partial=self.live_text_ready.emit, stop=stop,
                )
            except TranscriptionPaused:
                return None

        self.live_preview.clear()
        self.live_label.setText("Live transcription · read only until complete")
        self.editor.hide()
        self.live_panel.show()

        self._start_worker(
            "transcribe",
            "Preparing transcription…",
            task,
            self._on_transcription_finished,
            retry_callback=self._retry_transcribe,
        )

    def _on_retranscribe_range(self, segment_id: int, start: float, end: float) -> None:
        if self._busy or self.current_project is None:
            return
        project = self.current_project
        if not project.source_exists:
            QMessageBox.warning(self, "Source media missing", "Restore the original recording first.")
            return
        self.editor.flush_pending()
        self._sync_engine_settings()
        engine, service, ffmpeg = self.engine, self.transcription_service, self.settings.ffmpeg_path
        self.live_preview.clear()
        self.live_label.setText(f"Retranscribing {format_duration(start)} – {format_duration(end)}")
        self.editor.hide()
        self.live_panel.show()

        def task(progress: ProgressFunc) -> str:
            return service.retranscribe_range(project, start, end, engine, ffmpeg, progress,
                                              self.live_text_ready.emit)

        def finished(text: str) -> None:
            self.live_panel.hide()
            self.editor.show()
            if not text:
                QMessageBox.information(self, "Empty result", "The model returned no text. Your existing text was kept.")
                return
            answer = QMessageBox.question(self, "Apply retranscription?",
                                          f"Replace the selected range's text with this result?\n\n{text}",
                                          QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                          QMessageBox.StandardButton.No)
            if answer == QMessageBox.StandardButton.Yes:
                updated = self.project_service.update_segment_text(project.project_id, segment_id, text)
                if updated:
                    self.current_project = updated
                    self.editor.set_transcript(updated.transcript)
                    self._refresh_project_labels()
                    self._refresh_recent_projects()
            self.progress_widget.finish("Range retranscription complete")

        self._start_worker("range", "Retranscribing selected range…", task, finished)

    def _retry_transcribe(self) -> None:
        if self._busy or self.current_project is None:
            return
        self._start_transcribe_worker()

    def _pause_transcription(self) -> None:
        if self._transcription_stop:
            self._transcription_stop.set()
            self.pause_button.setEnabled(False)
            self.statusBar().showMessage("Pausing after the current chunk…")

    def _on_transcription_finished(self, payload) -> None:
        self.pause_button.hide()
        self._transcription_stop = None
        self.live_panel.hide()
        self.editor.show()
        if payload is None:
            if self.current_project:
                self.current_project = self.project_service.get(self.current_project.project_id)
            self._refresh_project_labels()
            self._refresh_recent_projects()
            self.progress_widget.finish("Paused · select Transcribe to resume")
            return
        project, result = payload
        if self.current_project is None or self.current_project.project_id != project.project_id:
            self._refresh_recent_projects()
            return
        self.current_project = project
        self.editor.set_transcript(project.transcript)
        if project.source_exists and not self.player.is_loaded:
            self.player.load(
                project.source_path,
                is_video=(project.media_type == "video"),
                duration_hint=project.duration_seconds,
            )
        self.player.set_waveform(project.audio_cache_path)
        self._refresh_project_labels()
        self._refresh_recent_projects()
        self._refresh_model_status()
        self._update_actions()
        if result.text.strip():
            msg = f"Transcription complete in {result.elapsed_seconds:.1f}s"
            if result.peak_vram_allocated_bytes:
                msg += f" · peak VRAM {result.peak_vram_allocated_bytes / 1e9:.2f} GB ({result.device}, {result.dtype})"
            self.progress_widget.finish(msg)
            self.statusBar().showMessage("Transcription complete — transcript saved", 6000)
        else:
            self.progress_widget.finish(
                f"No speech recognized ({result.elapsed_seconds:.1f}s). The recording may be silent or unintelligible."
            )
            self.statusBar().showMessage("Transcription finished with an empty result", 6000)

    def _show_live_text(self, text: str) -> None:
        if self._worker_kind not in ("transcribe", "batch", "range"):
            return
        self.live_preview.setPlainText(text)
        scrollbar = self.live_preview.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    # ------------------------------------------------------------- editing/save
    def _on_edit_committed(self, text: str) -> None:
        if self.current_project is None:
            return
        try:
            updated = self.project_service.update_edited_transcript(self.current_project.project_id, text)
        except Exception as exc:
            logger.error("Autosave failed: %s", exc)
            self.progress_widget.set_error(f"Autosave failed: {exc}", retry=False)
            return
        if updated is not None:
            self.current_project = updated
            self._refresh_project_labels()
            self._refresh_recent_projects()
            self.statusBar().showMessage("Edited transcript autosaved", 2500)

    def _on_segment_edited(self, segment_id: int, text: str) -> None:
        if self.current_project is None:
            return
        try:
            updated = self.project_service.update_segment_text(
                self.current_project.project_id, segment_id, text
            )
        except Exception as exc:
            logger.error("Segment autosave failed: %s", exc)
            self.progress_widget.set_error(f"Autosave failed: {exc}", retry=False)
            return
        if updated is not None:
            self.current_project = updated
            self._refresh_project_labels()
            self._refresh_recent_projects()
            self.statusBar().showMessage("Segment edit autosaved", 2500)

    def _on_timestamp_clicked(self, seconds: float) -> None:
        if self.player.is_loaded:
            self.player.seek(seconds)
            self.statusBar().showMessage(f"Seek to {format_duration(seconds)}", 2000)

    def _on_copy_transcript(self) -> None:
        if self.current_project is None:
            return
        self.editor.flush_pending()
        text = self.editor.current_text()
        if not text.strip():
            return
        QApplication.clipboard().setText(text)
        self.statusBar().showMessage("Transcript copied to clipboard", 3000)

    def _on_save_project(self) -> None:
        if self.current_project is None:
            self.statusBar().showMessage("Nothing to save yet.", 3000)
            return
        self.editor.flush_pending()
        try:
            self.current_project = self.project_service.save(self.current_project)
        except Exception as exc:
            logger.error("Saving project failed: %s", exc)
            QMessageBox.warning(self, "Save failed", f"Could not save the project:\n{exc}")
            return
        self._refresh_project_labels()
        self._refresh_recent_projects()
        self.statusBar().showMessage("Project saved", 3000)

    # -------------------------------------------------------------- projects UI
    def _on_recent_activated(self, item: QListWidgetItem) -> None:
        pid = item.data(Qt.ItemDataRole.UserRole)
        if pid:
            self.open_project(str(pid))

    def _on_open_selected_recent(self) -> None:
        item = self.recent_list.currentItem()
        if item is not None:
            self._on_recent_activated(item)

    def open_project(self, project_id: str) -> None:
        if self._busy:
            self.statusBar().showMessage("Please wait for the current task to finish.", 4000)
            return
        self.editor.flush_pending()
        project = self.project_service.get(project_id)
        if project is None:
            QMessageBox.warning(self, "Project not found", "This saved project no longer exists.")
            self._refresh_recent_projects()
            return
        self.current_project = project
        self._media_info = None
        self._source_has_audio = True
        self.editor.set_transcript(project.transcript)
        if project.source_exists:
            self.player.load(
                project.source_path,
                is_video=(project.media_type == "video"),
                duration_hint=project.duration_seconds,
            )
            self.player.set_waveform(project.audio_cache_path or project.source_path)
            self.progress_widget.set_idle(f"Opened saved project for {project.source_filename or Path(project.source_path).name}.")
        else:
            self.player.unload(f"Source media missing: {project.source_path}")
            self.progress_widget.set_idle(
                "Opened saved project. Source media is missing — transcript preserved; "
                "playback and re-transcription are unavailable until the file is restored."
            )
        self._refresh_project_labels()
        self._refresh_recent_projects()
        self._refresh_model_status()
        self._update_actions()

    def _on_delete_recent(self) -> None:
        if self._busy:
            return
        item = self.recent_list.currentItem()
        if item is None:
            QMessageBox.information(
                self, "Delete project", "Select a saved project in Recent Projects first."
            )
            return
        pid = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not pid:
            return
        project = self.project_service.get(pid)
        name = (
            (project.source_filename if project else "") or Path(project.source_path).name if project else pid
        )
        answer = QMessageBox.question(
            self,
            "Delete saved project?",
            f"Delete the saved project for '{name}'?\n\n"
            "This permanently removes the project record, its transcript and its cached extracted "
            "audio. The original media file is NOT touched.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        deleted = self.project_service.delete_project(pid, delete_cache=True)
        if self.current_project is not None and self.current_project.project_id == pid:
            self.current_project = None
            self._media_info = None
            self.editor.set_transcript(None)
            self.player.unload("No media loaded")
            self.progress_widget.set_idle("Project deleted.")
        self._refresh_project_labels()
        self._refresh_recent_projects()
        self._update_actions()
        if deleted:
            self.statusBar().showMessage("Saved project deleted (original media untouched)", 4000)

    # ----------------------------------------------------------------- export
    def _on_export(self) -> None:
        project = self.current_project
        if project is None or not project.is_transcribed:
            QMessageBox.information(self, "Export transcript", "Transcribe or open a saved transcript first.")
            return
        self.editor.flush_pending()
        project = self.current_project
        if project is None or not project.final_text.strip():
            QMessageBox.information(self, "Nothing to export", "The transcript is empty.")
            return
        dialog = ExportDialog(project, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        path = dialog.export_path()
        exporters = {".txt": export_txt, ".md": export_markdown, ".json": export_json,
                     ".srt": export_srt, ".vtt": export_vtt}
        try:
            exporters[path.suffix.lower()](project, path)
        except (ExportError, TimestampUnavailableError, OSError) as exc:
            QMessageBox.warning(self, "Export failed", f"Could not export the transcript:\n{exc}")
            return
        self.statusBar().showMessage(f"Exported transcript to {path}", 6000)
        QMessageBox.information(self, "Export complete", f"Transcript exported to:\n{path}")

    # --------------------------------------------------------------- settings
    def _cache_stats(self) -> tuple[int, int]:
        count = 0
        total = 0
        cache_root = self.paths.cache_dir
        if cache_root.exists():
            for f in cache_root.rglob("*"):
                if f.is_file():
                    try:
                        total += f.stat().st_size
                        count += 1
                    except OSError:
                        pass
        return count, total

    def _clear_cache_from_dialog(self) -> str:
        if self._busy:
            return "A background task is running. Wait for it to finish before clearing the cache."
        removed, freed = self.project_service.clear_audio_cache()
        return (
            f"Removed {removed} cached file(s), freeing {format_size(freed)}. "
            "Saved transcripts and original media were not modified."
        )

    def _on_models(self, first_run: bool = False) -> None:
        if self._busy:
            return
        dialog = ModelManager(self.settings, self.paths, self, first_run=first_run)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result_settings:
            self.settings_service.save(dialog.result_settings)
            self.settings = dialog.result_settings
            self._sync_engine_settings()
            self.statusBar().showMessage('Model settings saved', 4000)

    def _on_settings(self) -> None:
        if self._busy:
            self.statusBar().showMessage("Wait for the current task to finish before changing settings.", 4000)
            return
        count, total = self._cache_stats()
        cache_info = f"Cached extracted audio: {format_size(total)} in {count} file(s)."
        dialog = SettingsDialog(
            self.settings,
            self,
            clear_cache_callback=self._clear_cache_from_dialog,
            cache_info=cache_info,
            paths=self.paths,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        new_settings = dialog.get_settings()
        old_key = self.settings.load_key()
        self.settings_service.save(new_settings)
        self.settings = new_settings
        logging.getLogger().setLevel(logging.DEBUG if new_settings.diagnostics_logging else logging.INFO)
        logger.info("Settings updated (model=%s device=%s dtype=%s)", new_settings.model_id, new_settings.device, new_settings.dtype)
        if new_settings.load_key() != old_key:
            self._sync_engine_settings()
            self._refresh_model_status()
            self.statusBar().showMessage("Settings saved. The model will reload on the next transcription.", 5000)
        else:
            self.statusBar().showMessage("Settings saved", 3000)

    # ------------------------------------------------------------ drag & drop
    def dragEnterEvent(self, event) -> None:  # type: ignore[override]
        mime = event.mimeData()
        if mime.hasUrls() and any(u.isLocalFile() for u in mime.urls()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:  # type: ignore[override]
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        chosen = first_supported_path(paths)
        if chosen:
            event.acceptProposedAction()
            self.open_media_path(chosen)
        else:
            event.ignore()
            if paths:
                QMessageBox.warning(
                    self,
                    "Unsupported file",
                    "Drop an audio file (WAV, MP3, M4A, FLAC, OGG, AAC) or a video file "
                    "(MP4, MKV, MOV, AVI, WebM).",
                )

    # ------------------------------------------------------------------ close
    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self._busy:
            QMessageBox.information(
                self,
                "Task in progress",
                "A background task is still running. Please wait for it to finish before closing.",
            )
            event.ignore()
            return
        try:
            self.editor.flush_pending()
        except Exception:
            logger.warning("Final transcript flush failed", exc_info=True)
        try:
            self.player.stop()
        except Exception:
            pass
        try:
            self.engine.unload()
        except Exception:
            pass
        try:
            self.db.close()
        except Exception:
            pass
        event.accept()
