"""Editable transcript view with autosave debounce and optional timed segments."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QActionGroup, QFont, QKeySequence, QTextCharFormat, QColor, QBrush, QTextDocument, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QLineEdit,
    QPushButton,
    QMenu,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.engine.audio_preprocess import format_duration
from app.models.transcript import Transcript
from app.ui.theme import icon
from app.ui.mixed_text_delegate import MixedTextDelegate, configure_text_direction

AUTOSAVE_DEBOUNCE_MS = 700


class TranscriptEditor(QWidget):
    """Shows the transcript; distinguishes ASR output from user-edited text.

    Untimed transcripts (the MVP path for MoulSot v0.3) use a plain editable
    text area. If a transcript has validated segment timestamps, a segment
    table is shown instead with a timestamp column and editable text column.
    """

    editCommitted = Signal(str)
    segmentEdited = Signal(int, str)
    timestampClicked = Signal(float)
    copyRequested = Signal()
    retranscribeRequested = Signal(int, float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._transcript: Transcript | None = None
        self._suppress = False
        self._plain_dirty = False
        self._active_row = -1

        self.badge = QLabel("No transcript")
        self.badge.setObjectName("transcriptBadge")
        self.badge.setWordWrap(True)

        self.copy_button = QPushButton("Copy Transcript")
        self.copy_button.setToolTip("Copy the current transcript to the clipboard")
        self.copy_button.clicked.connect(self.copyRequested.emit)
        self.view_button = QPushButton("View  ▾")
        self.view_button.setObjectName("transcriptViewButton")
        self.view_button.setAccessibleName("View")
        self.view_menu = QMenu(self.view_button)
        self.view_group = QActionGroup(self.view_menu)
        self.view_group.setExclusive(True)
        for label, mode in (("Plain text · Arabic order", "plain"), ("Arabic order with arrows", "arabic"),
                            ("Numbered segments", "numbered")):
            action = self.view_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(mode == "plain")
            self.view_group.addAction(action)
            action.triggered.connect(lambda checked=False, m=mode: self._set_view_mode(m))
        self.view_button.setMenu(self.view_menu)
        self.view_button.setToolTip("Choose how mixed-language ranges are displayed")
        self.undo_button = QPushButton("Undo")
        self.undo_button.setToolTip("Undo (Ctrl+Z)")
        self.undo_button.clicked.connect(self.undo)
        self.redo_button = QPushButton("Redo")
        self.redo_button.setToolTip("Redo (Ctrl+Y)")
        self.redo_button.clicked.connect(self.redo)
        self.find_button = QPushButton("Find")
        self.find_button.setIcon(icon("search"))
        self.find_button.clicked.connect(self._toggle_find)
        self.range_button = QPushButton("Retranscribe range")
        self.range_button.setToolTip("Run the selected model on the selected audio range")
        self.range_button.setEnabled(False)
        self.range_button.clicked.connect(self._request_range)
        self.find_shortcut = QShortcut(QKeySequence("Ctrl+F"), self)
        self.find_shortcut.activated.connect(self._toggle_find)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(self.badge, 1)
        header.addWidget(self.undo_button)
        header.addWidget(self.redo_button)
        header.addWidget(self.find_button)
        header.addWidget(self.range_button)
        header.addWidget(self.copy_button)
        header.addWidget(self.view_button)

        # Untimed editor -----------------------------------------------------
        self.text_edit = QPlainTextEdit()
        configure_text_direction(self.text_edit)
        self.text_edit.setObjectName("transcriptText")
        self.text_edit.setPlaceholderText(
            "Transcribe a recording to see the ASR transcript here, or open a saved project.\n\n"
            "You can edit the transcript; changes are autosaved separately from the original ASR output."
        )
        self.text_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.text_edit.setTabChangesFocus(True)
        font = QFont("Segoe UI", 12)
        font.setStyleHint(QFont.StyleHint.SansSerif)
        self.text_edit.setFont(font)
        self.text_edit.textChanged.connect(self._on_text_changed)

        # Timed editor -------------------------------------------------------
        self.table = QTableWidget(0, 2)
        self.text_delegate = MixedTextDelegate(self.table)
        self.table.setItemDelegateForColumn(1, self.text_delegate)
        self.table.setHorizontalHeaderLabels(["Audio range", "Transcript"])
        self.table.horizontalHeaderItem(1).setToolTip(
            "Arabic reading order is shown by default. Use View for arrows or numbered segments. "
            "Double-click to edit the original text."
        )
        self.table.horizontalHeaderItem(0).setToolTip(
            "Click a range to seek. New transcripts use the input chunk boundaries, up to 30 seconds."
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 150)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectItems)
        self.table.setWordWrap(True)
        self.table.cellClicked.connect(self._on_table_clicked)
        self.table.itemChanged.connect(self._on_table_item_changed)
        self.table.itemSelectionChanged.connect(self._update_range_button)
        self._row_resize_timer = QTimer(self)
        self._row_resize_timer.setSingleShot(True)
        self._row_resize_timer.setInterval(100)
        self._row_resize_timer.timeout.connect(self.table.resizeRowsToContents)
        self.table.horizontalHeader().sectionResized.connect(
            lambda column, _old, _new: self._row_resize_timer.start() if column == 1 else None
        )

        self.stack = QStackedWidget()
        self.stack.addWidget(self.text_edit)
        self.stack.addWidget(self.table)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 4)
        layout.setSpacing(6)
        layout.addLayout(header)
        self.find_bar = QWidget()
        find_row = QHBoxLayout(self.find_bar)
        find_row.setContentsMargins(0, 0, 0, 0)
        self.find_edit = QLineEdit()
        self.find_edit.setPlaceholderText("Find in transcript")
        self.find_edit.returnPressed.connect(lambda: self._find(False))
        find_row.addWidget(self.find_edit, 1)
        for label, callback in (("Previous", lambda: self._find(True)), ("Next", lambda: self._find(False)),
                                ("Close", lambda: self.find_bar.hide())):
            button = QPushButton(label)
            button.clicked.connect(callback)
            find_row.addWidget(button)
        layout.addWidget(self.find_bar)
        self.find_bar.hide()
        layout.addWidget(self.stack, 1)

        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(AUTOSAVE_DEBOUNCE_MS)
        self._autosave_timer.timeout.connect(self._commit_plain_text)

        self._set_controls_enabled(False)

    def _toggle_find(self) -> None:
        if not self.has_transcript():
            return
        self.find_bar.show()
        self.find_edit.setFocus()
        self.find_edit.selectAll()

    def _find(self, backwards: bool) -> None:
        query = self.find_edit.text()
        if not query:
            return
        if self.stack.currentIndex() == 1:
            matches = self.table.findItems(query, Qt.MatchFlag.MatchContains)
            if matches:
                rows = sorted(item.row() for item in matches)
                current = self.table.currentRow()
                candidates = [row for row in rows if row < current] if backwards else [
                    row for row in rows if row > current
                ]
                row = (candidates[-1] if backwards else candidates[0]) if candidates else (
                    rows[-1] if backwards else rows[0]
                )
                self.table.setCurrentCell(row, 1)
            return
        flags = QTextDocument.FindFlag.FindBackward if backwards else QTextDocument.FindFlag(0)
        if not self.text_edit.find(query, flags):
            cursor = self.text_edit.textCursor()
            cursor.movePosition(cursor.MoveOperation.End if backwards else cursor.MoveOperation.Start)
            self.text_edit.setTextCursor(cursor)
            self.text_edit.find(query, flags)

    # ------------------------------------------------------------------ state
    def _set_controls_enabled(self, has_transcript: bool) -> None:
        self.text_edit.setReadOnly(not has_transcript)
        self.copy_button.setEnabled(has_transcript)
        self.find_button.setEnabled(has_transcript)
        self.undo_button.setEnabled(has_transcript)
        self.redo_button.setEnabled(has_transcript)

    def _update_badge(self) -> None:
        t = self._transcript
        if t is None or not (t.raw_transcript or t.segments):
            self.badge.setText("No transcript")
            return
        if t.is_edited:
            self.badge.setText("Edited transcript — autosaved (original ASR output preserved)")
        else:
            self.badge.setText("Original ASR output — edit freely; changes are autosaved")

    def _source_text(self, transcript: Transcript) -> str:
        if transcript.has_valid_timestamps:
            return "\n".join(
                s.text if s.text else (s.raw_text or "") for s in transcript.timed_segments
            )
        if transcript.segments:
            return "\n".join(s.text for s in transcript.segments)
        return transcript.raw_transcript

    # -------------------------------------------------------------------- load
    def set_transcript(self, transcript: Transcript | None) -> None:
        self.flush_pending()
        self._suppress = True
        self._active_row = -1
        try:
            self._transcript = transcript
            if transcript is None or not (transcript.raw_transcript or transcript.segments):
                self.stack.setCurrentIndex(0)
                self.text_edit.clear()
                self.table.setRowCount(0)
                self.badge.setText("No transcript")
                self._set_controls_enabled(False)
                return
            if transcript.has_valid_timestamps:
                self._populate_table(transcript)
                self.stack.setCurrentIndex(1)
                self.text_edit.blockSignals(True)
                self.text_edit.setPlainText(self._source_text(transcript))
                self.text_edit.blockSignals(False)
            else:
                self.table.setRowCount(0)
                self.stack.setCurrentIndex(0)
                self.text_edit.setPlainText(self._source_text(transcript))
                self.text_edit.document().setModified(False)
            self._set_controls_enabled(True)
            self._update_badge()
            self._plain_dirty = False
        finally:
            self._suppress = False
            self._update_range_button()

    def _set_view_mode(self, mode: str) -> None:
        self.text_delegate.set_mode(mode)
        self.table.resizeRowsToContents()
        self.table.viewport().update()

    def _update_range_button(self) -> None:
        self.range_button.setEnabled(self.stack.currentIndex() == 1 and self.table.currentRow() >= 0)

    def highlight_position(self, seconds: float) -> None:
        """Follow playback without changing the user's selected editing cell."""
        if self.stack.currentIndex() != 1 or self._transcript is None:
            return
        segments = self._transcript.timed_segments
        row = next((i for i, s in enumerate(segments)
                    if s.start_seconds <= seconds < s.end_seconds), -1)
        if row == self._active_row:
            return
        self.table.blockSignals(True)
        try:
            if 0 <= self._active_row < self.table.rowCount():
                for col in range(2):
                    self.table.item(self._active_row, col).setBackground(QBrush())
            if row >= 0:
                for col in range(2):
                    self.table.item(row, col).setBackground(QBrush(QColor("#24534f")))
                self.table.scrollToItem(self.table.item(row, 0))
            self._active_row = row
        finally:
            self.table.blockSignals(False)

    def _request_range(self) -> None:
        item = self.table.item(self.table.currentRow(), 1)
        if item is None or self._transcript is None:
            return
        segment_id = item.data(Qt.ItemDataRole.UserRole)
        for segment in self._transcript.segments:
            if segment.id == segment_id and segment.has_timestamps:
                self.retranscribeRequested.emit(segment.id, segment.start_seconds, segment.end_seconds)
                return

    def _populate_table(self, transcript: Transcript) -> None:
        segments = transcript.timed_segments
        self.table.setRowCount(len(segments))
        for row, seg in enumerate(segments):
            assert seg.start_seconds is not None and seg.end_seconds is not None
            time_item = QTableWidgetItem(
                f"{format_duration(seg.start_seconds)} – {format_duration(seg.end_seconds)}"
            )
            time_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            time_item.setData(Qt.ItemDataRole.UserRole, float(seg.start_seconds))
            time_item.setToolTip("Click to seek to this segment")
            time_item.setForeground(QColor("#2563eb"))
            font = time_item.font()
            font.setUnderline(True)
            time_item.setFont(font)
            text_item = QTableWidgetItem(seg.text)
            text_item.setData(Qt.ItemDataRole.UserRole, seg.id)
            self.table.setItem(row, 0, time_item)
            self.table.setItem(row, 1, text_item)
        self.table.resizeRowsToContents()

    # ----------------------------------------------------------------- editing
    def _on_text_changed(self) -> None:
        if self._suppress or self._transcript is None:
            return
        self._plain_dirty = True
        self._autosave_timer.start()

    def _commit_plain_text(self) -> None:
        if self._transcript is None:
            return
        if not self._plain_dirty:
            return
        self._plain_dirty = False
        text = self.text_edit.toPlainText()
        self._transcript.edited_transcript = (
            None if text == self._transcript.raw_transcript else text
        )
        self._update_badge()
        self.editCommitted.emit(text)

    def flush_pending(self) -> None:
        """Immediately commit any debounced edit (called on save/close/open)."""
        if self._autosave_timer.isActive():
            self._autosave_timer.stop()
        if self._plain_dirty:
            self._commit_plain_text()

    def _on_table_clicked(self, row: int, column: int) -> None:
        if column != 0:
            return
        item = self.table.item(row, 0)
        if item is None:
            return
        seconds = item.data(Qt.ItemDataRole.UserRole)
        if seconds is not None:
            self.timestampClicked.emit(float(seconds))

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._suppress or self._transcript is None:
            return
        if item.column() != 1:
            return
        segment_id = item.data(Qt.ItemDataRole.UserRole)
        if segment_id is None:
            return
        text = item.text()
        for seg in self._transcript.segments:
            if seg.id == int(segment_id):
                seg.set_text(text)
                break
        joined = "\n".join(s.text for s in self._transcript.segments).strip("\n")
        self._transcript.edited_transcript = None if joined == self._transcript.raw_transcript else joined
        self.table.resizeRowToContents(item.row())
        self._update_badge()
        self.segmentEdited.emit(int(segment_id), text)

    # ----------------------------------------------------------------- actions
    def undo(self) -> None:
        if self.stack.currentIndex() == 0:
            self.text_edit.undo()

    def redo(self) -> None:
        if self.stack.currentIndex() == 0:
            self.text_edit.redo()

    def current_text(self) -> str:
        if self.stack.currentIndex() == 0:
            return self.text_edit.toPlainText()
        rows = []
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 1)
            rows.append(item.text() if item else "")
        return "\n".join(rows)

    def has_transcript(self) -> bool:
        return self._transcript is not None and (
            bool(self._transcript.raw_transcript) or bool(self._transcript.segments)
        )

    def select_all(self) -> None:
        if self.stack.currentIndex() == 0:
            self.text_edit.selectAll()
