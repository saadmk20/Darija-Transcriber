"""Regression coverage for mixed Arabic and Latin transcript ranges."""
from types import SimpleNamespace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QStyleOptionViewItem

from app.engine.llamacpp_engine import parse_mtmd_output, collapse_repetitions
from app.models.transcript import Transcript, TranscriptSegment
from app.services.chunk_transcription import transcribe_chunks
from app.engine.asr_interface import ASRResult
from app.ui.mixed_text_delegate import paragraph_direction, reading_runs
from app.ui.transcript_editor import TranscriptEditor
from tests.test_long_transcription import make_wav


MIXED = "واش هاد projet ديال 2025، ولا le budget ديال الشركة؟\nLe contrat signé مع الفريق 42."


def test_reading_runs_preserve_source_order_and_characters():
    text = "السلام عليكم، أنا سميتي سعد. en fait j'ai 22 ans."
    runs = reading_runs(text)
    assert ''.join(part for part, _ in runs) == text
    assert [direction for _, direction in runs] == [
        Qt.LayoutDirection.RightToLeft, Qt.LayoutDirection.LeftToRight
    ]
    assert len(reading_runs("Bonjour à tous")) == 1


def test_numbered_segments_render_without_changing_text():
    app = QApplication.instance() or QApplication([])
    editor = TranscriptEditor()
    editor.set_transcript(Transcript(raw_transcript=MIXED, segments=[
        TranscriptSegment(1, MIXED, start_seconds=0, end_seconds=30)
    ]))
    editor.resize(900, 400)
    editor.show()
    app.processEvents()
    editor.grab()
    assert editor.text_delegate.mode == "plain"
    editor.view_menu.actions()[2].trigger()
    assert editor.text_delegate.mode == "numbered"
    app.processEvents()
    editor.grab()
    editor.view_menu.actions()[1].trigger()
    assert editor.text_delegate.mode == "arabic"
    editor.view_menu.actions()[0].trigger()
    assert editor.text_delegate.mode == "plain"
    assert editor.table.item(0, 1).text() == MIXED
    editor.close()


def test_mixed_output_is_preserved_through_chunks(tmp_path):
    source = tmp_path / "mixed.wav"
    make_wav(source, 35)

    class Engine:
        partial_callback = None

        def transcribe(self, path, progress=None):
            text, language = parse_mtmd_output("language Arabic<asr_text>" + MIXED)
            return ASRResult(text=collapse_repetitions(text), language=language)

    result = transcribe_chunks(str(source), 35, Engine(), None, None)
    assert result.segments[0].text == MIXED
    assert result.segments[1].text == MIXED
    assert result.text == MIXED + "\n" + MIXED


def test_mixed_range_display_and_edit_preserve_logical_text():
    app = QApplication.instance() or QApplication([])
    editor = TranscriptEditor()
    editor.set_transcript(Transcript(raw_transcript=MIXED, segments=[
        TranscriptSegment(1, MIXED, start_seconds=0, end_seconds=30)
    ]))
    assert paragraph_direction(MIXED) == Qt.LayoutDirection.RightToLeft
    assert paragraph_direction("Le projet ديالنا") == Qt.LayoutDirection.LeftToRight
    index = editor.table.model().index(0, 1)
    option = QStyleOptionViewItem()
    editor.text_delegate.initStyleOption(option, index)
    assert option.direction == Qt.LayoutDirection.RightToLeft
    field = editor.text_delegate.createEditor(editor.table, option, index)
    editor.text_delegate.setEditorData(field, index)
    assert field.toPlainText() == MIXED
    editor.text_delegate.setModelData(field, editor.table.model(), index)
    assert editor.table.item(0, 1).text() == MIXED
    editor.close()
