import json

from PySide6.QtCore import Qt, QPoint
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.models.project import Project
from app.models.transcript import Transcript, TranscriptSegment
from app.services.export_service import export_json, export_markdown, export_txt
from app.ui.waveform import WaveformSlider
from app.ui.export_dialog import ExportDialog


def test_exports_include_edited_text_and_real_ranges(tmp_path):
    project = Project.create(tmp_path / 'audio.mp3')
    project.transcript = Transcript(raw_transcript='original', edited_transcript='مرحبا Bonjour', segments=[
        TranscriptSegment(1, 'مرحبا Bonjour', raw_text='original', start_seconds=1.25, end_seconds=4.5)
    ])
    export_json(project, tmp_path / 'out.json')
    export_markdown(project, tmp_path / 'out.md')
    export_txt(project, tmp_path / 'out.txt')
    data = json.loads((tmp_path / 'out.json').read_text(encoding='utf8'))
    assert data['segments'][0]['start_seconds'] == 1.25
    assert data['segments'][0]['end_seconds'] == 4.5
    assert 'مرحبا Bonjour' in (tmp_path / 'out.md').read_text(encoding='utf8')
    assert (tmp_path / 'out.txt').read_text(encoding='utf8').strip() == 'مرحبا Bonjour'


def test_waveform_click_seeks_and_scrub_does_not_select():
    app = QApplication.instance() or QApplication([])
    slider = WaveformSlider()
    slider.setRange(0, 60000)
    slider.resize(600, 40)
    slider.show()
    app.processEvents()
    clicks = []
    slider.waveformClicked.connect(clicks.append)
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=QPoint(100, 20))
    QTest.mouseMove(slider, QPoint(400, 20))
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=QPoint(400, 20))
    assert slider.value() == 40000
    assert clicks == [40000]
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=QPoint(200, 20))
    assert clicks[-1] == 20000
    slider.close()


def test_export_dialog_format_updates_destination(tmp_path):
    app = QApplication.instance() or QApplication([])
    project = Project.create(tmp_path / 'recording.mp3')
    project.transcript = Transcript(raw_transcript='hello', segments=[
        TranscriptSegment(1, 'hello', start_seconds=0, end_seconds=3)
    ])
    dialog = ExportDialog(project)
    assert dialog.format.count() == 5
    dialog.destination.setText(str(tmp_path / 'custom.txt'))
    dialog.format.setCurrentIndex(2)
    assert dialog.export_path() == tmp_path / 'custom.json'
    dialog.accept()
    assert dialog.result() == dialog.DialogCode.Accepted
    dialog.close()
