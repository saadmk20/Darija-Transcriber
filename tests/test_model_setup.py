import hashlib
import io
from pathlib import Path
import threading

import pytest
from PySide6.QtWidgets import QApplication

from app.config import AppPaths
from app.engine.asr_interface import BACKEND_FIHRIA, BACKEND_LLAMACPP_Q8
from app.engine.fihria_engine import FihriaEngine
from app.services.model_catalog import CATALOG, Hardware, ModelFile, ModelPreset, recommend
from app.services.model_download import install_model, verify_file, DownloadPaused
from app.services.settings_service import AppSettings


def test_catalog_settings_and_recommendations(tmp_path):
    assert len(CATALOG) == 5
    small = Hardware('CPU', 4, 8 * 1024**3, 4 * 1024**3, '', 0, 20 * 1024**3)
    large = Hardware('CPU', 16, 32 * 1024**3, 20 * 1024**3, 'GPU', 8 * 1024**3, 20 * 1024**3)
    assert recommend(small) == 'fihria-06-q4'
    assert recommend(large) == 'fihria-17-q4'
    for key, preset in CATALOG.items():
        settings = AppSettings(model_preset=key, models_dir=str(tmp_path)).asr_settings()
        assert settings.backend == (BACKEND_FIHRIA if preset.family == 'fihria' else BACKEND_LLAMACPP_Q8)
        assert settings.model_revision == preset.revision
        folder = settings.fihria_dir if preset.family == 'fihria' else settings.gguf_dir
        assert Path(folder) == preset.folder(tmp_path)
        if preset.family == 'fihria':
            engine = FihriaEngine(settings)
            assert engine._model_revision() == preset.revision


def test_import_checks_hash_and_preserves_source(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    def spec(name, content):
        (source / name).write_bytes(content)
        return ModelFile(name, len(content), hashlib.sha256(content).hexdigest())
    model = spec('model.gguf', b'model')
    projector = spec('projector.gguf', b'projector')
    preset = ModelPreset('test', 'Test', 'fihria', 'repo', 'revision', model, projector, '')
    root = tmp_path / 'models'
    folder = install_model(preset, root, source=source)
    assert verify_file(folder / model.name, model)
    assert (source / model.name).read_bytes() == b'model'
    (source / model.name).write_bytes(b'wrong')
    (folder / model.name).unlink()
    with pytest.raises(ValueError, match='invalid'):
        install_model(preset, root, source=source)


def test_download_resumes_partial(tmp_path, monkeypatch):
    data = b'abcdef'
    spec = ModelFile('model.gguf', len(data), hashlib.sha256(data).hexdigest())
    preset = ModelPreset('test', 'Test', 'fihria', 'repo', 'revision', spec, spec, '')
    folder = preset.folder(tmp_path)
    folder.mkdir()
    (folder / 'model.gguf.part').write_bytes(b'abc')
    requests = []
    class Response(io.BytesIO):
        status = 206
        headers = {'Content-Range': 'bytes 3-5/6'}
    def open_request(request, **kwargs):
        requests.append(request.get_header('Range'))
        return Response(b'def')
    monkeypatch.setattr('urllib.request.urlopen', open_request)
    install_model(preset, tmp_path)
    assert requests == ['bytes=3-']
    assert (folder / spec.name).read_bytes() == data


def test_model_manager_selects_installed_preset(tmp_path, monkeypatch):
    from app.ui.model_manager import ModelManager
    app = QApplication.instance() or QApplication([])
    hw = Hardware('CPU', 8, 16 * 1024**3, 12 * 1024**3, '', 0, 20 * 1024**3)
    monkeypatch.setattr('app.ui.model_manager.scan_hardware', lambda _: hw)
    monkeypatch.setattr('app.ui.model_manager.installed', lambda *_: True)
    dialog = ModelManager(AppSettings(), AppPaths.from_data_dir(tmp_path), first_run=True)
    assert dialog._preset().key == 'fihria-17-q4'
    dialog._use()
    assert dialog.result_settings.model_preset == 'fihria-17-q4'
    assert dialog.result_settings.setup_completed
