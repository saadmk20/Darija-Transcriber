"""fihrIA-ASR 1.7B Q4_K_M support through llama.cpp."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import replace
from pathlib import Path

from app.engine.asr_interface import ModelLoadError
from app.engine.llamacpp_engine import LlamaCppEngine, LlamaCppPaths, _search_roots

FIHRIA_REPO = "fihriaLab/fihrIA-ASR-1.7B-GGUF"
FIHRIA_REVISION = "954aa95cfc17651e02970357950528c01bfc7fb6"
FIHRIA_MODEL_ID = "fihriaLab/fihrIA-ASR-1.7B"
FIHRIA_MODEL = "fihria-asr-1.7b-Q4_K_M.gguf"
FIHRIA_PROJECTOR = "mmproj-fihria-asr-1.7b-BF16.gguf"
FIHRIA_MODEL_SHA256 = "f7cd488acee8dc3379bf51dedae0e698a7388b44d94e3b327ed22fd839b3850e"
FIHRIA_PROJECTOR_SHA256 = "63be5803069b43c290e03b78833e81c2343c75cde5969c6370b826a3341fd65a"


def find_fihria_files(directory: str = "", *, data_dir: Path | None = None) -> tuple[Path, Path] | None:
    """Find only the matching 1.7B pair, keeping other projectors separate."""
    explicit = directory.strip() or os.environ.get("DARIJA_FIHRIA_DIR", "").strip()
    candidates = [Path(explicit).expanduser()] if explicit else [
        root / "models" / "fihria-1.7b" for root in _search_roots(data_dir)
    ]
    for root in candidates:
        model, projector = root / FIHRIA_MODEL, root / FIHRIA_PROJECTOR
        if all(p.is_file() and p.stat().st_size > 0 for p in (model, projector)):
            return model, projector
    return None


class FihriaEngine(LlamaCppEngine):
    def _find_model(self) -> tuple[Path, Path] | None:
        if self.settings.model_preset:
            from app.services.model_catalog import CATALOG
            preset = CATALOG[self.settings.model_preset]
            folder = Path(self.settings.fihria_dir)
            pair = folder / preset.model.name, folder / preset.projector.name
            return pair if all(p.is_file() for p in pair) else None
        return find_fihria_files(self.settings.fihria_dir, data_dir=self._data_dir)

    def _missing_model_message(self) -> str:
        return (
            f"fihrIA weights were not found. Download {FIHRIA_MODEL} and {FIHRIA_PROJECTOR} "
            "with scripts\\download_fihria.py, or select their folder in Settings."
        )

    def _model_revision(self) -> str:
        if self.settings.model_preset:
            from app.services.model_catalog import CATALOG
            return CATALOG[self.settings.model_preset].revision
        return FIHRIA_REVISION

    def _verify_pair(self, pair: tuple[Path, Path]) -> None:
        expected_hashes = (FIHRIA_MODEL_SHA256, FIHRIA_PROJECTOR_SHA256)
        if self.settings.model_preset:
            from app.services.model_catalog import CATALOG
            preset = CATALOG[self.settings.model_preset]
            expected_hashes = (preset.model.sha256, preset.projector.sha256)
        for path, expected in zip(pair, expected_hashes):
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected:
                message = f"fihrIA checksum mismatch for {path.name}. Download the pinned model again."
                self._set_error(message)
                raise ModelLoadError(message)

    def load(self, progress=None) -> None:
        if self.is_loaded:
            return
        pair = self._find_model()
        if pair:
            if progress:
                progress("Verifying fihrIA model files…", None)
            self._verify_pair(pair)
        super().load(progress)

    def _generation_limit(self, duration: float) -> int:
        return 512

    def _context_size(self, duration: float) -> int:
        return 8192

    def _check_runtime(self) -> tuple[str | None, str | None]:
        version, error = super()._check_runtime()
        if error:
            return version, error
        build = re.search(r"build\s+(\d+)", version or "")
        if not build or int(build.group(1)) < 9199:
            return version, "fihrIA requires llama.cpp build 9199 or newer. Update the llama.cpp runtime."
        return version, None

    def _build_command(
        self, paths: LlamaCppPaths, audio_path: str, duration_seconds: float,
        gpu_layers: int, max_new_tokens: int,
    ) -> list[str]:
        command = super()._build_command(paths, audio_path, duration_seconds, gpu_layers, max_new_tokens)
        command[command.index("-p") + 1] = " "
        command.append("--jinja")
        return command

    def transcribe(self, audio_path, language=None, progress=None):
        result = super().transcribe(audio_path, language=language, progress=progress)
        raw = dict(result.raw_output)
        if self.settings.model_preset:
            from app.services.model_catalog import CATALOG
            preset = CATALOG[self.settings.model_preset]
            raw['engine'] = preset.name + ' / llama.cpp'
            raw['gguf'] = dict(repo=preset.repo, revision=preset.revision, model_file=preset.model.name,
                               mmproj_file=preset.projector.name, model_sha256=preset.model.sha256,
                               mmproj_sha256=preset.projector.sha256)
            return replace(result, model_id=preset.repo, model_revision=preset.revision, raw_output=raw)
        raw["engine"] = "fihrIA-ASR 1.7B / llama.cpp"
        raw["gguf"] = {
            "repo": FIHRIA_REPO, "revision": FIHRIA_REVISION,
            "model_file": FIHRIA_MODEL, "mmproj_file": FIHRIA_PROJECTOR,
            "model_sha256": FIHRIA_MODEL_SHA256, "mmproj_sha256": FIHRIA_PROJECTOR_SHA256,
        }
        return replace(result, model_id=FIHRIA_MODEL_ID, model_revision=FIHRIA_REVISION, raw_output=raw)
