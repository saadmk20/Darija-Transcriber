"""MoulSot v0.3 ASR engine (Qwen3-ASR compatible inference package).

Verified against:
- Model card: https://huggingface.co/atlasia/moulsot.v0.3
  (base model Qwen/Qwen3-ASR-1.7B, ``qwen3_asr`` architecture, Apache-2.0)
- Installed package: ``qwen-asr==0.0.6`` (``qwen_asr.Qwen3ASRModel``)
  - ``Qwen3ASRModel.from_pretrained(path_or_id, dtype=..., device_map=...,
    max_inference_batch_size=..., max_new_tokens=...)``
  - ``model.transcribe(audio=..., language="Arabic") -> List[ASRTranscription]``
    with fields ``.language``, ``.text``, ``.time_stamps`` (``None`` unless a
    forced aligner was configured; the Qwen3 forced aligner does not list
    Arabic, so timestamps are not requested).

All package-specific calls are isolated in this module.
"""

from __future__ import annotations

import gc
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from app.config import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION
from app.engine.asr_interface import (
    ASREngine,
    ASROutOfMemoryError,
    ASRResult,
    ASRSettings,
    ModelLoadError,
    ProgressCallback,
    TranscriptionError,
    effective_max_new_tokens,
)
from app.engine.audio_preprocess import AudioFormatError, validate_asr_wav
from app.engine.segmentation import untimed_segment

logger = logging.getLogger(__name__)

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def _commit_from_snapshot_path(path: str | os.PathLike[str]) -> str | None:
    name = Path(path).name
    return name if _COMMIT_RE.match(name) else None


def find_cached_model_path(
    model_id: str = DEFAULT_MODEL_ID,
    revision: str | None = DEFAULT_MODEL_REVISION,
) -> str | None:
    """Return the local snapshot directory if the model is fully cached."""
    try:
        from huggingface_hub import snapshot_download
    except Exception:
        return None
    try:
        path = snapshot_download(
            model_id,
            revision=revision or None,
            local_files_only=True,
            allow_patterns=["*.json", "*.txt", "*.safetensors"],
        )
        return str(path)
    except Exception:
        return None


def _validate_local_model_dir(path: Path) -> None:
    if not path.is_dir():
        raise ModelLoadError(f"Local model directory does not exist: {path}")
    config = path / "config.json"
    if not config.is_file():
        raise ModelLoadError(
            f"Local model directory is missing config.json: {path}. Point Settings to a "
            "downloaded `atlasia/moulsot.v0.3` snapshot directory."
        )
    has_weights = any(path.glob("*.safetensors")) or any(path.glob("*.bin"))
    if not has_weights:
        raise ModelLoadError(
            f"Local model directory has no model weight files (*.safetensors): {path}"
        )


class MoulsotEngine(ASREngine):
    """MoulSot v0.3 engine backed by ``qwen_asr`` (Transformers backend)."""

    def __init__(self, settings: ASRSettings | None = None) -> None:
        self.settings = settings or ASRSettings(
            model_id=DEFAULT_MODEL_ID,
            model_revision=DEFAULT_MODEL_REVISION,
        )
        self._model: Any = None
        self._torch: Any = None
        self._status = "not_loaded"
        self._status_message = "Model not loaded"
        self._device: str = ""
        self._dtype: str = ""
        self._resolved_revision: str | None = None
        self._model_path: str = ""
        self._load_seconds: float | None = None

    # -------------------------------------------------------------- properties
    @property
    def status(self) -> str:
        return self._status

    @property
    def status_message(self) -> str:
        return self._status_message

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._status == "ready"

    @property
    def device(self) -> str:
        return self._device

    @property
    def dtype(self) -> str:
        return self._dtype

    @property
    def resolved_revision(self) -> str | None:
        return self._resolved_revision

    @property
    def model_path(self) -> str:
        return self._model_path

    @property
    def load_seconds(self) -> float | None:
        return self._load_seconds

    def _set_error(self, message: str) -> None:
        self._status = "error"
        self._status_message = message

    # -------------------------------------------------------------------- load
    def _resolve_torch_dtype(self, torch: Any, device: str) -> tuple[Any, str]:
        requested = (self.settings.dtype or "auto").lower()
        if requested == "auto":
            if device.startswith("cuda"):
                name = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
            else:
                name = "float32"
        else:
            name = requested
        mapping = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        if name not in mapping:
            raise ModelLoadError(
                f"Unsupported dtype '{requested}'. Use auto, bfloat16, float16 or float32."
            )
        return mapping[name], name

    def _resolve_device(self, torch: Any) -> str:
        requested = (self.settings.device or "auto").lower()
        cuda_ok = bool(torch.cuda.is_available())
        if requested == "auto":
            return "cuda:0" if cuda_ok else "cpu"
        if requested == "cuda":
            if not cuda_ok:
                raise ModelLoadError(
                    "CUDA was selected in Settings but is not available to PyTorch. "
                    "Install a CUDA-enabled PyTorch build (see docs/setup_windows.md) "
                    "or set the device to 'auto' to use the CPU fallback."
                )
            return "cuda:0"
        if requested == "cpu":
            return "cpu"
        raise ModelLoadError(f"Unsupported device '{requested}'. Use auto, cuda or cpu.")

    def _resolve_model_source(
        self, progress: ProgressCallback | None
    ) -> tuple[str, str | None]:
        """Return ``(local_snapshot_path, revision_label)``."""
        local_dir = (self.settings.local_model_dir or "").strip()
        if local_dir:
            path = Path(local_dir).expanduser().resolve()
            _validate_local_model_dir(path)
            return str(path), _commit_from_snapshot_path(path) or "local"

        try:
            from huggingface_hub import snapshot_download
        except Exception as exc:  # pragma: no cover - dependency is pinned
            raise ModelLoadError(f"huggingface_hub is not available: {exc}") from exc

        if progress:
            progress("Resolving MoulSot model files…", None)
        try:
            path = snapshot_download(
                self.settings.model_id,
                revision=self.settings.model_revision or None,
                local_files_only=self.settings.local_files_only,
                allow_patterns=["*.json", "*.txt", "*.safetensors"],
            )
        except Exception as exc:
            hint = (
                "Download it once with: python scripts/check_environment.py --download-model "
                "or configure a local model directory in Settings."
            )
            if self.settings.local_files_only:
                hint = (
                    "Offline mode is enabled (local_files_only) but the model is not cached. "
                    "Disable offline mode or set a local model directory in Settings."
                )
            raise ModelLoadError(
                f"Could not obtain MoulSot model '{self.settings.model_id}'"
                f"{f' (revision {self.settings.model_revision})' if self.settings.model_revision else ''}: "
                f"{exc}. {hint}"
            ) from exc
        revision = _commit_from_snapshot_path(path) or self.settings.model_revision
        return str(path), revision

    def load(self, progress: ProgressCallback | None = None) -> None:
        """Download (if needed) and load the MoulSot model. Safe to call repeatedly."""
        if self.is_loaded:
            return
        self._status = "loading"
        self._status_message = "Loading MoulSot v0.3…"
        started = time.perf_counter()
        try:
            import torch  # local import keeps unit tests fast
        except Exception as exc:
            msg = f"PyTorch is not installed or failed to import: {exc}"
            self._set_error(msg)
            raise ModelLoadError(msg) from exc
        self._torch = torch

        try:
            model_path, revision = self._resolve_model_source(progress)
        except ModelLoadError as exc:
            self._set_error(str(exc))
            raise
        self._resolved_revision = revision
        self._model_path = model_path

        try:
            device = self._resolve_device(torch)
            torch_dtype, dtype_name = self._resolve_torch_dtype(torch, device)
        except ModelLoadError as exc:
            self._set_error(str(exc))
            raise

        if progress:
            progress("Loading MoulSot v0.3 weights…", None)
        logger.info(
            "Loading MoulSot model_id=%s revision=%s path=%s device=%s dtype=%s",
            self.settings.model_id,
            revision,
            model_path,
            device,
            dtype_name,
        )
        try:
            from qwen_asr import Qwen3ASRModel

            model = Qwen3ASRModel.from_pretrained(
                model_path,
                dtype=torch_dtype,
                device_map=device,
                max_inference_batch_size=int(self.settings.max_inference_batch_size),
                max_new_tokens=int(self.settings.max_new_tokens),
            )
        except Exception as exc:
            msg = self._friendly_load_error(exc, device)
            self._set_error(msg)
            raise (exc if isinstance(exc, ModelLoadError) else ModelLoadError(msg)) from exc

        self._model = model
        self._device = device
        self._dtype = dtype_name
        self._load_seconds = time.perf_counter() - started
        self._status = "ready"
        self._status_message = f"Ready ({device}, {dtype_name})"
        logger.info("MoulSot model loaded in %.2fs on %s (%s)", self._load_seconds, device, dtype_name)
        if progress:
            progress("Model ready", 1.0)

    def _friendly_load_error(self, exc: Exception, device: str) -> str:
        text = str(exc)
        lowered = text.lower()
        if "out of memory" in lowered or isinstance(exc, MemoryError):
            return (
                "Out of memory while loading MoulSot v0.3. Close other GPU applications "
                "(browsers, games) and retry, or select the CPU device in Settings."
            )
        if "cuda" in lowered and ("not compiled" in lowered or "no kernel image" in lowered or "driver" in lowered):
            return (
                "PyTorch could not use the CUDA GPU. Verify your NVIDIA driver and that a "
                "CUDA 12.8 build of PyTorch is installed (docs/setup_windows.md). "
                f"Underlying error: {text}"
            )
        if "offline" in lowered or "local_files_only" in lowered or "connection" in lowered:
            return (
                "Could not load model files (network/offline issue). Download the model "
                "with scripts/check_environment.py --download-model or configure a local "
                f"model directory in Settings. Underlying error: {text}"
            )
        return f"Failed to load MoulSot v0.3 on {device}: {text}"

    # -------------------------------------------------------------- inference
    def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
        progress: ProgressCallback | None = None,
    ) -> ASRResult:
        if not self.is_loaded:
            self.load(progress)

        try:
            info = validate_asr_wav(audio_path)
        except AudioFormatError as exc:
            raise TranscriptionError(str(exc)) from exc

        # Bound generation by audio duration (see effective_max_new_tokens):
        # qwen-asr reads ``self.max_new_tokens`` on every transcribe() call.
        configured_max = int(self.settings.max_new_tokens)
        effective_max = effective_max_new_tokens(configured_max, info.duration_seconds)
        if effective_max != configured_max:
            logger.info(
                "Using max_new_tokens=%d for %.1fs audio (configured cap %d)",
                effective_max,
                info.duration_seconds,
                configured_max,
            )
        if hasattr(self._model, "max_new_tokens"):
            self._model.max_new_tokens = effective_max

        torch = self._torch
        forced_lang = language if language is not None else self.settings.language
        if forced_lang is not None and str(forced_lang).strip().lower() in ("", "auto", "none"):
            forced_lang = None

        if self._device.startswith("cuda"):
            try:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            except Exception:  # pragma: no cover
                pass

        if progress:
            progress("Transcribing audio…", None)
        started = time.perf_counter()
        try:
            outputs = self._model.transcribe(audio=audio_path, language=forced_lang)
        except Exception as exc:
            if self._is_oom(exc):
                self._cleanup_cuda()
                raise ASROutOfMemoryError(
                    "Out of memory during transcription. Close other GPU applications, "
                    "try a shorter file, or switch to CPU in Settings."
                ) from exc
            raise TranscriptionError(f"MoulSot transcription failed: {exc}") from exc
        elapsed = time.perf_counter() - started

        if not outputs:
            raise TranscriptionError("MoulSot returned no transcription result.")
        result = outputs[0]
        text = (getattr(result, "text", "") or "").strip()
        detected = (getattr(result, "language", "") or "").strip() or (forced_lang or "")

        segments = [untimed_segment(text, 1)] if text else []
        raw_output: dict[str, Any] = {
            "engine": "qwen_asr.Qwen3ASRModel",
            "result": {
                "language": getattr(result, "language", ""),
                "text": getattr(result, "text", ""),
                "time_stamps": getattr(result, "time_stamps", None),
            },
        }

        peak_alloc = peak_reserved = None
        if self._device.startswith("cuda"):
            try:
                torch.cuda.synchronize()
                peak_alloc = int(torch.cuda.max_memory_allocated())
                peak_reserved = int(torch.cuda.max_memory_reserved())
            except Exception:  # pragma: no cover
                pass

        logger.info(
            "Transcribed %s in %.2fs (chars=%d, lang=%s, max_new_tokens=%d, peak_vram_alloc=%.2fGB)",
            Path(audio_path).name,
            elapsed,
            len(text),
            detected,
            effective_max,
            (peak_alloc or 0) / 1e9,
        )
        if progress:
            progress("Transcription complete", 1.0)

        return ASRResult(
            text=text,
            language=detected,
            segments=segments,
            raw_output=raw_output,
            model_id=self.settings.model_id,
            model_revision=self._resolved_revision,
            device=self._device,
            dtype=self._dtype,
            elapsed_seconds=elapsed,
            peak_vram_allocated_bytes=peak_alloc,
            peak_vram_reserved_bytes=peak_reserved,
            has_timestamps=False,
        )

    def _is_oom(self, exc: Exception) -> bool:
        if isinstance(exc, MemoryError):
            return True
        torch = self._torch
        if torch is not None:
            oom_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
            if oom_type is not None and isinstance(exc, oom_type):
                return True
        return "out of memory" in str(exc).lower()

    def _cleanup_cuda(self) -> None:
        torch = self._torch
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # pragma: no cover
                pass
        gc.collect()

    def unload(self) -> None:
        self._model = None
        self._cleanup_cuda()
        self._status = "not_loaded"
        self._status_message = "Model not loaded"
        self._load_seconds = None
