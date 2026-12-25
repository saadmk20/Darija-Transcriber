"""ASR engine factory: pick the engine implementation for the chosen backend.

The default backend is the MoulSot v0.3 **Q8_0 GGUF** running on llama.cpp
(faster, ~2.2 GB weights, releases VRAM after each run). The original
BF16/PyTorch ``qwen-asr`` engine remains available as ``transformers``.
"""

from __future__ import annotations

from pathlib import Path

from app.engine.asr_interface import (
    BACKEND_LLAMACPP_Q8,
    BACKEND_FIHRIA,
    BACKEND_TRANSFORMERS,
    ASREngine,
    ASRSettings,
    ModelLoadError,
)
from app.engine.llamacpp_engine import LlamaCppEngine
from app.engine.fihria_engine import FihriaEngine


def create_asr_engine(
    settings: ASRSettings,
    *,
    data_dir: Path | None = None,
) -> ASREngine:
    """Return the engine implementation selected by ``settings.backend``."""
    backend = (settings.backend or BACKEND_LLAMACPP_Q8).strip().lower()
    if backend == BACKEND_TRANSFORMERS:
        from app.engine.moulsot_engine import MoulsotEngine
        return MoulsotEngine(settings)
    if backend == BACKEND_LLAMACPP_Q8:
        return LlamaCppEngine(settings, data_dir=data_dir)
    if backend == BACKEND_FIHRIA:
        return FihriaEngine(settings, data_dir=data_dir)
    raise ModelLoadError(
        f"Unknown ASR backend '{settings.backend}'. "
        f"Use '{BACKEND_LLAMACPP_Q8}', '{BACKEND_FIHRIA}' or '{BACKEND_TRANSFORMERS}'."
    )


__all__ = ["create_asr_engine"]
