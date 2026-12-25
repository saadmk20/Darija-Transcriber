"""ASR engine abstractions.

The UI and services depend only on this module, never on a concrete ASR
package. MoulSot v0.3 is the only engine implemented for the MVP; no other
model is substituted silently.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from app.models.transcript import TranscriptSegment

ProgressCallback = Callable[[str, float | None], None]
PartialCallback = Callable[[str], None]
"""Callback ``(phase, fraction)``; ``fraction`` is ``None`` when the runtime
does not expose measurable progress. Engines must not invent percentages."""

# Values for ``ASRSettings.backend`` / ``AppSettings.engine_backend``.
BACKEND_LLAMACPP_Q8 = "llamacpp_q8"  # default: MoulSot v0.3 Q8_0 GGUF via llama.cpp
BACKEND_TRANSFORMERS = "transformers"  # fallback: MoulSot v0.3 BF16 via qwen-asr/PyTorch
BACKEND_FIHRIA = "fihria_1_7b"
BACKEND_CHOICES = (BACKEND_LLAMACPP_Q8, BACKEND_FIHRIA, BACKEND_TRANSFORMERS)

# Generation guard. Typical Darija/Arabic output is ~5 output tokens per
# second of audio; allow generous headroom (8 tokens/s + fixed margin) so a
# short runaway repetition loop is bounded (a 40s clip only gets ~372 tokens)
# while long recordings still transcribe fully. ``configured`` (Settings ->
# Max new tokens) is treated as a minimum floor, not a hard ceiling: longer
# audio legitimately needs more tokens, so the cap grows with duration.
TOKENS_PER_AUDIO_SECOND = 8.0
TOKEN_MARGIN = 48
MIN_GENERATION_CAP = 96


def effective_max_new_tokens(configured: int, duration_seconds: float) -> int:
    """Return the generation cap for a single audio file.

    The cap scales with audio duration so long recordings are not truncated
    mid-transcript (the old behavior clipped everything at the configured
    ceiling, e.g. 4096 tokens ~ 40s of audio). ``configured`` acts as a
    minimum floor: a short file gets the duration budget (which bounds
    runaway repetition loops), a long file gets proportionally more tokens.
    """
    configured = max(1, int(configured))
    if duration_seconds <= 0:
        return configured
    budget = int(math.ceil(duration_seconds * TOKENS_PER_AUDIO_SECOND)) + TOKEN_MARGIN
    return max(configured, max(MIN_GENERATION_CAP, budget))


class ASRError(RuntimeError):
    """Base error for ASR loading/inference failures."""


class ModelLoadError(ASRError):
    """The ASR model could not be downloaded/loaded."""


class TranscriptionError(ASRError):
    """The ASR model failed while transcribing an audio file."""


class ASROutOfMemoryError(ASRError):
    """The ASR model ran out of GPU/host memory."""


@dataclass
class ASRSettings:
    """Settings that affect engine selection, model loading and inference."""

    model_id: str = "atlasia/moulsot.v0.3"
    model_revision: str | None = "8ae8d752ab4218c84e59a7b2ce69becb30cc6393"
    local_model_dir: str = ""  # optional offline model directory (transformers backend)
    device: Literal["auto", "cuda", "cpu"] = "auto"
    dtype: Literal["auto", "bfloat16", "float16", "float32"] = "auto"
    language: str = "Arabic"  # "Arabic" (model card default) or "auto" (None)
    max_new_tokens: int = 512
    max_inference_batch_size: int = 1
    local_files_only: bool = False
    # Engine selection. The default is the Q8_0 GGUF running on llama.cpp;
    # "transformers" keeps the original qwen-asr/PyTorch BF16 path available.
    backend: str = BACKEND_LLAMACPP_Q8
    gguf_dir: str = ""  # folder with Q8_0 GGUF + mmproj (empty = auto-detect)
    fihria_dir: str = ""
    llama_cpp_dir: str = ""  # folder with llama-mtmd-cli (empty = auto-detect)
    model_preset: str = ""

    def load_key(self) -> tuple[Any, ...]:
        """Tuple identifying parameters that require a model (re)load."""
        return (
            self.backend,
            self.model_id,
            self.model_revision,
            self.local_model_dir,
            self.device,
            self.dtype,
            self.max_new_tokens,
            self.max_inference_batch_size,
            self.local_files_only,
            self.gguf_dir,
            self.fihria_dir,
            self.llama_cpp_dir,
            self.model_preset,
        )


@dataclass
class ASRResult:
    """Normalized ASR output plus provenance/debug information."""

    text: str
    language: str
    segments: list[TranscriptSegment] = field(default_factory=list)
    raw_output: dict[str, Any] = field(default_factory=dict)
    model_id: str = ""
    model_revision: str | None = None
    device: str = ""
    dtype: str = ""
    elapsed_seconds: float = 0.0
    peak_vram_allocated_bytes: int | None = None
    peak_vram_reserved_bytes: int | None = None
    # MoulSot/Qwen3-ASR returns plain text (no timestamps) for Arabic/Darija.
    has_timestamps: bool = False


class ASREngine(ABC):
    """Provider-neutral ASR engine interface."""

    # Optional cumulative text for the current inference input.
    partial_callback: PartialCallback | None = None

    @property
    @abstractmethod
    def status(self) -> str:
        """One of: 'not_loaded', 'loading', 'ready', 'error'."""

    @property
    @abstractmethod
    def status_message(self) -> str:
        ...

    @abstractmethod
    def load(self, progress: ProgressCallback | None = None) -> None:
        """Load model weights into memory. May be called once and reused."""

    @abstractmethod
    def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
        progress: ProgressCallback | None = None,
    ) -> ASRResult:
        """Transcribe a local 16 kHz mono PCM WAV file."""

    @abstractmethod
    def unload(self) -> None:
        """Release model resources."""
