"""MoulSot v0.3 Q8_0 GGUF engine via llama.cpp (default backend).

Verified against (2026-12-24, RTX 3070 8 GB, Windows 11):

- Base model: https://huggingface.co/atlasia/moulsot.v0.3
  (Qwen3-ASR-1.7B fine-tune, ``qwen3vl`` architecture, Apache-2.0, revision
  ``8ae8d752ab4218c84e59a7b2ce69becb30cc6393``).
- GGUF weights: https://huggingface.co/mradermacher/moulsot.v0.3-GGUF
  (``moulsot.v0.3.Q8_0.gguf`` + ``moulsot.v0.3.mmproj-Q8_0.gguf``, repo commit
  ``b2e4c406f2e0166c927025501c957b2ccc7cb724``). SHA-256 of both files is
  recorded below and verified by ``scripts/download_gguf.py``.
- Runtime: ggml-org/llama.cpp release ``b13681`` (``llama-mtmd-cli``),
  Windows x64 CUDA 12.4 build. The GGUF carries ``qwen3vl.context_length =
  65536`` and a chat template; ``llama-mtmd-cli -m <model> --mmproj <mmproj>
  --audio <wav> -p "<__media__>"`` transcribes 16 kHz mono WAV and prints
  ``language <Lang><asr_text><transcript>`` on stdout.

This module is the only place that knows about the GGUF/llama.cpp runtime;
the rest of the app talks to :class:`LlamaCppEngine` through
``app.engine.asr_interface.ASREngine``.

Measured on the validation machine (RTX 3070 8 GB, CUDA offload, greedy):

* 22.125 s Darija clip: ~4.6 s end to end (incl. model load), 256 chars —
  the BF16/PyTorch backend produced the same transcript (255 chars, one
  space difference) in 7.3-9.0 s inference + 12.8-13.4 s load.
* 40.44 s clip: ~3.2 s end to end. The BF16 backend hit a repetition loop on
  this file and needed 381 s (see ``effective_max_new_tokens`` below, which
  also bounds this engine's generation).

Each transcription starts ``llama-mtmd-cli`` as a child process: the model is
loaded from the OS page cache per run (~1-2 s warm) and VRAM is released
afterwards. That keeps the 8 GB card free between files instead of holding a
resident server.
"""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import subprocess
import sys
import codecs
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from app.config import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION
from app.engine.asr_interface import (
    ASREngine,
    ASROutOfMemoryError,
    ASRResult,
    ASRSettings,
    ModelLoadError,
    PartialCallback,
    ProgressCallback,
    TranscriptionError,
    effective_max_new_tokens,
)
from app.engine.audio_preprocess import AudioFormatError, validate_asr_wav
from app.engine.segmentation import untimed_segment

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------- provenance
GGUF_REPO_ID = "mradermacher/moulsot.v0.3-GGUF"
GGUF_REPO_REVISION = "b2e4c406f2e0166c927025501c957b2ccc7cb724"
Q8_MODEL_SHA256 = "540763b4bdf10dbb63dc04ff5060e9e9a56f9a4f14d742bf7bc98b20ea82ce56"
MMPROJ_SHA256 = "d530672efeaee3a0dad721334019e9155d2cea6184eeb126834fa6df2a8aa26c"
LLAMA_CPP_BUILD = "b13681"

# Runtime knobs -------------------------------------------------------------
MEDIA_MARKER = "<__media__>"
_ASR_TAG = "<asr_text>"
DEFAULT_TIMEOUT_SECONDS = 1800.0
# Context sizing: Qwen3-ASR consumes ~13-21 tokens per second of audio; allow
# headroom and clamp so a short clip does not reserve a huge KV cache.
MIN_CONTEXT_TOKENS = 2048
MAX_CONTEXT_TOKENS = 32768
CONTEXT_TOKENS_PER_AUDIO_SECOND = 16.0
CONTEXT_MARGIN_TOKENS = 512

_ansi_re = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _cli_name() -> str:
    return "llama-mtmd-cli.exe" if os.name == "nt" else "llama-mtmd-cli"


def _search_roots(data_dir: Path | None) -> list[Path]:
    """Directories that may contain ``models/moulsot-q8`` / ``models/llama.cpp``.

    Covers a source checkout (module location) and an installed/frozen build
    (walk up from the executable: ``dist/DarijaTranscriber/app.exe`` -> the
    project root two levels up), plus the app data directory.
    """
    roots: list[Path] = []
    try:
        roots.append(Path(__file__).resolve().parents[2])
    except OSError:  # pragma: no cover - defensive
        pass
    try:
        exe = Path(sys.executable).resolve()
        roots.extend(exe.parents[:4])
    except OSError:  # pragma: no cover - defensive
        pass
    if data_dir is not None:
        roots.append(Path(data_dir))
    return roots


def _match_gguf_pair(directory: Path) -> tuple[Path, Path] | None:
    """Return ``(model.gguf, mmproj.gguf)`` found in ``directory``, if any."""
    try:
        files = sorted(p for p in directory.glob("*.gguf") if p.is_file() and p.stat().st_size > 0)
    except OSError:
        return None
    mmproj_candidates = [p for p in files if "mmproj" in p.name.lower()]
    model_candidates = [p for p in files if p not in mmproj_candidates]
    if not mmproj_candidates or not model_candidates:
        return None

    def prefer_q8(cands: list[Path]) -> Path:
        q8 = [p for p in cands if "q8_0" in p.name.lower()]
        return (q8 or cands)[0]

    return prefer_q8(model_candidates), prefer_q8(mmproj_candidates)


def find_gguf_files(
    gguf_dir: str = "",
    *,
    data_dir: Path | None = None,
) -> tuple[Path, Path] | None:
    """Locate the Q8_0 GGUF model + mmproj pair.

    Search order: explicit setting -> ``DARIJA_GGUF_DIR``/``MOULSOT_GGUF_DIR``
    env -> ``<data_dir>/models/moulsot-q8`` -> ``<root>/models/moulsot-q8``
    for each search root. Q8_0 files are preferred; any model+mmproj pair is
    accepted as a fallback (the actual quantization is reported in the result).
    """
    candidates: list[Path] = []
    explicit = (gguf_dir or "").strip()
    if explicit:
        candidates.append(Path(explicit).expanduser())
    for env_name in ("DARIJA_GGUF_DIR", "MOULSOT_GGUF_DIR"):
        value = os.environ.get(env_name, "").strip()
        if value:
            candidates.append(Path(value).expanduser())
    if data_dir is not None:
        candidates.append(Path(data_dir) / "models" / "moulsot-q8")
    for root in _search_roots(data_dir):
        candidates.append(root / "models" / "moulsot-q8")

    seen: set[Path] = set()
    for candidate in candidates:
        try:
            key = candidate.resolve()
        except OSError:
            key = candidate
        if key in seen:
            continue
        seen.add(key)
        pair = _match_gguf_pair(candidate)
        if pair is not None:
            return pair
    return None


def find_llama_cli(
    llama_cpp_dir: str = "",
    *,
    data_dir: Path | None = None,
) -> tuple[Path, Path] | None:
    """Locate ``llama-mtmd-cli`` and its runtime directory.

    Search order: explicit setting -> ``DARIJA_LLAMA_DIR``/``LLAMA_CPP_DIR``
    env -> ``<data_dir>/tools/llama.cpp/bin`` -> ``<root>/models/llama.cpp/bin``
    and ``<root>/llama.cpp/bin`` for each search root -> ``PATH``.
    """
    name = _cli_name()
    candidates: list[Path] = []
    explicit = (llama_cpp_dir or "").strip()
    if explicit:
        candidates.append(Path(explicit).expanduser())
    for env_name in ("DARIJA_LLAMA_DIR", "LLAMA_CPP_DIR"):
        value = os.environ.get(env_name, "").strip()
        if value:
            candidates.append(Path(value).expanduser())
    import sys
    bundle = getattr(sys, '_MEIPASS', None)
    if bundle:
        candidates.append(Path(bundle) / 'tools' / 'llama.cpp' / 'bin')
    if data_dir is not None:
        candidates.append(Path(data_dir) / "tools" / "llama.cpp" / "bin")
    for root in _search_roots(data_dir):
        candidates.append(root / "models" / "llama.cpp" / "bin")
        candidates.append(root / "llama.cpp" / "bin")

    seen: set[Path] = set()
    for candidate in candidates:
        try:
            key = candidate.resolve()
        except OSError:
            key = candidate
        if key in seen:
            continue
        seen.add(key)
        cli = candidate / name
        if cli.is_file():
            return cli, candidate
    found = shutil.which(name)
    if found:
        cli = Path(found).resolve()
        return cli, cli.parent
    return None


@dataclass(frozen=True)
class LlamaCppPaths:
    """Resolved runtime + weight locations for one engine."""

    cli: Path
    runtime_dir: Path
    model: Path
    mmproj: Path
    gguf_dir: Path


def parse_mtmd_output(stdout: str) -> tuple[str, str | None]:
    """Parse ``llama-mtmd-cli`` stdout into ``(text, language)``.

    Qwen3-ASR emits ``language <Lang><asr_text><transcript>``; tolerate a
    missing tag (whole output treated as text) and strip terminal control
    sequences. ``language None`` is the package's empty-audio sentinel.
    """
    text = _ansi_re.sub("", stdout or "").replace("\r\n", "\n").strip()
    if not text:
        return "", None
    language: str | None = None
    if _ASR_TAG in text:
        head, body = text.split(_ASR_TAG, 1)
        match = re.search(r"language\s+([A-Za-z]+)", head)
        language = match.group(1) if match else None
        text = body
    else:
        match = re.match(r"^language\s+([A-Za-z]+)\s*[\n:]?\s*", text)
        if match:
            language = match.group(1)
            text = text[match.end() :]
    text = text.strip()
    if language is not None and language.lower() == "none":
        # Mirrors qwen-asr: "language None<asr_text>" means empty audio.
        return "", None
    return text, language


def collapse_repetitions(text: str, threshold: int = 20) -> str:
    """Collapse degenerate repetition loops in ASR output.

    Port of ``qwen_asr.inference.utils.detect_and_fix_repetitions`` (Apache-2.0,
    pinned ``qwen-asr==0.0.6``) so both backends post-process identically:
    runs of a single character longer than ``threshold`` are shortened, and a
    pattern repeated ``threshold``+ times is reduced to one occurrence.
    """
    if not text:
        return text

    def fix_char_repeats(value: str, thresh: int) -> str:
        result: list[str] = []
        i = 0
        n = len(value)
        while i < n:
            count = 1
            while i + count < n and value[i + count] == value[i]:
                count += 1
            if count > thresh:
                result.append(value[i])
                i += count
            else:
                result.append(value[i : i + count])
                i += count
        return "".join(result)

    def fix_pattern_repeats(value: str, thresh: int, max_len: int = 20) -> str:
        n = len(value)
        min_repeat_chars = thresh * 2
        if n < min_repeat_chars:
            return value
        i = 0
        result: list[str] = []
        found = False
        while i <= n - min_repeat_chars:
            found = False
            for k in range(1, max_len + 1):
                if i + k * thresh > n:
                    break
                pattern = value[i : i + k]
                valid = True
                for rep in range(1, thresh):
                    start_idx = i + rep * k
                    if value[start_idx : start_idx + k] != pattern:
                        valid = False
                        break
                if valid:
                    total_rep = thresh
                    end_index = i + thresh * k
                    while end_index + k <= n and value[end_index : end_index + k] == pattern:
                        total_rep += 1
                        end_index += k
                    result.append(pattern)
                    result.append(fix_pattern_repeats(value[end_index:], thresh, max_len))
                    i = n
                    found = True
                    break
            if found:
                break
            result.append(value[i])
            i += 1
        if not found:
            result.append(value[i:])
        return "".join(result)

    fixed = fix_char_repeats(text, threshold)
    return fix_pattern_repeats(fixed, threshold)


def effective_context_tokens(duration_seconds: float) -> int:
    """Context window to request for one transcription (KV-cache bound)."""
    if duration_seconds <= 0:
        return MIN_CONTEXT_TOKENS
    needed = int(math.ceil(duration_seconds * CONTEXT_TOKENS_PER_AUDIO_SECOND)) + CONTEXT_MARGIN_TOKENS
    return max(MIN_CONTEXT_TOKENS, min(MAX_CONTEXT_TOKENS, needed))


def _decode(data: bytes | None) -> str:
    if not data:
        return ""
    return data.decode("utf-8", errors="replace")


def _stderr_tail(text: str, limit: int = 400) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return " | ".join(lines[-3:])[:limit]


Runner = Callable[[list[str], float], "subprocess.CompletedProcess[bytes]"]


def run_llama_command(cmd: list[str], timeout: float) -> "subprocess.CompletedProcess[bytes]":
    """Run ``llama-mtmd-cli`` without a console window (frozen/GUI safety)."""
    kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "timeout": timeout,
    }
    if os.name == "nt":
        # Never flash a console window from the windowed GUI app.
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run(cmd, **kwargs)  # noqa: S603 - fixed argv, no shell


StreamRunner = Callable[[list[str], float, ProgressCallback | None], tuple[str, str, int]]

_BATCH_RE = re.compile(r"done\s*=\s*(\d+)\s*,\s*total\s*=\s*(\d+)")
_PROMPT_EVAL_RE = re.compile(r"prompt eval time")
_EVAL_RE = re.compile(r"eval time\s*=\s*[\d.]+ ms\s*/\s*(\d+)\s*runs")


def _default_stream_runner(
    command: list[str],
    timeout: float,
    progress: ProgressCallback | None,
    partial: PartialCallback | None = None,
) -> tuple[str, str, int]:
    """Run ``llama-mtmd-cli`` streaming stderr so real progress surfaces.

    llama.cpp logs per-batch audio encoding (``done = X, total = Y``) and a
    final ``prompt eval / eval time`` summary. We translate those into
    progress-callback calls so the UI bar moves during long files instead of
    staying frozen. Returns ``(stdout, stderr, returncode)``.
    """
    kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(command, **kwargs)  # noqa: S603 - fixed argv, no shell

    encode_done = 0
    encode_total = 0
    encoding_complete = False
    stderr_lines: list[str] = []
    stdout_parts: list[str] = []
    reader_errors: list[Exception] = []

    def on_line(line: str) -> None:
        nonlocal encode_done, encode_total, encoding_complete
        m = _BATCH_RE.search(line)
        if m and not encoding_complete:
            encode_done = int(m.group(1))
            encode_total = int(m.group(2))
            if encode_total > 0 and progress:
                progress("Encoding audio…", encode_done / encode_total)
            return
        if _PROMPT_EVAL_RE.search(line) and not encoding_complete:
            encoding_complete = True
            if progress:
                progress("Generating transcript…", None)
            return
        if _EVAL_RE.search(line) and progress:
            progress("Generating transcript…", 1.0)

    def read_stderr() -> None:
        try:
            assert proc.stderr is not None
            with proc.stderr:
                for raw in iter(proc.stderr.readline, b""):
                    line = raw.decode("utf-8", errors="replace").rstrip("\n")
                    stderr_lines.append(line)
                    on_line(line)
        except Exception as exc:
            reader_errors.append(exc)

    def read_stdout() -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        last_update = 0.0
        try:
            assert proc.stdout is not None
            with proc.stdout:
                while raw := proc.stdout.read1(4096):
                    stdout_parts.append(decoder.decode(raw))
                    now = time.monotonic()
                    if partial and now - last_update >= 0.15:
                        output = "".join(stdout_parts)
                        if _ASR_TAG in output:
                            text, _ = parse_mtmd_output(output)
                            if text:
                                partial(text)
                                last_update = now
                stdout_parts.append(decoder.decode(b"", final=True))
            if partial:
                text, _ = parse_mtmd_output("".join(stdout_parts))
                if text:
                    partial(text)
        except Exception as exc:
            reader_errors.append(exc)

    readers = [threading.Thread(target=read_stdout), threading.Thread(target=read_stderr)]
    for reader in readers:
        reader.start()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise
    finally:
        for reader in readers:
            reader.join()
    if reader_errors:
        raise reader_errors[0]
    stderr = "\n".join(stderr_lines)
    return "".join(stdout_parts), stderr, proc.returncode


def _wrap_stream_runner(runner: Runner | None) -> StreamRunner:
    """Wrap an injected blocking ``Runner`` (returns CompletedProcess) as a stream runner.

    Used by tests: they inject a fake returning a CompletedProcess, so we just
    unpack it into a ``(stdout, stderr, returncode)`` tuple (streaming fidelity
    is irrelevant for fake output).
    """
    if runner is None:
        return _default_stream_runner

    def stream(command: list[str], timeout: float, progress: ProgressCallback | None) -> tuple[str, str, int]:
        proc = runner(command, timeout)
        return _decode(proc.stdout), _decode(proc.stderr), proc.returncode

    return stream


class LlamaCppEngine(ASREngine):
    """MoulSot v0.3 Q8_0 GGUF engine backed by ``llama-mtmd-cli``."""

    def __init__(
        self,
        settings: ASRSettings | None = None,
        *,
        data_dir: Path | None = None,
        runner: Runner | None = None,
    ) -> None:
        self.settings = settings or ASRSettings()
        self._data_dir = data_dir
        self._runner: Runner = runner or run_llama_command
        self._stream_runner: StreamRunner = (
            _wrap_stream_runner(runner) if runner is not None else
            lambda command, timeout, progress: _default_stream_runner(
                command, timeout, progress, self.partial_callback
            )
        )
        self._paths: LlamaCppPaths | None = None
        self._status = "not_loaded"
        self._status_message = "Model not loaded"
        self._device: str = ""
        self._dtype: str = ""
        self._resolved_revision: str | None = None
        self._model_path: str = ""
        self._load_seconds: float | None = None
        self._runtime_version: str | None = None

    # -------------------------------------------------------------- properties
    @property
    def status(self) -> str:
        return self._status

    @property
    def status_message(self) -> str:
        return self._status_message

    @property
    def is_loaded(self) -> bool:
        return self._paths is not None and self._status == "ready"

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
    def projection_path(self) -> str:
        return str(self._paths.mmproj) if self._paths else ""

    @property
    def load_seconds(self) -> float | None:
        return self._load_seconds

    @property
    def runtime_version(self) -> str | None:
        return self._runtime_version

    def _set_error(self, message: str) -> None:
        self._status = "error"
        self._status_message = message

    def _find_model(self) -> tuple[Path, Path] | None:
        return find_gguf_files(self.settings.gguf_dir, data_dir=self._data_dir)

    def _missing_model_message(self) -> str:
        return (
            "MoulSot Q8_0 GGUF weights were not found. Run scripts\\download_gguf.py or "
            "set the GGUF model folder in Settings."
        )

    def _model_revision(self) -> str:
        return self.settings.model_revision or DEFAULT_MODEL_REVISION

    def _generation_limit(self, duration: float) -> int:
        return effective_max_new_tokens(self.settings.max_new_tokens, duration)

    def _context_size(self, duration: float) -> int:
        return effective_context_tokens(duration)

    # -------------------------------------------------------------------- load
    def _quantization_label(self) -> str:
        name = (self._paths.model.name if self._paths else "").lower()
        for quant in ("q8_0", "q6_k", "q5_k_m", "q5_k_s", "q4_k_m", "q4_k_s", "q3_k_l", "q3_k_m", "q3_k_s", "q2_k", "iq4_xs", "f16", "bf16"):
            if quant in name:
                return f"{quant} (llama.cpp)"
        return "gguf (llama.cpp)"

    def load(self, progress: ProgressCallback | None = None) -> None:
        """Resolve the GGUF weights + llama.cpp runtime and verify they run."""
        if self.is_loaded:
            return
        self._status = "loading"
        self._status_message = "Resolving GGUF model and llama.cpp…"
        started = time.perf_counter()

        pair = self._find_model()
        if pair is None:
            msg = self._missing_model_message()
            self._set_error(msg)
            raise ModelLoadError(msg)
        model_path, mmproj_path = pair
        if self.settings.model_preset:
            from app.services.model_catalog import CATALOG
            from app.services.model_download import verify_file
            preset = CATALOG[self.settings.model_preset]
            if preset.family == 'moulsot':
                if progress:
                    progress('Verifying model files…', None)
                if not all(verify_file(path, spec) for path, spec in zip(pair, (preset.model, preset.projector))):
                    msg = 'Model checksum mismatch. Download the model again from Models.'
                    self._set_error(msg)
                    raise ModelLoadError(msg)

        cli = find_llama_cli(self.settings.llama_cpp_dir, data_dir=self._data_dir)
        if cli is None:
            msg = (
                "Could not find llama-mtmd-cli (llama.cpp). Install/download the llama.cpp "
                "Windows build (scripts\\download_gguf.py does this) or set Settings → "
                "llama.cpp folder to the directory containing llama-mtmd-cli.exe."
            )
            self._set_error(msg)
            raise ModelLoadError(msg)
        cli_path, runtime_dir = cli

        self._paths = LlamaCppPaths(
            cli=cli_path,
            runtime_dir=runtime_dir,
            model=model_path,
            mmproj=mmproj_path,
            gguf_dir=model_path.parent,
        )
        self._model_path = str(model_path)
        self._resolved_revision = self._model_revision()
        self._dtype = self._quantization_label()

        if progress:
            progress("Checking llama.cpp runtime…", None)
        version, version_error = self._check_runtime()
        if version_error:
            self._paths = None
            self._set_error(version_error)
            raise ModelLoadError(version_error)
        self._runtime_version = version

        # Device is decided per transcription (the child process reports the
        # actual backend); expose the requested one for the status line.
        requested = (self.settings.device or "auto").lower()
        self._device = "cpu" if requested == "cpu" else "cuda"
        self._load_seconds = time.perf_counter() - started
        self._status = "ready"
        self._status_message = f"Ready ({self._device}, {self._dtype})"
        logger.info(
            "MoulSot Q8 GGUF resolved: model=%s mmproj=%s cli=%s runtime=%s",
            model_path,
            mmproj_path,
            cli_path,
            version or "?",
        )
        if progress:
            progress("Model ready", 1.0)

    def _check_runtime(self) -> tuple[str | None, str | None]:
        """Run ``llama-mtmd-cli --version``; return (version, error_message)."""
        assert self._paths is not None
        try:
            proc = self._runner([str(self._paths.cli), "--version"], 60.0)
        except FileNotFoundError as exc:
            return None, f"llama-mtmd-cli could not be executed: {exc}"
        except subprocess.TimeoutExpired:
            return None, "llama-mtmd-cli --version timed out."
        output = _decode(proc.stdout) + "\n" + _decode(proc.stderr)
        match = re.search(r"build\s+(\d+)", output)
        version = match.group(0) if match else (output.strip().splitlines()[0] if output.strip() else None)
        if proc.returncode != 0:
            return None, (
                "llama-mtmd-cli failed to start. The CUDA build needs the NVIDIA driver and the "
                f"cudart DLLs next to the executable. Error: {_stderr_tail(output) or 'unknown'}"
            )
        return version, None

    # -------------------------------------------------------------- inference
    def _gpu_layers(self, fallback_cpu: bool) -> int:
        requested = (self.settings.device or "auto").lower()
        if requested == "cpu" or fallback_cpu:
            return 0
        return 99  # offload everything; llama.cpp auto-fits to available VRAM

    def _build_command(
        self,
        paths: LlamaCppPaths,
        audio_path: str,
        duration_seconds: float,
        gpu_layers: int,
        max_new_tokens: int,
    ) -> list[str]:
        return [
            str(paths.cli),
            "-m",
            str(paths.model),
            "--mmproj",
            str(paths.mmproj),
            "--audio",
            str(audio_path),
            "-p",
            MEDIA_MARKER,
            "-ngl",
            str(gpu_layers),
            "-n",
            str(max_new_tokens),
            "-c",
            str(self._context_size(duration_seconds)),
            "--temp",
            "0",
            "--seed",
            "1234",
            "--no-warmup",
        ]

    def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
        progress: ProgressCallback | None = None,
    ) -> ASRResult:
        if not self.is_loaded:
            self.load(progress)
        assert self._paths is not None

        try:
            info = validate_asr_wav(audio_path)
        except AudioFormatError as exc:
            raise TranscriptionError(str(exc)) from exc

        # Duration-scaled generation cap (same guard as the BF16 engine): a
        # repetition loop cannot burn the full configured budget on a short file.
        configured_max = int(self.settings.max_new_tokens)
        max_new_tokens = self._generation_limit(info.duration_seconds)
        if max_new_tokens != configured_max:
            logger.info(
                "Using max_new_tokens=%d for %.1fs audio (configured cap %d)",
                max_new_tokens,
                info.duration_seconds,
                configured_max,
            )

        gpu_layers = self._gpu_layers(fallback_cpu=False)
        command = self._build_command(self._paths, audio_path, info.duration_seconds, gpu_layers, max_new_tokens)

        started = time.perf_counter()
        try:
            stdout, stderr, returncode = self._stream_runner(command, DEFAULT_TIMEOUT_SECONDS, progress)
        except subprocess.TimeoutExpired as exc:
            raise TranscriptionError(
                f"llama.cpp transcription timed out after {DEFAULT_TIMEOUT_SECONDS:.0f}s."
            ) from exc
        except FileNotFoundError as exc:
            msg = f"llama-mtmd-cli disappeared before transcription: {exc}"
            self._set_error(msg)
            raise ModelLoadError(msg) from exc
        elapsed = time.perf_counter() - started

        if returncode != 0:
            # One CPU retry when a GPU offload failed (e.g. no CUDA device).
            if gpu_layers > 0 and "cuda" in (stdout + "\n" + stderr).lower():
                logger.warning("GPU offload failed; retrying on CPU: %s", _stderr_tail(stderr))
                gpu_layers = 0
                command = self._build_command(
                    self._paths, audio_path, info.duration_seconds, gpu_layers, max_new_tokens
                )
                started = time.perf_counter()
                try:
                    stdout, stderr, returncode = self._stream_runner(command, DEFAULT_TIMEOUT_SECONDS, progress)
                except subprocess.TimeoutExpired as exc:
                    raise TranscriptionError(
                        f"llama.cpp transcription timed out after {DEFAULT_TIMEOUT_SECONDS:.0f}s."
                    ) from exc
                elapsed = time.perf_counter() - started
            if returncode != 0:
                combined = (stdout + "\n" + stderr).lower()
                if "out of memory" in combined or "oom" in combined:
                    raise ASROutOfMemoryError(
                        "Out of memory while transcribing with llama.cpp. Close other GPU "
                        "applications, or switch the device to CPU in Settings."
                    )
                raise TranscriptionError(
                    f"llama.cpp transcription failed (exit {returncode}): "
                    f"{_stderr_tail(stderr) or _stderr_tail(stdout) or 'unknown error'}"
                )

        text, detected = parse_mtmd_output(stdout)
        text = collapse_repetitions(text).strip()
        if not detected:
            forced = (language if language is not None else self.settings.language) or ""
            forced = forced.strip()
            detected = forced if forced.lower() not in ("", "auto", "none") else "Arabic"

        device_label = "cpu" if gpu_layers == 0 else "cuda"
        segments = [untimed_segment(text, 1)] if text else []
        raw_output: dict[str, Any] = {
            "engine": "llama.cpp llama-mtmd-cli (GGUF)",
            "runtime": {
                "build": LLAMA_CPP_BUILD,
                "version": self._runtime_version,
                "cli": str(self._paths.cli),
                "runtime_dir": str(self._paths.runtime_dir),
            },
            "gguf": {
                "repo": GGUF_REPO_ID,
                "revision": GGUF_REPO_REVISION,
                "model_file": self._paths.model.name,
                "mmproj_file": self._paths.mmproj.name,
                "model_sha256": Q8_MODEL_SHA256 if "q8_0" in self._paths.model.name.lower() else None,
                "mmproj_sha256": MMPROJ_SHA256 if "q8_0" in self._paths.mmproj.name.lower() else None,
            },
            "sampling": {
                "max_new_tokens": max_new_tokens,
                "context_tokens": self._context_size(info.duration_seconds),
                "gpu_layers": gpu_layers,
                "temperature": 0,
            },
            "result": {
                "language": detected,
                "char_count": len(text),
            },
        }

        logger.info(
            "Transcribed %s in %.2fs via llama.cpp (chars=%d, lang=%s, max_new_tokens=%d, ngl=%d)",
            Path(audio_path).name,
            elapsed,
            len(text),
            detected,
            max_new_tokens,
            gpu_layers,
        )
        if progress:
            progress("Transcription complete", 1.0)

        return ASRResult(
            text=text,
            language=detected,
            segments=segments,
            raw_output=raw_output,
            model_id=self.settings.model_id or DEFAULT_MODEL_ID,
            model_revision=self._resolved_revision,
            device=device_label,
            dtype=self._dtype,
            elapsed_seconds=elapsed,
            peak_vram_allocated_bytes=None,
            peak_vram_reserved_bytes=None,
            has_timestamps=False,
        )

    # --------------------------------------------------------------- streaming
    def unload(self) -> None:
        # The CLI child process is gone after each transcription; nothing to free.
        self._status = "not_loaded"
        self._status_message = "Model not loaded"
        self._load_seconds = None
