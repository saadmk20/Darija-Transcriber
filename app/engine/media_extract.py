"""FFmpeg location, media probing, and non-destructive audio extraction."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.config import AppPaths, bundled_tools_dir
from app.engine.audio_preprocess import (
    ASR_CHANNELS,
    ASR_SAMPLE_FORMAT,
    ASR_SAMPLE_RATE,
    AudioFormatError,
    validate_asr_wav,
)

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
SUPPORTED_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS

ExtractProgress = Callable[[float | None], None]


class MediaError(RuntimeError):
    """Base error for media probing/extraction failures."""


class FFmpegNotFoundError(MediaError):
    """FFmpeg/FFprobe could not be located."""


class UnsupportedMediaError(MediaError):
    """The file extension is not a supported audio/video format."""


class MediaProbeError(MediaError):
    """The media file is missing, unreadable, or corrupt."""


class NoAudioStreamError(MediaError):
    """The media file has no audio track to transcribe."""


class ExtractionError(MediaError):
    """FFmpeg failed to extract/convert the audio track."""


@dataclass(frozen=True)
class FFmpegTools:
    ffmpeg: Path
    ffprobe: Path | None


def _search_ffmpeg_in(root: Path, filename: str) -> Path | None:
    if not root.exists():
        return None
    direct = root / filename
    if direct.is_file():
        return direct
    try:
        for candidate in root.rglob(filename):
            if candidate.is_file():
                return candidate
    except OSError:
        return None
    return None


def find_ffmpeg_info(
    configured_path: str | os.PathLike[str] | None = None,
    tools_dir: Path | None = None,
) -> FFmpegTools | None:
    """Locate FFmpeg and FFprobe.

    Search order: explicit setting, ``FFMPEG_PATH`` env var, PATH, tools
    bundled with a frozen build, app-managed tools directory, then a couple of
    common Windows install locations.
    """
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    probe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    candidates: list[Path] = []
    if configured_path:
        p = Path(configured_path).expanduser()
        candidates.append(p)
    env_path = os.environ.get("FFMPEG_PATH")
    if env_path:
        candidates.append(Path(env_path))
    on_path = shutil.which("ffmpeg")
    if on_path:
        candidates.append(Path(on_path))
    for directory in (bundled_tools_dir(), tools_dir):
        if directory is not None:
            found = _search_ffmpeg_in(directory, exe_name)
            if found:
                candidates.append(found)
    if os.name == "nt":
        candidates.extend(
            [
                Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
                Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe",
            ]
        )

    for candidate in candidates:
        if not candidate:
            continue
        if candidate.is_dir():
            candidate = candidate / exe_name
        if candidate.is_file():
            ffmpeg = candidate.resolve()
            probe = _find_ffprobe_for(ffmpeg, probe_name)
            return FFmpegTools(ffmpeg=ffmpeg, ffprobe=probe)
    return None


def _find_ffprobe_for(ffmpeg: Path, probe_name: str) -> Path | None:
    sibling = ffmpeg.with_name(probe_name)
    if sibling.is_file():
        return sibling
    if ffmpeg.parent.name.lower() == "bin" and ffmpeg.parent.parent.name.lower().startswith("ffmpeg"):
        found = _search_ffmpeg_in(ffmpeg.parent.parent, probe_name)
        if found:
            return found
    on_path = shutil.which("ffprobe")
    return Path(on_path) if on_path else None


def find_ffmpeg(
    configured_path: str | os.PathLike[str] | None = None,
    tools_dir: Path | None = None,
) -> Path | None:
    info = find_ffmpeg_info(configured_path, tools_dir)
    return info.ffmpeg if info else None


def require_ffmpeg(
    configured_path: str | os.PathLike[str] | None = None,
    tools_dir: Path | None = None,
) -> FFmpegTools:
    info = find_ffmpeg_info(configured_path, tools_dir)
    if info is None:
        raise FFmpegNotFoundError(
            "FFmpeg was not found. Install it (e.g. `winget install Gyan.FFmpeg`) or "
            "download a build from https://www.gyan.dev/ffmpeg/builds/, then add "
            "ffmpeg.exe to PATH or set the FFmpeg path in Settings."
        )
    return info


def ffmpeg_version(ffmpeg: Path) -> str:
    try:
        out = subprocess.run(
            [str(ffmpeg), "-version"],
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=_no_window_flag(),
        )
        first = (out.stdout or out.stderr).splitlines()
        return first[0].strip() if first else "unknown"
    except Exception:
        return "unknown"


def _no_window_flag() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class MediaInfo:
    path: str
    filename: str
    size_bytes: int
    duration_seconds: float | None
    media_type: str  # "audio" or "video"
    has_audio: bool
    extension: str
    format_name: str = ""
    audio_codec: str = ""
    video_codec: str = ""
    sample_rate: int | None = None
    channels: int | None = None


def media_type_for_extension(ext: str) -> str | None:
    e = ext.lower()
    if e in AUDIO_EXTENSIONS:
        return "audio"
    if e in VIDEO_EXTENSIONS:
        return "video"
    return None


def _parse_fraction(value: str | None) -> float | None:
    if not value or value in ("N/A", "0/0"):
        return None
    try:
        if "/" in value:
            num, den = value.split("/", 1)
            den_f = float(den)
            if den_f == 0:
                return None
            return float(num) / den_f
        return float(value)
    except (ValueError, ZeroDivisionError):
        return None


def probe_media(
    path: str | os.PathLike[str],
    ffmpeg_tools: FFmpegTools | None = None,
    *,
    configured_ffmpeg: str | None = None,
    tools_dir: Path | None = None,
) -> MediaInfo:
    """Validate a media file and read metadata via FFprobe.

    Raises ``UnsupportedMediaError`` for unknown extensions and
    ``MediaProbeError`` for missing/corrupt/unreadable files.
    """
    p = Path(path).expanduser()
    if not p.exists() or not p.is_file():
        raise MediaProbeError(f"Media file not found: {p}")
    try:
        size = p.stat().st_size
    except OSError as exc:
        raise MediaProbeError(f"Cannot read media file: {p} ({exc})") from exc
    if size <= 0:
        raise MediaProbeError(f"Media file is empty (0 bytes): {p.name}")

    ext = p.suffix.lower()
    media_type = media_type_for_extension(ext)
    if media_type is None:
        raise UnsupportedMediaError(
            f"Unsupported file type '{ext or '(none)'}'. Supported audio: "
            f"{', '.join(sorted(AUDIO_EXTENSIONS))}; video: {', '.join(sorted(VIDEO_EXTENSIONS))}."
        )

    tools = ffmpeg_tools or require_ffmpeg(configured_ffmpeg, tools_dir)
    if tools.ffprobe is None:
        raise FFmpegNotFoundError(
            "FFprobe was not found next to FFmpeg. Please install a full FFmpeg build "
            "(ffmpeg + ffprobe) and set its path in Settings."
        )

    cmd = [
        str(tools.ffprobe),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(p),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            creationflags=_no_window_flag(),
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaProbeError(f"Probing timed out for: {p.name}") from exc
    except OSError as exc:
        raise FFmpegNotFoundError(f"Could not run FFprobe: {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()
        reason = detail[-1] if detail else "unknown error"
        raise MediaProbeError(
            f"Could not read media file '{p.name}': {reason}. The file may be corrupt "
            "or use an unsupported codec."
        )
    try:
        meta = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise MediaProbeError(f"Unexpected FFprobe output for '{p.name}'.") from exc

    streams = meta.get("streams") or []
    fmt = meta.get("format") or {}
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    video_stream = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video"
            and not (s.get("disposition") or {}).get("attached_pic")
        ),
        None,
    )
    duration = _parse_fraction(fmt.get("duration"))
    if duration is None:
        for s in (audio_stream, video_stream):
            if s is not None:
                duration = _parse_fraction(s.get("duration"))
                if duration is not None:
                    break

    return MediaInfo(
        path=str(p.resolve()),
        filename=p.name,
        size_bytes=size,
        duration_seconds=duration,
        media_type=media_type,
        has_audio=audio_stream is not None,
        extension=ext,
        format_name=str(fmt.get("format_name") or ""),
        audio_codec=str(audio_stream.get("codec_name") or "") if audio_stream else "",
        video_codec=str(video_stream.get("codec_name") or "") if video_stream else "",
        sample_rate=int(audio_stream["sample_rate"]) if audio_stream and audio_stream.get("sample_rate") else None,
        channels=int(audio_stream["channels"]) if audio_stream and audio_stream.get("channels") is not None else None,
    )


@dataclass(frozen=True)
class ExtractionResult:
    source_path: str
    output_path: str
    duration_seconds: float
    elapsed_seconds: float
    file_size_bytes: int


def extract_asr_audio(
    source_path: str | os.PathLike[str],
    output_wav_path: str | os.PathLike[str],
    *,
    ffmpeg_tools: FFmpegTools,
    duration_hint: float | None = None,
    progress: ExtractProgress | None = None,
    timeout_seconds: float | None = None,
) -> ExtractionResult:
    """Extract the first audio stream and convert it to 16 kHz mono PCM WAV.

    The source file is only read. The output is written to a temporary file in
    the destination cache directory and atomically renamed on success, so a
    failed extraction never leaves a corrupt ``audio.wav`` behind.
    """
    src = Path(source_path).expanduser().resolve()
    dst = Path(output_wav_path).expanduser().resolve()
    if not src.is_file():
        raise MediaProbeError(f"Source media not found: {src}")
    if src == dst:
        raise ExtractionError("Refusing to overwrite the source media file.")
    dst.parent.mkdir(parents=True, exist_ok=True)

    if duration_hint is None:
        try:
            info = probe_media(src, ffmpeg_tools)
            if not info.has_audio:
                raise NoAudioStreamError(
                    f"'{src.name}' has no audio track, so there is nothing to transcribe."
                )
            duration_hint = info.duration_seconds
        except NoAudioStreamError:
            raise
        except UnsupportedMediaError:
            pass  # ffmpeg can still attempt decoding; keep going for non-standard names

    tmp = dst.with_name(f".{dst.stem}.partial-{os.getpid()}.wav")
    cmd = [
        str(ffmpeg_tools.ffmpeg),
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(src),
        "-vn",
        "-map",
        "0:a:0",
        "-ac",
        str(ASR_CHANNELS),
        "-ar",
        str(ASR_SAMPLE_RATE),
        "-c:a",
        ASR_SAMPLE_FORMAT,
        "-f",
        "wav",
        "-progress",
        "pipe:1",
        "-nostats",
        str(tmp),
    ]
    started = time.perf_counter()
    stderr_tail: list[str] = []
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_no_window_flag(),
        )
    except OSError as exc:
        raise FFmpegNotFoundError(f"Could not run FFmpeg: {exc}") from exc

    deadline = started + timeout_seconds if timeout_seconds else None
    last_progress = -1.0
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("out_time_us="):
                try:
                    us = int(line.split("=", 1)[1])
                except ValueError:
                    continue
                if duration_hint and duration_hint > 0 and progress:
                    frac = max(0.0, min(1.0, us / 1_000_000.0 / duration_hint))
                    if frac - last_progress >= 0.01 or frac >= 1.0:
                        last_progress = frac
                        progress(frac)
            elif line.startswith("progress=end") and progress:
                progress(1.0)
            if deadline and time.perf_counter() > deadline:
                proc.kill()
                raise ExtractionError(f"Audio extraction timed out for '{src.name}'.")
        proc.wait(timeout=30)
        stderr_data = proc.stderr.read() if proc.stderr else ""
        stderr_tail = [ln for ln in stderr_data.strip().splitlines() if ln.strip()][-4:]
    finally:
        if proc.poll() is None:
            proc.kill()

    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        joined = " | ".join(stderr_tail)
        lower = joined.lower()
        if "does not contain any stream" in lower or "matches no streams" in lower or "stream map '0:a:0'" in lower:
            raise NoAudioStreamError(
                f"'{src.name}' has no audio track, so there is nothing to transcribe."
            )
        raise ExtractionError(
            f"FFmpeg could not extract audio from '{src.name}'"
            + (f": {joined}" if joined else ".")
        )

    try:
        wav_info = validate_asr_wav(tmp)
    except AudioFormatError as exc:
        tmp.unlink(missing_ok=True)
        raise ExtractionError(f"Extracted audio failed validation: {exc}") from exc

    try:
        os.replace(tmp, dst)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise ExtractionError(f"Could not finalize extracted audio: {exc}") from exc

    if progress:
        progress(1.0)
    return ExtractionResult(
        source_path=str(src),
        output_path=str(dst),
        duration_seconds=wav_info.duration_seconds,
        elapsed_seconds=time.perf_counter() - started,
        file_size_bytes=dst.stat().st_size,
    )
