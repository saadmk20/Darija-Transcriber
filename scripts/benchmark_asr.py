#!/usr/bin/env python
"""Benchmark MoulSot v0.3 on one audio file (load time, inference time, RTF, peak VRAM).

Example:
    python scripts/benchmark_asr.py --audio samples/darija_clip.wav
    python scripts/benchmark_asr.py --audio recording.mp4 --repeat 2 --json-out bench.json

The input may be any FFmpeg-readable audio/video file; non-conforming media is
converted to 16 kHz mono PCM WAV in a temporary directory (source is untouched).
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import APP_VERSION, DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION, AppPaths  # noqa: E402
from app.engine.asr_interface import ASRError, ASRSettings  # noqa: E402
from app.engine.engine_factory import create_asr_engine  # noqa: E402
from app.engine.audio_preprocess import (  # noqa: E402
    ASR_SAMPLE_RATE,
    AudioFormatError,
    format_duration,
    inspect_wav,
    validate_asr_wav,
)
from app.engine.media_extract import (  # noqa: E402
    MediaError,
    extract_asr_audio,
    probe_media,
    require_ffmpeg,
)



def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def _prepare_wav(audio: str, ffmpeg_path: str, tmp_dir: Path) -> tuple[Path, bool, str]:
    """Return (wav_path, converted, note)."""
    src = Path(audio).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {src}")
    try:
        info = validate_asr_wav(src)
        return src, False, f"already {info.sample_rate} Hz mono 16-bit PCM WAV"
    except AudioFormatError:
        pass
    paths = AppPaths.from_data_dir()
    tools = require_ffmpeg(ffmpeg_path or None, paths.tools_dir)
    info = probe_media(src, tools)
    if not info.has_audio:
        raise MediaError(f"'{src.name}' has no audio track.")
    out = tmp_dir / "benchmark_input.wav"
    result = extract_asr_audio(src, out, ffmpeg_tools=tools, duration_hint=info.duration_seconds)
    return out, True, (
        f"converted {src.name} ({info.media_type}, {info.audio_codec or '?'}) -> "
        f"16 kHz mono PCM WAV in {result.elapsed_seconds:.2f}s"
    )


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="darija_bench_"))
    try:
        wav_path, converted, prep_note = _prepare_wav(args.audio, args.ffmpeg, tmp_dir)
        wav_info = inspect_wav(wav_path)
        duration = wav_info.duration_seconds
        print(f"Audio: {args.audio}")
        print(f"  -> {wav_path} ({wav_info.describe()}) — {prep_note}")

        settings = ASRSettings(
            model_id=args.model_id,
            model_revision=(args.revision or None) if not args.local_model_dir else None,
            local_model_dir=args.local_model_dir or "",
            device=args.device,
            dtype=args.dtype,
            language=args.language,
            max_new_tokens=args.max_new_tokens,
            max_inference_batch_size=args.batch_size,
            backend=args.backend,
            gguf_dir=args.gguf_dir or "",
            llama_cpp_dir=args.llama_cpp_dir or "",
        )
        engine = create_asr_engine(settings, data_dir=AppPaths.from_data_dir().data_dir)

        print(f"Loading model {settings.model_id} (device={args.device}, dtype={args.dtype}) …")
        t0 = time.perf_counter()
        engine.load(progress=lambda phase, frac: print(f"  [{phase}]", file=sys.stderr))
        load_seconds = time.perf_counter() - t0
        print(
            f"Model loaded in {load_seconds:.2f}s — device={engine.device}, dtype={engine.dtype}, "
            f"revision={engine.resolved_revision}, path={engine.model_path}"
        )

        runs: list[dict[str, Any]] = []
        last_text = ""
        for i in range(max(1, args.repeat)):
            print(f"Inference run {i + 1}/{max(1, args.repeat)} …")
            t1 = time.perf_counter()
            result = engine.transcribe(str(wav_path))
            wall = time.perf_counter() - t1
            rtf = (result.elapsed_seconds / duration) if duration > 0 else None
            last_text = result.text
            run = {
                "run": i + 1,
                "inference_seconds": round(result.elapsed_seconds, 3),
                "wall_seconds": round(wall, 3),
                "real_time_factor": round(rtf, 4) if rtf is not None else None,
                "peak_vram_allocated_gb": round(result.peak_vram_allocated_bytes / 1e9, 3)
                if result.peak_vram_allocated_bytes
                else None,
                "peak_vram_reserved_gb": round(result.peak_vram_reserved_bytes / 1e9, 3)
                if result.peak_vram_reserved_bytes
                else None,
                "chars": len(result.text),
                "language": result.language,
                "text": result.text,
            }
            runs.append(run)
            print(
                f"  inference={run['inference_seconds']:.2f}s  RTF={run['real_time_factor']}  "
                f"peak_vram={run['peak_vram_allocated_gb']} GB  chars={run['chars']}"
            )

        report: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "app_version": APP_VERSION,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "audio": {
                "input": str(Path(args.audio).expanduser().resolve()),
                "prepared_wav": str(wav_path),
                "converted": converted,
                "duration_seconds": round(duration, 3),
                "sample_rate": wav_info.sample_rate,
                "channels": wav_info.channels,
            },
            "model": {
                "backend": settings.backend,
                "model_id": settings.model_id,
                "model_revision": engine.resolved_revision,
                "model_path": engine.model_path,
                "device": engine.device,
                "dtype": engine.dtype,
                "language": settings.language,
                "max_new_tokens": settings.max_new_tokens,
                "max_inference_batch_size": settings.max_inference_batch_size,
            },
            "load_seconds": round(load_seconds, 3),
            "runs": runs,
            "has_timestamps": False,
            "note": "MoulSot v0.3 via Qwen3-ASR returns plain text; no word/segment timestamps were requested.",
        }
        print("\nTranscript:")
        print(last_text if last_text else "(empty)")
        print(
            f"\nTimings: load={load_seconds:.2f}s, "
            f"inference={runs[0]['inference_seconds']:.2f}s for {format_duration(duration)} audio "
            f"(RTF {runs[0]['real_time_factor']})"
        )
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"JSON report written to {out_path}")
        engine.unload()
        return report
    finally:
        if not args.keep_temp:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark MoulSot v0.3 transcription on one file")
    parser.add_argument("--audio", required=True, help="Input audio or video file")
    parser.add_argument(
        "--backend",
        default="llamacpp_q8",
        choices=["llamacpp_q8", "transformers"],
        help="llamacpp_q8 = MoulSot Q8_0 GGUF via llama.cpp (default); transformers = BF16 via qwen-asr/PyTorch",
    )
    parser.add_argument("--gguf-dir", default="", help="Folder with the Q8_0 GGUF + mmproj (llamacpp_q8 backend)")
    parser.add_argument("--llama-cpp-dir", default="", help="Folder with llama-mtmd-cli (llamacpp_q8 backend)")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=DEFAULT_MODEL_REVISION, help="Model revision (commit hash); empty for latest")
    parser.add_argument("--local-model-dir", default="", help="Use a local model snapshot directory instead of Hugging Face ID")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    parser.add_argument("--language", default="Arabic", help="ASR language token ('Arabic') or 'auto'")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--json-out", default="", help="Write JSON report to this path")
    parser.add_argument("--ffmpeg", default="", help="Path to ffmpeg executable (optional)")
    parser.add_argument("--keep-temp", action="store_true", help="Keep converted temporary WAV")
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdout()
    args = build_parser().parse_args(argv)
    try:
        run_benchmark(args)
        return 0
    except (ASRError, MediaError, AudioFormatError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
