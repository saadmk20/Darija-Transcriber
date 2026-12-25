"""Chunk-aligned recognition with optional durable checkpoints."""
from __future__ import annotations

import logging
import tempfile
from dataclasses import replace
from pathlib import Path

from app.data.checkpoints import CheckpointStore
from app.engine.asr_interface import ASRResult
from app.engine.audio_activity import is_near_silent
from app.engine.audio_chunks import AudioChunk, CHUNK_SECONDS, iter_audio_chunks
from app.engine.audio_preprocess import format_duration
from app.models.transcript import TranscriptSegment

logger = logging.getLogger(__name__)


class TranscriptionPaused(Exception):
    """Recognition stopped at a saved chunk boundary."""


def transcribe_chunks(path, duration, engine, progress, partial, checkpoint=None, project_id=None, stop=None):
    def report(label, fraction):
        if progress:
            try:
                progress(label, fraction)
            except Exception:
                logger.debug("Progress callback failed", exc_info=True)

    def publish(text):
        if partial:
            try:
                partial(text)
            except Exception:
                logger.debug("Partial callback failed", exc_info=True)

    previous = engine.partial_callback
    results, segments, boundaries = [], [], []
    skipped = 0
    try:
        with tempfile.TemporaryDirectory(prefix="darija-asr-") as directory:
            chunks = ([AudioChunk(Path(path), 0.0, duration)] if 0 < duration <= CHUNK_SECONDS
                      else iter_audio_chunks(path, directory))
            for index, chunk in enumerate(chunks):
                if stop and stop.is_set():
                    raise TranscriptionPaused("Transcription paused. Completed chunks were saved.")
                start, end = chunk.start_seconds, chunk.end_seconds
                label = f"Chunk {index + 1} · {format_duration(start)} / {format_duration(duration)}"
                fraction = start / duration if duration else 0
                report(label, fraction)
                result = checkpoint.get(project_id, index, start, end) if checkpoint else None
                if result is None:
                    if is_near_silent(chunk.path):
                        result = ASRResult(text="", language="", raw_output={"near_silence": True})
                    else:
                        prefix = "\n".join(s.text for s in segments)
                        engine.partial_callback = lambda text, prefix=prefix: publish(
                            "\n".join(part for part in (prefix, text) if part)
                        )
                        result = engine.transcribe(str(chunk.path), progress=lambda phase, _, label=label, fraction=fraction:
                                                   report(f"{label} · {phase}", fraction))
                    if checkpoint:
                        checkpoint.put(project_id, index, start, end, result)
                else:
                    skipped += 1
                results.append(result)
                if result.text.strip():
                    segments.append(TranscriptSegment(id=len(segments) + 1, text=result.text.strip(),
                                                      start_seconds=start, end_seconds=end))
                boundaries.append({"start_seconds": start, "end_seconds": end})
                publish("\n".join(s.text for s in segments))
                report(f"Completed chunk {index + 1}", end / duration if duration else 1)
        if not results:
            raise ValueError("The extracted audio contains no frames.")
        first = next((r for r in results if r.text.strip()), results[0])
        metadata = dict(first.raw_output)
        metadata.pop("result", None)
        metadata.update(chunks=boundaries, chunk_count=len(results), timing_source="audio_chunk_boundaries",
                        resumed_chunks=skipped, silent_chunks=sum(bool(r.raw_output.get("near_silence")) for r in results))

        def peak(name):
            values = [getattr(r, name) for r in results if getattr(r, name) is not None]
            return max(values) if values else None

        return replace(first, text="\n".join(s.text for s in segments), segments=segments,
                       elapsed_seconds=sum(r.elapsed_seconds for r in results),
                       peak_vram_allocated_bytes=peak("peak_vram_allocated_bytes"),
                       peak_vram_reserved_bytes=peak("peak_vram_reserved_bytes"),
                       has_timestamps=bool(segments), raw_output=metadata)
    finally:
        engine.partial_callback = previous
