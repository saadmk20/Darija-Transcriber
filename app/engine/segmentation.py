"""Segmentation support (deferred; intentionally no fabricated timestamps).

VAD-aware chunking/segmentation (e.g. Silero VAD) is a post-MVP feature. It
must be validated before timestamps are shown. Until then, the MVP emits one
untimed segment per recording, and playback offers no fake segment
highlighting.
"""

from __future__ import annotations

from app.models.transcript import TranscriptSegment


class SegmentationUnavailable(RuntimeError):
    """Raised when validated speech segmentation is requested in the MVP."""


def segmentation_available() -> bool:
    return False


def require_segmentation() -> None:
    raise SegmentationUnavailable(
        "Validated speech segmentation is not implemented in the MVP. The app will "
        "not invent segment timestamps."
    )


def untimed_segment(text: str, segment_id: int = 1) -> TranscriptSegment:
    """Build the default untimed segment (both timestamps ``None``)."""
    return TranscriptSegment(
        id=segment_id,
        text=text,
        raw_text=text,
        start_seconds=None,
        end_seconds=None,
        speaker_id=None,
        edited=False,
    )
