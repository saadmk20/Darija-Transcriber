import sys
import wave
from pathlib import Path

from app.engine.asr_interface import ASRResult
from app.engine.audio_chunks import CHUNK_SECONDS, iter_audio_chunks
from app.engine.llamacpp_engine import _default_stream_runner
from app.services.transcription_service import TranscriptionService


def make_wav(path: Path, seconds: int) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        for _ in range(seconds):
            wav.writeframesraw(b"\x00\x10" * 16000)


def test_long_audio_chunks_cover_all_frames(tmp_path):
    source = tmp_path / "long.wav"
    make_wav(source, 19 * 60)
    directory = tmp_path / "chunks"
    directory.mkdir()
    end = 0.0
    count = 0
    for chunk in iter_audio_chunks(source, directory):
        assert chunk.start_seconds == end
        assert 0 < chunk.end_seconds - chunk.start_seconds <= CHUNK_SECONDS
        with wave.open(str(chunk.path), "rb") as wav:
            assert wav.getnframes() == round((chunk.end_seconds - chunk.start_seconds) * 16000)
        end = chunk.end_seconds
        count += 1
    assert end == 19 * 60
    assert count > 1
    assert not list(directory.iterdir())


def test_chunked_transcription_publishes_and_aggregates(tmp_path):
    source = tmp_path / "long.wav"
    make_wav(source, 65)

    class FakeEngine:
        partial_callback = None
        calls = 0

        def transcribe(self, path, progress=None):
            self.calls += 1
            self.partial_callback(f"partial {self.calls}")
            if progress:
                progress("Generating", None)
            return ASRResult(text=f"text {self.calls}", language="Arabic", elapsed_seconds=2)

    engine = FakeEngine()
    previews, progress = [], []
    service = TranscriptionService(None, None)
    result = service._transcribe_audio(
        str(source), 65, engine, lambda phase, fraction: progress.append(fraction), previews.append
    )
    assert result.text == "text 1\ntext 2\ntext 3"
    assert result.elapsed_seconds == 6
    assert result.raw_output["chunk_count"] == 3
    assert previews[-1] == result.text
    assert "text 1\npartial 2" in previews
    assert progress == sorted(progress)
    assert progress[-1] == 1
    assert engine.partial_callback is None


def test_llama_stdout_streams_partial_utf8_without_pipe_deadlock():
    code = (
        "import sys,time; "
        "sys.stdout.buffer.write('language Arabic<asr_text>مرحبا'.encode()); sys.stdout.flush(); "
        "sys.stderr.write('done = 1, total = 2\\n'); sys.stderr.flush(); time.sleep(.2); "
        "sys.stdout.buffer.write(' بكم'.encode()); sys.stdout.flush()"
    )
    previews, progress = [], []
    stdout, stderr, status = _default_stream_runner(
        [sys.executable, "-c", code], 10,
        lambda phase, fraction: progress.append(fraction), previews.append,
    )
    assert status == 0
    assert stdout.endswith("مرحبا بكم")
    assert previews[0] == "مرحبا"
    assert 0.5 in progress
