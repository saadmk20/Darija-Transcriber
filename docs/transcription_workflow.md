# Transcription workflow

## Pause and resume

Choose **Pause after current chunk** during transcription. The app finishes the current chunk and saves its result locally in SQLite. Open the project from Recent Projects and select **Transcribe**, then **Resume**. The same process works after an unexpected shutdown. The original recording must be available.

Checkpoints are bound to the recording's SHA-256 hash, model files, runtime and inference settings. If any of these change, choose **Start over** to discard the checkpoint. A completed transcript and its edits remain in place until a replacement finishes successfully.

## Audio ranges and editing

New transcripts contain the actual input chunk ranges, up to 30 seconds each. Select a time range to seek, and playback highlights the current range. These ranges provide coarse timing. The recognizer does not provide word-level alignment or speaker identification. SRT and VTT exports use the same coarse ranges.

Select a transcript row and choose **Retranscribe range** to run the selected model on that audio only. Review the result before applying it. Other edits and the original ASR text are preserved.

## Batch queue

Use **Open Media → Open Batch** to select multiple files. The queue shows each file's status and saves completed projects individually. **Stop after current file** leaves the remaining files available for retry. Failed files retain any completed checkpoints. **Retry unfinished** resumes them, while **Restart selected** discards the selected file's checkpoint after confirmation. The queue panel lasts for the current app session. Saved projects remain in Recent Projects after restarting.

## Silence handling

The app skips chunks only when every PCM sample is extremely quiet. This conservative energy check avoids sending clear silence to the model. It does not classify speech versus music or background noise, and very quiet speech can still be missed. Non-silent chunks are passed to the recognizer in full.
