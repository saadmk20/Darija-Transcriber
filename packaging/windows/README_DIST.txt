Darija Transcription Studio 0.1.0 - Windows portable build (onedir)
====================================================================

Start: double-click DarijaTranscriber.exe

This folder contains the application runtime (Python, PySide6, PyTorch CUDA,
MoulSot inference packages and FFmpeg/FFprobe). Keep the _internal folder next
to the .exe; the whole folder can be moved or copied together.

The MoulSot model weights and the llama.cpp runtime are NOT included. The
default engine is the MoulSot Q8_0 GGUF running on llama.cpp (~2.2 GB weights).
Fetch the weights + runtime once from a source checkout with:
  python scripts/download_gguf.py
which writes models\moulsot-q8 and models\llama.cpp\bin next to the project;
the exe auto-detects them (it looks two levels above DarijaTranscriber.exe).
You can also set Settings > GGUF model folder and Settings > llama.cpp folder.
The BF16/PyTorch fallback engine (Settings > Engine backend) instead uses the
~4.1 GB Hugging Face snapshot via Settings > Local model directory.

Your projects, settings, logs and disposable extracted-audio cache live in
%LOCALAPPDATA%\DarijaTranscriber. Original media files are never modified.

Headless end-to-end check (exit code 0 = pass):
  DarijaTranscriber.exe --self-test "C:\path\audio.wav" --data-dir "%TEMP%\darija-selftest"
  Report: %TEMP%\darija-selftest\logs\self_test_report.json

Requirements for usable speed: Windows 10/11 x64 and an NVIDIA GPU with a
current driver. The default Q8 GGUF engine needs roughly 2.5-3 GB of free VRAM;
the BF16 fallback needs roughly 4.5 GB. CPU inference works in code but is much
slower and was not benchmarked.

See README.md, docs/setup_windows.md and docs/packaging.md in the project
repository for build steps, verification and known limitations.
