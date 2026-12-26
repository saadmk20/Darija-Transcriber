<div align="center">
  <img src="docs/assets/readme-banner.png" alt="Darija Transcription Studio logo with audio waveforms" width="100%" />
  <h1>Darija Transcription Studio</h1>
  <p>Local speech-to-text for Moroccan Darija.</p>
  <p>
    <img src="https://img.shields.io/badge/Windows-10%20%7C%2011-247C9A?logo=windows&logoColor=white" alt="Windows 10 and 11" />
    <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" />
    <img src="https://img.shields.io/badge/Inference-GGUF-008F83" alt="GGUF inference" />
    <img src="https://img.shields.io/badge/Runtime-llama.cpp-334155" alt="llama.cpp runtime" />
  </p>
</div>

A local-first Windows desktop app for transcribing Moroccan Darija audio and video. The GGUF engines use llama.cpp. Media and transcripts remain on the user's machine. Model weights and external runtimes are not included in this repository.

## Product demo

[![Watch the Darija Transcription Studio demo](docs/assets/product-demo-preview.png)](docs/assets/product-demo.mp4)

[Watch the 34-second demo](docs/assets/product-demo.mp4) with audio.

## Features

- fihrIA 0.6B and 1.7B (Q4 and BF16) and MoulSot Q8 model presets with hardware recommendations
- Model downloads with checksum verification and local imports
- Audio and video playback, editable transcripts, mixed Arabic and Latin text views
- Chunk-based transcription, progress, pause and resume, and batch processing
- TXT, Markdown, JSON and timestamp-based subtitle exports where timing is available

## Run from source on Windows

Install 64-bit Python 3.12, FFmpeg and FFprobe, and a compatible llama.cpp runtime containing `llama-mtmd-cli.exe` and its DLLs. For CUDA, install a compatible NVIDIA driver and the matching llama.cpp CUDA runtime libraries. CPU builds can also be used.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Download only the llama.cpp runtime, using the CPU build
.\.venv\Scripts\python.exe scripts/download_gguf.py --skip-model --cpu
.\.venv\Scripts\python.exe run.py
```

Put FFmpeg and FFprobe on PATH or configure their location in Settings. Open the model manager in the app to download or import a model. The runtime downloader places llama.cpp under `models/llama.cpp/bin`. You can also point Settings at an existing runtime directory. Model downloads require internet access and several GB of free space depending on the preset.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

Real inference tests require a model and are opt-in. GUI tests may require a Qt platform plugin. The optional legacy Transformers backend requires the `legacy` extra and its platform-specific dependencies.

## Windows installer

**[Download the latest Windows release](https://github.com/saadmk20/Darija-Transcriber/releases/latest)**

[Version 0.1.0 release page](https://github.com/saadmk20/Darija-Transcriber/releases/tag/v0.1.0)

Open the release page and download `DarijaTranscriptionStudio-Python-Setup-Compiled.exe` from **Assets**. Run the installer, then choose a model in the app's model manager. Model downloads require an internet connection.

The installer is currently unsigned. Windows may show a SmartScreen warning. Verify the download source and consult the release notes for security guidance and the SHA-256 checksum.

Browse [all releases](https://github.com/saadmk20/Darija-Transcriber/releases) for future versions.

See [the private Python installer guide](docs/venv_installer.md) for preparing an offline payload and compiling with Inno Setup. Runtime binaries must be supplied separately. Review third-party redistribution licenses before publishing an installer.

## Project layout

- `app/` — application, engines, UI, storage and services
- `scripts/` — runtime preparation, downloads and development utilities
- `packaging/windows/` — Windows packaging definitions and launcher
- `tests/` — automated tests
- `docs/` — installer and transcription workflow guides

User data is stored under `%LOCALAPPDATA%\DarijaTranscriber` by default. Set `DARIJA_TRANSCRIBER_HOME` to override it.

## Acknowledgments

Special thanks to the teams and communities behind the models and runtime used by this project.

- [AtlasIA](https://github.com/atlasia-ma/MoulSot) for [MoulSot v0.3](https://huggingface.co/atlasia/moulsot.v0.3) and its work on Moroccan Darija speech recognition.
- [fihrIA Lab](https://huggingface.co/fihriaLab) for [fihrIA-ASR](https://huggingface.co/fihriaLab/fihrIA-ASR-1.7B-GGUF) and its Darija-focused speech models.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) contributors for the local inference runtime.

The MoulSot and fihrIA model cards identify their models as Apache 2.0 licensed. Consult the linked model repositories for their terms and citation details.

## License

The application is distributed under the [Apache License 2.0](LICENSE). Third-party models and runtimes retain their respective licenses.
