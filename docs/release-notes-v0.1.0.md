# Darija Transcription Studio v0.1.0

The first Windows release of Darija Transcription Studio, a local-first app for transcribing Moroccan Darija audio and video. The installer has also been tested successfully on another Windows machine.

## Features

- fihrIA and MoulSot GGUF transcription through llama.cpp
- Hardware-based model recommendations and model downloads
- Audio and video playback and batch transcription
- Pause and resume, editable transcripts, and mixed Arabic and Latin text views
- TXT, Markdown and JSON export, plus subtitles when timing is available
- Private Python environment with dependencies installed automatically

## Installation

1. Download `DarijaTranscriptionStudio-Python-Setup-Compiled.exe` from the release assets.
2. Run the installer and follow the setup wizard.
3. Launch Darija Transcription Studio and choose a model in the model manager.

Requires 64-bit Windows 10 or 11. An internet connection is needed to download models. An NVIDIA GPU is recommended for faster transcription.

## Windows security warnings

The installer is currently **unsigned**. Windows may display a warning because it has no verified publisher signature.

If Microsoft Defender SmartScreen shows **Windows protected your PC**, verify that you downloaded the installer from this repository and check its SHA-256 below. If you trust the file, select **More info**, then **Run anyway** if Windows offers that option.

If **Smart App Control** blocks the installer, it may not offer a per-app **Run anyway** option. You can review its settings under **Windows Security → App & browser control → Smart App Control settings**. Turning it off reduces protection across Windows and may require resetting or reinstalling Windows to enable it again. We recommend keeping it enabled. If you understand the risk and choose to turn it off, rerun the installer and use **Run anyway** only if a separate SmartScreen prompt offers it. Managed devices may still block installation.

Do not bypass a malware detection. If Windows reports a specific threat, stop and verify the file before proceeding.

### Installer SHA-256

```text
48017ba4bfeef09750fb1aa3ba66c8754db3847f4ed0824cacea081b3c5cae4a
```

## Acknowledgments

Thanks to AtlasIA, fihrIA Lab, and the llama.cpp contributors.
