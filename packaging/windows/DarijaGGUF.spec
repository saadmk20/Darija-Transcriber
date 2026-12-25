# -*- mode: python ; coding: utf-8 -*-
"""GGUF-only Windows distribution. Build through scripts/build_gguf_windows.py."""
import os
from pathlib import Path

HERE = Path(SPECPATH).resolve()
ROOT = HERE.parents[1]
runtime = Path(os.environ['DARIJA_LLAMA_BIN'])
ffmpeg = Path(os.environ['DARIJA_FFMPEG_EXE'])
ffprobe = Path(os.environ['DARIJA_FFPROBE_EXE'])
if not (runtime / 'llama-mtmd-cli.exe').is_file() or not ffmpeg.is_file() or not ffprobe.is_file():
    raise RuntimeError('Provide llama.cpp, FFmpeg and FFprobe before building.')
datas = [(str(ROOT / 'app' / 'assets' / name), 'app/assets') for name in ('logo.png', 'theme.qss')]
datas += [(str(ffmpeg), 'tools/ffmpeg/bin'), (str(ffprobe), 'tools/ffmpeg/bin')]
# Keep the complete runtime together for DLL discovery by the subprocess.
datas += [(str(p), 'tools/llama.cpp/bin') for p in runtime.iterdir()
          if p.is_file() and (p.name.lower() == 'llama-mtmd-cli.exe' or
          p.suffix.lower() in ('.dll', '.json', '.txt', '.md'))]
a = Analysis([str(HERE / 'entry.py')], pathex=[str(ROOT)], binaries=[], datas=datas,
             hiddenimports=[], excludes=['torch', 'torchaudio', 'qwen_asr', 'transformers', 'accelerate',
             'app.engine.moulsot_engine', 'huggingface_hub', 'safetensors', 'tokenizers',
             'librosa', 'numba', 'tensorflow', 'pytest', 'tkinter', 'matplotlib'], optimize=0)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='DarijaTranscriber', console=False,
          icon=str(HERE / 'assets' / 'app.ico'), version=str(HERE / 'version_info.txt'), upx=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='DarijaTranscriber')
