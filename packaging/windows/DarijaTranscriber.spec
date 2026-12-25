# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Darija Transcription Studio (Windows onedir build).

Build with ``python scripts/build_windows.py`` (recommended), which locates
FFmpeg and passes its binaries via environment variables, or directly with::

    .venv\\Scripts\\python.exe -m PyInstaller --noconfirm packaging\\windows\\DarijaTranscriber.spec

Output: ``dist\\DarijaTranscriber\\DarijaTranscriber.exe`` plus ``_internal``.

Notes
-----
* The ASR stack (PyTorch CUDA, qwen-asr, Transformers, librosa/numba, ...) is
  large; onedir is used instead of onefile because a onefile bundle would have
  to unpack several GB on every launch.
* No model weights are bundled. The app resolves MoulSot via the local model
  directory setting or the Hugging Face cache (see docs/setup_windows.md).
* FFmpeg/FFprobe are bundled under ``_internal/tools/ffmpeg/bin`` when present
  and are discovered by ``app.engine.media_extract.find_ffmpeg_info``.
"""

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

BUILD_DIR = Path(SPECPATH).resolve()
ROOT = BUILD_DIR.parents[1]
ICON = BUILD_DIR / "assets" / "app.ico"
VERSION_FILE = BUILD_DIR / "version_info.txt"

datas = []
hiddenimports = []
datas += [(str(ROOT / "app" / "assets" / name), "app/assets") for name in ("logo.png", "theme.qss")]

# nagisa is packaged with bare top-level imports (``import prepro``,
# ``import model``, ``import mecab_system_eval``, ``from tagger import Tagger``)
# resolved only after nagisa.tagger appends its own package directory to
# sys.path. Frozen builds do not keep .py files in that directory, so collect
# these modules under those top-level names as well and expose the package
# directory to analysis.
import importlib.util

_nagisa_spec = importlib.util.find_spec("nagisa")
nagisa_dir = Path(next(iter(_nagisa_spec.submodule_search_locations)))
datas += collect_data_files("nagisa")
hiddenimports += [
    "nagisa",
    "nagisa_utils",
    "prepro",
    "model",
    "tagger",
    "mecab_system_eval",
    "dynet",
    "dynet_config",
]

# accelerate is activated by Transformers when device_map is passed (the engine
# always passes device_map); its package metadata is read with importlib.metadata.
# Also check the minimal module-level imports used by accelerate and six, which
# the compiled nagisa Cython extension imports dynamically.
hiddenimports += [
    "accelerate",
    "accelerate.big_modeling",
    "accelerate.hooks",
    "accelerate.utils",
    "accelerate.utils.modeling",
    # Imported dynamically by the compiled nagisa_utils Cython extension
    # (pulled in by qwen_asr.inference.qwen3_forced_aligner at import time).
    "six",
]

# PyInstaller's hook-transformers copies metadata for the dependency table, but
# collect the runtime metadata checks explicitly as well (huggingface_hub,
# transformers and accelerate read versions via importlib.metadata).
for dist_name in (
    "huggingface_hub",
    "transformers",
    "tokenizers",
    "safetensors",
    "accelerate",
    "qwen-asr",
    "torch",
    "numpy",
    "packaging",
    "filelock",
    "fsspec",
    "pyyaml",
    "requests",
    "tqdm",
    "regex",
    "typing_extensions",
):
    try:
        datas += copy_metadata(dist_name)
    except Exception as exc:  # pragma: no cover - depends on build environment
        print(f"[spec] metadata not collected for {dist_name}: {exc}")

# Optional FFmpeg bundle (ffmpeg.exe + ffprobe.exe) supplied by build_windows.py.
for env_name, target_name in (
    ("DARIJA_FFMPEG_EXE", "ffmpeg.exe"),
    ("DARIJA_FFPROBE_EXE", "ffprobe.exe"),
):
    source = os.environ.get(env_name, "")
    if source and Path(source).is_file():
        datas.append((source, "tools/ffmpeg/bin"))
        print(f"[spec] bundling {target_name}: {source}")
    else:
        print(f"[spec] WARNING: {env_name} not set; {target_name} will not be bundled")

hiddenimports += [
    "soundfile",
    "librosa",
    "huggingface_hub",
]

excludes = [
    "tkinter",
    "matplotlib",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "_pytest",
    "vllm",
    "sphinx",
    "docutils",
    "gradio",
    "gradio_client",
    "flask",
    "fastapi",
    "uvicorn",
]

a = Analysis(
    [str(BUILD_DIR / "entry.py")],
    pathex=[str(ROOT), str(nagisa_dir)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DarijaTranscriber",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON) if ICON.is_file() else None,
    version=str(VERSION_FILE) if VERSION_FILE.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="DarijaTranscriber",
)
