#!/usr/bin/env python
"""Build the Windows desktop executable (PyInstaller onedir prototype).

Usage (from the project root, using the project virtual environment)::

    .venv\\Scripts\\python.exe scripts\\build_windows.py
    .venv\\Scripts\\python.exe scripts\\build_windows.py --no-ffmpeg
    .venv\\Scripts\\python.exe scripts\\build_windows.py --no-clean

Output: ``dist\\DarijaTranscriber\\DarijaTranscriber.exe`` with its runtime in
``dist\\DarijaTranscriber\\_internal``. FFmpeg/FFprobe (when found) are bundled
inside ``_internal\\tools\\ffmpeg\\bin``; the MoulSot model is NOT bundled and
is resolved at runtime through the app setting ``local_model_dir`` or the
Hugging Face cache (see docs/setup_windows.md).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "packaging" / "windows" / "DarijaTranscriber.spec"
DIST_DIR = ROOT / "dist"
WORK_DIR = ROOT / "build" / "pyinstaller"
APP_DIR = DIST_DIR / "DarijaTranscriber"


def _find_ffmpeg() -> tuple[Path, Path | None] | None:
    sys.path.insert(0, str(ROOT))
    try:
        from app.config import default_data_dir
        from app.engine.media_extract import find_ffmpeg_info
    finally:
        sys.path.pop(0)
    # The current environment variable / PATH and the app-managed tools folder
    # are all searched; no Settings file is modified.
    return find_ffmpeg_info(tools_dir=default_data_dir() / "tools")


def _dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build DarijaTranscriber.exe (PyInstaller onedir)")
    parser.add_argument("--no-ffmpeg", action="store_true", help="Do not bundle ffmpeg.exe/ffprobe.exe")
    parser.add_argument("--no-clean", action="store_true", help="Keep PyInstaller's build cache")
    args = parser.parse_args(argv)

    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print(
            "PyInstaller is not installed in this interpreter.\n"
            r"Run: .\.venv\Scripts\python.exe -m pip install -r requirements-build.txt",
            file=sys.stderr,
        )
        return 1
    if not SPEC.is_file():
        print(f"Spec file not found: {SPEC}", file=sys.stderr)
        return 1

    env = os.environ.copy()
    env.pop("DARIJA_FFMPEG_EXE", None)
    env.pop("DARIJA_FFPROBE_EXE", None)
    if not args.no_ffmpeg:
        tools = _find_ffmpeg()
        if tools is None:
            print("WARNING: FFmpeg was not found; building without bundled FFmpeg.", file=sys.stderr)
        elif tools.ffprobe is None:
            print("WARNING: FFprobe was not found next to FFmpeg; building without bundled FFmpeg.", file=sys.stderr)
        else:
            env["DARIJA_FFMPEG_EXE"] = str(tools.ffmpeg)
            env["DARIJA_FFPROBE_EXE"] = str(tools.ffprobe)
            print(f"Bundling FFmpeg: {tools.ffmpeg}")
            print(f"Bundling FFprobe: {tools.ffprobe}")
    env.setdefault("PYTHONUTF8", "1")

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(WORK_DIR),
    ]
    if not args.no_clean:
        cmd.append("--clean")
    cmd.append(str(SPEC))

    print("Running:", " ".join(cmd), flush=True)
    started = time.perf_counter()
    completed = subprocess.run(cmd, cwd=str(ROOT), env=env)
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        print(f"PyInstaller failed with exit code {completed.returncode} after {elapsed:.1f}s", file=sys.stderr)
        return completed.returncode

    exe = APP_DIR / "DarijaTranscriber.exe"
    if not exe.is_file():
        print(f"Build finished but {exe} was not found.", file=sys.stderr)
        return 1
    dist_readme = APP_DIR / "README_DIST.txt"
    try:
        shutil.copyfile(ROOT / "packaging" / "windows" / "README_DIST.txt", dist_readme)
    except OSError as exc:
        print(f"Warning: could not copy README_DIST.txt: {exc}", file=sys.stderr)
    total = _dir_size(APP_DIR)
    print(f"Built {exe} in {elapsed:.1f}s")
    print(f"Distribution size: {total / 1e9:.2f} GB ({APP_DIR})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
