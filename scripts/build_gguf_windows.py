"""Build the GGUF-only onedir app and optionally compile the Inno Setup installer."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--llama-bin', type=Path, default=ROOT / 'models/llama.cpp/bin')
    parser.add_argument('--ffmpeg-bin', type=Path, default=ROOT / 'dist/DarijaTranscriber/_internal/tools/ffmpeg/bin')
    parser.add_argument('--installer', action='store_true', help='Also compile the Inno Setup installer')
    parser.add_argument('--iscc', default=None, help='Path to ISCC.exe')
    args = parser.parse_args()
    runtime, ffmpeg = args.llama_bin.resolve(), args.ffmpeg_bin.resolve()
    for path in (runtime / 'llama-mtmd-cli.exe', ffmpeg / 'ffmpeg.exe', ffmpeg / 'ffprobe.exe'):
        if not path.is_file():
            parser.error(f'Missing required file: {path}')
    version = subprocess.run([str(runtime / 'llama-mtmd-cli.exe'), '--version'], capture_output=True,
                             text=True, timeout=20)
    match = re.search(r'build\s+(\d+)', version.stdout + version.stderr, re.I)
    if not match or int(match.group(1)) < 9199:
        parser.error('llama.cpp build 9199 or newer is required.')
    compiler = args.iscc or shutil.which('ISCC.exe')
    if args.installer and not compiler:
        parser.error('Install Inno Setup or provide --iscc.')
    env = dict(os.environ, DARIJA_LLAMA_BIN=str(runtime), DARIJA_FFMPEG_EXE=str(ffmpeg / 'ffmpeg.exe'),
               DARIJA_FFPROBE_EXE=str(ffmpeg / 'ffprobe.exe'), PYTHONUTF8='1')
    subprocess.run([sys.executable, '-m', 'PyInstaller', '--noconfirm', '--distpath', str(ROOT / 'build/gguf-dist'),
                    '--workpath', str(ROOT / 'build/gguf-work'), str(ROOT / 'packaging/windows/DarijaGGUF.spec')],
                   cwd=ROOT, env=env, check=True)
    if args.installer:
        subprocess.run([compiler, str(ROOT / 'packaging/windows/DarijaSetup.iss')], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
