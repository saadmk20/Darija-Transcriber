"""Prepare an offline Inno Setup payload with private Python and wheels."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--python-runtime', type=Path, required=True,
                        help='Full Python 3.12 x64 runtime directory, including Lib/venv and ensurepip')
    parser.add_argument('--llama-bin', type=Path, default=ROOT / 'models/llama.cpp/bin')
    parser.add_argument('--ffmpeg-bin', type=Path, required=True)
    args = parser.parse_args()
    runtime = args.python_runtime.resolve()
    if sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32:
        parser.error('Run with 64-bit Python 3.12 to prepare matching wheels.')
    for path in (runtime / 'python.exe', runtime / 'pythonw.exe', args.llama_bin / 'llama-mtmd-cli.exe',
                 args.ffmpeg_bin / 'ffmpeg.exe', args.ffmpeg_bin / 'ffprobe.exe'):
        if not path.is_file():
            parser.error(f'Missing {path}')
    check = subprocess.run([str(runtime / 'python.exe'), '-c',
                            'import sys,venv,ensurepip; assert sys.version_info[:2] == (3,12) and sys.maxsize > 2**32'])
    if check.returncode:
        parser.error('The supplied runtime must support venv and ensurepip.')
    out = ROOT / 'build/venv-payload'
    if out.exists():
        parser.error(f'{out} already exists. Move it aside before preparing a new payload.')
    out.mkdir(parents=True)
    shutil.copytree(runtime, out / 'Python')
    shutil.copytree(ROOT / 'app', out / 'app', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(args.llama_bin, out / 'llama/bin')
    (out / 'ffmpeg/bin').mkdir(parents=True)
    for name in ('ffmpeg.exe', 'ffprobe.exe'):
        shutil.copy2(args.ffmpeg_bin / name, out / 'ffmpeg/bin' / name)
    shutil.copy2(ROOT / 'packaging/windows/StartStudio.vbs', out)
    shutil.copy2(ROOT / 'packaging/windows/assets/app.ico', out)
    (out / 'requirements.txt').write_text('PySide6==6.12.1\npsutil==7.2.2\n', encoding='utf8')
    (out / 'wheels').mkdir()
    subprocess.run([sys.executable, '-m', 'pip', 'download', '--only-binary=:all:', '--dest', str(out / 'wheels'),
                    '-r', str(out / 'requirements.txt')], check=True)
    print('Payload ready. Compile packaging/windows/DarijaVenvSetup.iss with Inno Setup.')


if __name__ == '__main__':
    main()
