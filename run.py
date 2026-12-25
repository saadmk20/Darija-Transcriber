#!/usr/bin/env python
"""Launcher for Darija Transcription Studio (run or double-click this file).

Examples (from the project root):

    python run.py                          # or double-click run.py
    python run.py "D:\\clips\\recording.mp4"
    python run.py --data-dir "D:\\portable-data"

If this file is started with an interpreter other than the project virtual
environment (``.venv`` next to this file) - for example when Windows opens it
with the system Python on double-click - the launcher transparently re-runs
itself with ``.venv\\Scripts\\python.exe`` so the app's dependencies are always
found. When started with the venv Python it launches in-process.

All extra arguments are forwarded unchanged to ``app.main`` (a media file to
open, ``--data-dir``, ``-h`` / ``--help``, ...).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
VENV_PYTHON = (
    VENV_DIR / "Scripts" / "python.exe" if os.name == "nt" else VENV_DIR / "bin" / "python"
)
_REEXEC_FLAG = "DARIJA_RUN_PY_REEXEC"


def _running_in_project_venv() -> bool:
    try:
        return Path(sys.prefix).resolve() == VENV_DIR.resolve()
    except OSError:
        return False


def _relaunch_in_venv() -> int | None:
    """Re-run this script with the project venv's Python when necessary.

    Returns the child's exit code, or ``None`` when no re-launch was needed
    (already inside the project venv, no venv present, or already re-launched).
    """
    if os.environ.get(_REEXEC_FLAG) == "1" or _running_in_project_venv():
        return None
    if not VENV_PYTHON.is_file():
        return None  # No venv to switch to; try the current interpreter.
    env = os.environ.copy()
    env[_REEXEC_FLAG] = "1"
    try:
        completed = subprocess.run(
            [str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]],
            env=env,
        )
    except OSError as exc:
        print(f"Could not start the project virtual environment: {exc}", file=sys.stderr)
        return 1
    return completed.returncode


def main() -> int:
    relaunched = _relaunch_in_venv()
    if relaunched is not None:
        return relaunched

    try:
        from app.main import main as app_main
    except ModuleNotFoundError as exc:
        print(
            "Darija Transcription Studio cannot start because a dependency is missing "
            f"({exc.name}).",
            file=sys.stderr,
        )
        print(
            "Create the environment and install the dependencies first (see docs/setup_windows.md):",
            file=sys.stderr,
        )
        print("    python -m venv .venv", file=sys.stderr)
        print(
            r"    .\.venv\Scripts\python.exe -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    try:
        return int(app_main(sys.argv[1:]))
    except ModuleNotFoundError as exc:
        print(
            f"Darija Transcription Studio cannot start because the module '{exc.name}' is missing. "
            r"Install the dependencies into .venv: .\.venv\Scripts\python.exe -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
