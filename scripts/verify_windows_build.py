#!/usr/bin/env python
"""Verify the built Windows executable (``dist\\DarijaTranscriber``).

What it checks
--------------
1. ``DarijaTranscriber.exe --self-test AUDIO`` runs the real pipeline inside
   the frozen app (bundled FFmpeg, bundled Python/PyTorch/MoulSot stack),
   exits 0 and writes a passing ``self_test_report.json``.
2. The GUI executable starts offscreen against a temporary data directory
   (process stays alive, startup is logged, SQLite file is created) and is
   then terminated.

The temporary data directory receives a copy of the current user's
``settings.json`` when present, so an existing ``local_model_dir`` (or other
settings) carries over to the verification run. Application data and the
original settings are not modified.

Usage::

    .venv\\Scripts\\python.exe scripts\\verify_windows_build.py --audio C:\\path\\clip.wav
    .venv\\Scripts\\python.exe scripts\\verify_windows_build.py --skip-asr
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = ROOT / "dist" / "DarijaTranscriber"
EXE = DIST_DIR / "DarijaTranscriber.exe"


def _copy_settings(destination: Path) -> None:
    sys.path.insert(0, str(ROOT))
    try:
        from app.config import default_data_dir
    finally:
        sys.path.pop(0)
    source = default_data_dir() / "settings.json"
    if source.is_file():
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination / "settings.json")
        print(f"Copied settings for verification: {source}")


def _run_self_test(audio: Path, work_dir: Path, timeout: float) -> bool:
    data_dir = work_dir / "selftest_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    _copy_settings(data_dir)
    cmd = [str(EXE), "--self-test", str(audio.resolve()), "--data-dir", str(data_dir)]
    print("Running:", subprocess.list2cmdline(cmd), flush=True)
    started = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    elapsed = time.perf_counter() - started
    report_path = data_dir / "logs" / "self_test_report.json"
    print(f"Exit code: {proc.returncode} after {elapsed:.1f}s")
    if proc.stdout.strip():
        print("stdout:", proc.stdout.strip()[-500:])
    if proc.stderr.strip():
        print("stderr:", proc.stderr.strip()[-1500:])
    if not report_path.is_file():
        print("FAIL: self-test report was not written:", report_path)
        log_path = data_dir / "logs" / "app.log"
        if log_path.is_file():
            print("app.log tail:\n" + "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]))
        return False
    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = {
        "ok": report.get("ok"),
        "error": report.get("error"),
        "total_seconds": report.get("total_seconds"),
        "frozen": report.get("frozen"),
        "ffmpeg": (report.get("ffmpeg") or {}).get("path"),
        "model": {
            k: (report.get("model") or {}).get(k)
            for k in ("path", "device", "dtype", "resolved_revision")
        },
        "transcription": {
            k: (report.get("transcription") or {}).get(k)
            for k in ("elapsed_seconds", "char_count", "peak_vram_allocated_bytes")
        },
        "cleanup": report.get("cleanup"),
    }
    print("Self-test summary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if proc.returncode != 0 or not report.get("ok"):
        log_path = data_dir / "logs" / "app.log"
        if log_path.is_file():
            print("app.log tail:\n" + "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]))
        return False
    return True


def _run_gui_smoke(work_dir: Path, timeout: float = 40.0) -> bool:
    data_dir = work_dir / "gui_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    _copy_settings(data_dir)
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    print("Launching GUI offscreen:", subprocess.list2cmdline([str(EXE), "--data-dir", str(data_dir)]), flush=True)
    proc = subprocess.Popen([str(EXE), "--data-dir", str(data_dir)], env=env)
    deadline = time.perf_counter() + timeout
    log_path = data_dir / "logs" / "app.log"
    started = False
    try:
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                break
            if log_path.is_file():
                text = log_path.read_text(encoding="utf-8", errors="replace")
                if "Starting DarijaTranscriber" in text:
                    started = True
                    break
            time.sleep(0.25)
        # Give MainWindow a moment to finish constructing after the startup log line.
        time.sleep(3.0)
        alive = proc.poll() is None
        db_exists = (data_dir / "darija_transcriber.sqlite3").is_file()
        log_tail = ""
        if log_path.is_file():
            log_tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-5:])
        print(f"GUI smoke: started_logged={started}, alive_after_3s={alive}, db_created={db_exists}, exit={proc.poll()}")
        if log_tail:
            print("app.log tail:\n" + log_tail)
        return started and alive and db_exists
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify the built DarijaTranscriber.exe")
    parser.add_argument(
        "--audio",
        default=os.environ.get("DARIJA_TEST_AUDIO", ""),
        help="Audio/video file for the full --self-test run (default: $DARIJA_TEST_AUDIO)",
    )
    parser.add_argument("--skip-asr", action="store_true", help="Only run the offscreen GUI startup smoke")
    parser.add_argument("--skip-gui", action="store_true", help="Only run the --self-test pipeline")
    parser.add_argument("--timeout", type=float, default=1800.0, help="Self-test timeout in seconds")
    args = parser.parse_args(argv)

    if not EXE.is_file():
        print(f"Executable not found: {EXE}\nBuild it first: .\\.venv\\Scripts\\python.exe scripts\\build_windows.py", file=sys.stderr)
        return 2
    print(f"Executable: {EXE} ({EXE.stat().st_size / 1e6:.1f} MB)")
    work_dir = Path(tempfile.mkdtemp(prefix="darija_exe_verify_"))
    results: dict[str, bool] = {}
    try:
        if not args.skip_asr:
            if not args.audio:
                print("FAIL: --audio (or DARIJA_TEST_AUDIO) is required unless --skip-asr is used", file=sys.stderr)
                return 2
            audio = Path(args.audio).expanduser()
            if not audio.is_file():
                print(f"FAIL: audio file not found: {audio}", file=sys.stderr)
                return 2
            results["self_test"] = _run_self_test(audio, work_dir, args.timeout)
        if not args.skip_gui:
            results["gui_smoke"] = _run_gui_smoke(work_dir)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    print("Verification results: " + ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in results.items()))
    return 0 if results and all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
