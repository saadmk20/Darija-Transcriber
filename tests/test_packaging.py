"""Tests for packaging-related helpers: bundled tools discovery, CLI flags, self-test."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from app.config import AppPaths, bundled_tools_dir
from app.engine import media_extract
from app.main import build_parser
from app.services.self_test import run_self_test


def _fake_ffmpeg_dir(root: Path) -> tuple[Path, Path]:
    bin_dir = root / "ffmpeg" / "bin"
    bin_dir.mkdir(parents=True)
    ffmpeg = bin_dir / "ffmpeg.exe"
    ffprobe = bin_dir / "ffprobe.exe"
    ffmpeg.write_bytes(b"fake ffmpeg")
    ffprobe.write_bytes(b"fake ffprobe")
    return ffmpeg, ffprobe


def test_bundled_tools_dir_none_outside_frozen_app(monkeypatch) -> None:
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    assert bundled_tools_dir() is None


def test_bundled_tools_dir_finds_tools_in_frozen_bundle(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "tools").mkdir()
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert bundled_tools_dir() == tmp_path / "tools"
    # A bundle without a tools directory is treated as "no bundled tools".
    (tmp_path / "tools").rmdir()
    assert bundled_tools_dir() is None


def test_find_ffmpeg_prefers_bundled_tools_over_user_tools_dir(
    tmp_path: Path, monkeypatch
) -> None:
    bundle_tools = tmp_path / "bundle" / "tools"
    bundle_ffmpeg, bundle_ffprobe = _fake_ffmpeg_dir(bundle_tools)
    user_tools = tmp_path / "user_tools"
    _fake_ffmpeg_dir(user_tools)
    monkeypatch.setattr(media_extract, "bundled_tools_dir", lambda: bundle_tools)
    monkeypatch.setattr(media_extract.shutil, "which", lambda name: None)
    monkeypatch.delenv("FFMPEG_PATH", raising=False)

    info = media_extract.find_ffmpeg_info(None, user_tools)
    assert info is not None
    assert info.ffmpeg == bundle_ffmpeg.resolve()
    assert info.ffprobe == bundle_ffprobe.resolve()

    # An explicit user setting still wins over the bundled copy.
    user_ffmpeg = user_tools / "ffmpeg" / "bin" / "ffmpeg.exe"
    explicit = media_extract.find_ffmpeg_info(str(user_ffmpeg), user_tools)
    assert explicit is not None and explicit.ffmpeg == user_ffmpeg.resolve()


def test_find_ffmpeg_falls_back_to_user_tools_when_bundle_has_none(
    tmp_path: Path, monkeypatch
) -> None:
    empty_bundle = tmp_path / "bundle" / "tools"
    empty_bundle.mkdir(parents=True)
    user_tools = tmp_path / "user_tools"
    user_ffmpeg, _ = _fake_ffmpeg_dir(user_tools)
    monkeypatch.setattr(media_extract, "bundled_tools_dir", lambda: empty_bundle)
    monkeypatch.setattr(media_extract.shutil, "which", lambda name: None)
    monkeypatch.delenv("FFMPEG_PATH", raising=False)

    info = media_extract.find_ffmpeg_info(None, user_tools)
    assert info is not None and info.ffmpeg == user_ffmpeg.resolve()


def test_cli_parser_accepts_self_test(tmp_path: Path) -> None:
    args = build_parser().parse_args(["--self-test", "clip.wav", "--data-dir", str(tmp_path)])
    assert args.self_test == "clip.wav"
    assert args.file is None
    assert args.data_dir == str(tmp_path)
    defaults = build_parser().parse_args([])
    assert defaults.self_test is None


def test_self_test_missing_file_writes_failure_report(tmp_path: Path) -> None:
    paths = AppPaths.from_data_dir(tmp_path / "data")
    exit_code = run_self_test(tmp_path / "does_not_exist.wav", paths)
    assert exit_code == 1
    report_path = paths.log_dir / "self_test_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["ok"] is False
    assert "FileNotFoundError" in report["error"]
    assert report["app_version"]
