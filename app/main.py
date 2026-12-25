"""Application entry point: ``python -m app.main [media-file]``."""

from __future__ import annotations

import argparse
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.config import (
    APP_DISPLAY_NAME,
    APP_NAME,
    APP_VERSION,
    ORGANIZATION_NAME,
    AppPaths,
)
from app.services.settings_service import SettingsService

logger = logging.getLogger(__name__)


def configure_logging(paths: AppPaths, diagnostics: bool = False) -> None:
    """Configure rotating file logging in the app data directory.

    Transcript and audio content are never logged. ``diagnostics`` only raises
    the verbosity of operational logs.
    """
    paths.ensure_directories()
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if diagnostics else logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    log_path = paths.log_dir / "app.log"

    has_file_handler = any(
        isinstance(h, RotatingFileHandler) and Path(getattr(h, "baseFilename", "")) == log_path
        for h in root.handlers
    )
    if not has_file_handler:
        file_handler = RotatingFileHandler(
            log_path, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)

    if not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler)
        for h in root.handlers
    ) and sys.stderr is not None:
        # A windowed (no-console) frozen build has sys.stderr = None.
        console = logging.StreamHandler(sys.stderr)
        console.setLevel(logging.WARNING)
        console.setFormatter(fmt)
        root.addHandler(console)

    # Keep third-party libraries quiet.
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub", "filelock", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="darija-transcriber",
        description=f"{APP_DISPLAY_NAME} {APP_VERSION} — local Moroccan Darija transcription",
    )
    parser.add_argument("file", nargs="?", help="Optional audio/video file to open at startup")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Override the application data directory (database, cache, logs, settings)",
    )
    parser.add_argument(
        "--self-test",
        metavar="AUDIO",
        default=None,
        help=(
            "Headless diagnostic: run the real pipeline on AUDIO, write "
            "logs/self_test_report.json in the data directory, and exit (0 = pass). "
            "The test project is deleted afterwards."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args, qt_args = parser.parse_known_args(raw_argv)

    paths = AppPaths.from_data_dir(args.data_dir)
    paths.ensure_directories()
    settings_service = SettingsService(paths.settings_path)
    settings = settings_service.load()
    if settings.engine_backend == 'transformers':
        from dataclasses import replace
        settings = replace(settings, engine_backend='llamacpp_q8', model_preset='', setup_completed=False)
        settings_service.save(settings)
    configure_logging(paths, settings.diagnostics_logging)
    logger.info("Starting %s %s (data_dir=%s)", APP_NAME, APP_VERSION, paths.data_dir)

    if args.self_test is not None:
        from app.services.self_test import run_self_test

        return run_self_test(args.self_test, paths)

    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QIcon

    from app.ui.main_window import MainWindow
    from app.ui.theme import ASSETS

    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName(APP_DISPLAY_NAME)
    app.setApplicationDisplayName(APP_DISPLAY_NAME)
    app.setOrganizationName(ORGANIZATION_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setWindowIcon(QIcon(str(ASSETS / "logo.png")))
    app.setStyle("Fusion")

    window = MainWindow(paths=paths, initial_path=args.file)
    window.show()
    if not settings.setup_completed:
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, lambda: window._on_models(first_run=True))
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
