"""PyInstaller entry point for the Windows desktop build."""

from __future__ import annotations

import multiprocessing
import os
import sys

# A windowed (console=False) PyInstaller build starts with sys.stdout and
# sys.stderr set to None. Point them at the null device so libraries that
# write warnings/progress (argparse, huggingface_hub, transformers, ...) never
# fail with AttributeError; logs go to <data_dir>/logs/app.log instead.
for _stream_name in ("stdout", "stderr"):
    if getattr(sys, _stream_name) is None:
        setattr(sys, _stream_name, open(os.devnull, "w", encoding="utf-8"))

from app.main import main  # noqa: E402

if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
