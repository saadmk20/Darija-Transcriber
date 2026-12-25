#!/usr/bin/env python
"""Download the pinned fihrIA 1.7B Q4 model and matching BF16 projector."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.engine.fihria_engine import (
    FIHRIA_MODEL, FIHRIA_MODEL_SHA256, FIHRIA_PROJECTOR, FIHRIA_PROJECTOR_SHA256,
    FIHRIA_REPO, FIHRIA_REVISION,
)
from download_gguf import _download, _sha256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "models" / "fihria-1.7b")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for name, expected in ((FIHRIA_MODEL, FIHRIA_MODEL_SHA256), (FIHRIA_PROJECTOR, FIHRIA_PROJECTOR_SHA256)):
        dest = args.directory / name
        if dest.is_file() and _sha256(dest) == expected:
            print(f"{name}: verified", flush=True)
            continue
        _download(f"https://huggingface.co/{FIHRIA_REPO}/resolve/{FIHRIA_REVISION}/{name}", dest)
        if _sha256(dest) != expected:
            dest.unlink(missing_ok=True)
            raise SystemExit(f"Checksum mismatch for {name}")
        print(f"{name}: verified", flush=True)
    print(f"Ready in {args.directory.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
