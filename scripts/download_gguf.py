#!/usr/bin/env python
"""Download the MoulSot v0.3 Q8_0 GGUF weights and the llama.cpp runtime.

The default engine (``llamacpp_q8``) needs two GGUF files plus the
``llama-mtmd-cli`` runtime. This script fetches them with SHA-256 verification
and is idempotent (already-downloaded, verified files are skipped).

Usage (from the project root)::

    .venv\\Scripts\\python.exe scripts\\download_gguf.py                 # model + CUDA runtime
    .venv\\Scripts\\python.exe scripts\\download_gguf.py --cpu           # model + CPU runtime
    .venv\\Scripts\\python.exe scripts\\download_gguf.py --skip-llama    # model only
    .venv\\Scripts\\python.exe scripts\\download_gguf.py --skip-model    # runtime only

Defaults place files under ``models\\moulsot-q8`` and ``models\\llama.cpp\\bin``
next to the project root, which is where the app auto-detects them. Use
``--gguf-dir`` / ``--llama-dir`` to choose another location (then point
Settings → GGUF model folder / llama.cpp folder at it).

Sources (pinned, Apache-2.0):
  * weights: https://huggingface.co/mradermacher/moulsot.v0.3-GGUF
    (Q8_0 + mmproj-Q8_0 of atlasia/moulsot.v0.3)
  * runtime: https://github.com/ggml-org/llama.cpp release b13681
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

GGUF_REPO = "mradermacher/moulsot.v0.3-GGUF"
GGUF_FILES = {
    "moulsot.v0.3.Q8_0.gguf": "540763b4bdf10dbb63dc04ff5060e9e9a56f9a4f14d742bf7bc98b20ea82ce56",
    "moulsot.v0.3.mmproj-Q8_0.gguf": "d530672efeaee3a0dad721334019e9155d2cea6184eeb126834fa6df2a8aa26c",
}
LLAMA_CPP_BUILD = "b13681"
LLAMA_ZIPS = {
    "cuda": [
        f"llama-{LLAMA_CPP_BUILD}-bin-win-cuda-12.4-x64.zip",
        f"cudart-llama-bin-win-cuda-12.4-x64.zip",
    ],
    "cpu": [
        f"llama-{LLAMA_CPP_BUILD}-bin-win-cpu-x64.zip",
    ],
}
LLAMA_RELEASE_BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_BUILD}"


def _log(msg: str) -> None:
    print(msg, flush=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "darija-transcriber"})
    with urllib.request.urlopen(request) as response, open(tmp, "wb") as fh:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        last_pct = -1
        while True:
            chunk = response.read(1024 * 256)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if total:
                pct = int(done * 100 / total)
                if pct != last_pct and pct % 5 == 0:
                    last_pct = pct
                    _log(f"  {dest.name}: {pct}% ({done / 1e9:.2f}/{total / 1e9:.2f} GB)")
    tmp.replace(dest)


def _ensure_gguf(gguf_dir: Path, skip: bool) -> None:
    if skip:
        _log("Skipping GGUF model download.")
        return
    _log(f"GGUF weights -> {gguf_dir}")
    for name, expected in GGUF_FILES.items():
        dest = gguf_dir / name
        if dest.is_file() and _sha256(dest) == expected:
            _log(f"  {name}: already present, hash OK")
            continue
        url = f"https://huggingface.co/{GGUF_REPO}/resolve/main/{name}"
        _log(f"  downloading {name} …")
        _download(url, dest)
        actual = _sha256(dest)
        if actual != expected:
            dest.unlink(missing_ok=True)
            raise SystemExit(f"SHA-256 mismatch for {name}: {actual} != {expected}")
        _log(f"  {name}: hash OK ({dest.stat().st_size / 1e9:.2f} GB)")


def _ensure_llama(llama_dir: Path, variant: str, skip: bool) -> None:
    if skip:
        _log("Skipping llama.cpp runtime download.")
        return
    bin_dir = llama_dir / "bin"
    cli = bin_dir / ("llama-mtmd-cli.exe" if sys.platform == "win32" else "llama-mtmd-cli")
    if cli.is_file():
        _log(f"llama.cpp runtime already present: {cli}")
        return
    _log(f"llama.cpp {LLAMA_CPP_BUILD} ({variant}) -> {bin_dir}")
    with tempfile.TemporaryDirectory(prefix="darija_llama_") as tmp:
        tmp_path = Path(tmp)
        for zip_name in LLAMA_ZIPS[variant]:
            url = f"{LLAMA_RELEASE_BASE}/{zip_name}"
            zip_path = tmp_path / zip_name
            _log(f"  downloading {zip_name} …")
            _download(url, zip_path)
            _log(f"  extracting {zip_name} …")
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(bin_dir)
    if not cli.is_file():
        raise SystemExit(f"llama-mtmd-cli not found after extraction in {bin_dir}")
    _log(f"  runtime ready: {cli}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download MoulSot Q8_0 GGUF + llama.cpp runtime")
    parser.add_argument("--gguf-dir", default="", help="Target folder for the GGUF files (default: models/moulsot-q8)")
    parser.add_argument("--llama-dir", default="", help="Target folder for llama.cpp (default: models/llama.cpp)")
    parser.add_argument("--cpu", action="store_true", help="Download the CPU runtime instead of CUDA")
    parser.add_argument("--skip-model", action="store_true", help="Do not download the GGUF weights")
    parser.add_argument("--skip-llama", action="store_true", help="Do not download the llama.cpp runtime")
    args = parser.parse_args(argv)

    gguf_dir = Path(args.gguf_dir).expanduser() if args.gguf_dir else ROOT / "models" / "moulsot-q8"
    llama_dir = Path(args.llama_dir).expanduser() if args.llama_dir else ROOT / "models" / "llama.cpp"
    variant = "cpu" if args.cpu else "cuda"

    _ensure_gguf(gguf_dir, args.skip_model)
    _ensure_llama(llama_dir, variant, args.skip_llama)

    _log("")
    _log("Done. The app auto-detects these locations; or set them in Settings.")
    _log(f"  GGUF model folder : {gguf_dir}")
    _log(f"  llama.cpp folder  : {llama_dir / 'bin'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
