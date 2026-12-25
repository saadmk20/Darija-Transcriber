#!/usr/bin/env python
"""Check the Windows transcription environment (Python, PyTorch/CUDA, qwen-asr, FFmpeg, model cache).

Usage:
    python scripts/check_environment.py
    python scripts/check_environment.py --download-model
    python scripts/check_environment.py --json
    python scripts/check_environment.py --require-model
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import (  # noqa: E402
    APP_VERSION,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    AppPaths,
)
from app.engine.media_extract import (  # noqa: E402
    ffmpeg_version,
    find_ffmpeg_info,
)
from app.engine.llamacpp_engine import find_gguf_files, find_llama_cli  # noqa: E402
from app.engine.moulsot_engine import find_cached_model_path  # noqa: E402

PACKAGES = [
    "torch",
    "torchaudio",
    "qwen-asr",
    "transformers",
    "huggingface_hub",
    "PySide6",
    "soundfile",
    "numpy",
    "psutil",
    "pytest",
]


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _free_gb(path: Path) -> float | None:
    try:
        target = path if path.exists() else path.parent
        while not target.exists() and target != target.parent:
            target = target.parent
        return round(shutil.disk_usage(target).free / 1e9, 1)
    except OSError:
        return None


def run_checks(download_model: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def add(status: str, name: str, detail: str) -> None:
        checks.append({"status": status, "name": name, "detail": detail})

    # --- Python ----------------------------------------------------------
    py = sys.version_info
    py_str = f"{py.major}.{py.minor}.{py.micro}"
    if (py.major, py.minor) == (3, 12) or (py.major, py.minor) == (3, 11):
        add("OK", "Python", f"{py_str} ({sys.executable})")
    elif py >= (3, 9):
        add("WARN", "Python", f"{py_str} — tested versions are 3.11/3.12 (qwen-asr requires >=3.9)")
    else:
        add("FAIL", "Python", f"{py_str} — install Python 3.11 or 3.12")

    # --- Packages --------------------------------------------------------
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        version = _pkg_version(name)
        versions[name] = version
        if version is None:
            if name in ("pytest",):
                add("WARN", f"Package {name}", "not installed (optional for the app)")
            else:
                add("FAIL", f"Package {name}", "not installed")
        else:
            add("OK", f"Package {name}", version)

    # --- PyTorch / CUDA --------------------------------------------------
    info: dict[str, Any] = {"python": py_str, "versions": versions}
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda_build"] = torch.version.cuda
        cuda_available = bool(torch.cuda.is_available())
        info["cuda_available"] = cuda_available
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            name = torch.cuda.get_device_name(0)
            cap = f"{props.major}.{props.minor}"
            bf16 = bool(torch.cuda.is_bf16_supported())
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                mem = f"{free_b / 1e9:.2f} GB free / {total_b / 1e9:.2f} GB total"
            except Exception:
                mem = f"{props.total_memory / 1e9:.2f} GB total"
            info["gpu"] = {
                "name": name,
                "compute_capability": cap,
                "total_memory_gb": round(props.total_memory / 1e9, 2),
                "bf16_supported": bf16,
            }
            add("OK", "CUDA", f"available — {name}, capability {cap}, {mem}")
            add("OK" if bf16 else "WARN", "bfloat16", "supported" if bf16 else "not supported (FP16 will be used)")
        else:
            add(
                "WARN",
                "CUDA",
                f"not available (torch {torch.__version__}, cuda build {torch.version.cuda}). "
                "Install CUDA PyTorch from https://download.pytorch.org/whl/cu128 for GPU acceleration; "
                "CPU fallback will be very slow.",
            )

        try:
            import qwen_asr  # noqa: F401

            add("OK", "qwen_asr import", "imports successfully")
        except Exception as exc:  # pragma: no cover
            add("FAIL", "qwen_asr import", f"{type(exc).__name__}: {exc}")
        try:
            import PySide6  # noqa: F401

            add("OK", "PySide6 import", "imports successfully")
        except Exception as exc:  # pragma: no cover
            add("FAIL", "PySide6 import", f"{type(exc).__name__}: {exc}")
    except Exception as exc:
        add("FAIL", "PyTorch", f"import failed: {type(exc).__name__}: {exc}")

    # --- FFmpeg ----------------------------------------------------------
    paths = AppPaths.from_data_dir()
    info["data_dir"] = str(paths.data_dir)
    try:
        tools = find_ffmpeg_info(tools_dir=paths.tools_dir)
    except Exception:
        tools = None
    if tools is None:
        add(
            "FAIL",
            "FFmpeg",
            "not found. Install with `winget install Gyan.FFmpeg` or download from "
            "https://www.gyan.dev/ffmpeg/builds/ and add ffmpeg.exe/ffprobe.exe to PATH "
            f"(or place the build under {paths.tools_dir}).",
        )
    else:
        ver = ffmpeg_version(tools.ffmpeg)
        add("OK", "FFmpeg", f"{tools.ffmpeg} — {ver}")
        if tools.ffprobe is None:
            add("WARN", "FFprobe", "ffprobe.exe not found next to ffmpeg.exe; media probing will fail")
        else:
            add("OK", "FFprobe", str(tools.ffprobe))

    # --- Default engine: Q8 GGUF weights + llama.cpp runtime --------------
    gguf = find_gguf_files("", data_dir=paths.data_dir)
    if gguf is None:
        add(
            "WARN",
            "MoulSot Q8 GGUF (default engine)",
            "weights not found. Run `python scripts/download_gguf.py` (needs internet once) "
            "or set Settings → GGUF model folder. Expected: moulsot.v0.3.Q8_0.gguf + "
            "moulsot.v0.3.mmproj-Q8_0.gguf.",
        )
    else:
        size_gb = sum(f.stat().st_size for f in gguf[0].parent.glob("*.gguf")) / 1e9
        add("OK", "MoulSot Q8 GGUF (default engine)", f"{gguf[0].name} + {gguf[1].name} at {gguf[0].parent} (~{size_gb:.2f} GB)")
    llama = find_llama_cli("", data_dir=paths.data_dir)
    if llama is None:
        add(
            "WARN",
            "llama.cpp runtime",
            "llama-mtmd-cli not found. Run `python scripts/download_gguf.py` or set "
            "Settings → llama.cpp folder (needed for the default Q8 GGUF engine).",
        )
    else:
        add("OK", "llama.cpp runtime", str(llama[0]))
    info["gguf_files"] = [str(gguf[0]), str(gguf[1])] if gguf else None
    info["llama_cli"] = str(llama[0]) if llama else None

    # --- BF16 fallback model cache ---------------------------------------
    if download_model:
        try:
            from huggingface_hub import snapshot_download

            started = time.perf_counter()
            print(f"Downloading {DEFAULT_MODEL_ID} @ {DEFAULT_MODEL_REVISION} … (this can take several minutes)")
            snapshot_download(
                DEFAULT_MODEL_ID,
                revision=DEFAULT_MODEL_REVISION,
                allow_patterns=["*.json", "*.txt", "*.safetensors"],
            )
            add("OK", "Model download", f"completed in {time.perf_counter() - started:.1f}s")
        except Exception as exc:
            add("FAIL", "Model download", f"{type(exc).__name__}: {exc}")

    cached_path = find_cached_model_path(DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION)
    info["model_cached_path"] = cached_path
    if cached_path:
        total = 0
        for f in Path(cached_path).glob("*"):
            if f.is_file():
                total += f.stat().st_size
        add("OK", "MoulSot BF16 cache (fallback)", f"{DEFAULT_MODEL_ID} @ {DEFAULT_MODEL_REVISION[:12]} at {cached_path} ({total / 1e9:.2f} GB)")
    else:
        add(
            "WARN",
            "MoulSot BF16 cache (fallback)",
            f"{DEFAULT_MODEL_ID} @ {DEFAULT_MODEL_REVISION} not cached (only needed for the BF16 "
            "fallback backend). Run `python scripts/check_environment.py --download-model` or set a "
            "local model directory in Settings.",
        )

    # --- Disk ------------------------------------------------------------
    free = _free_gb(paths.data_dir)
    if free is not None:
        add("OK" if free > 2.0 else "WARN", "Disk space", f"{free} GB free on the app data drive ({paths.data_dir.parent})")
    info["free_disk_gb"] = free
    info["app_version"] = APP_VERSION
    info["model_id"] = DEFAULT_MODEL_ID
    info["model_revision"] = DEFAULT_MODEL_REVISION
    return checks, info


def main(argv: list[str] | None = None) -> int:
    _configure_stdout()
    parser = argparse.ArgumentParser(description="Check the Darija Transcription Studio environment")
    parser.add_argument("--download-model", action="store_true", help="Download the pinned MoulSot v0.3 snapshot")
    parser.add_argument("--require-model", action="store_true", help="Treat a missing model cache as a failure")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args(argv)

    checks, info = run_checks(download_model=args.download_model)
    if args.require_model:
        for check in checks:
            if check["name"] == "MoulSot model cache" and check["status"] == "WARN":
                check["status"] = "FAIL"

    failed = [c for c in checks if c["status"] == "FAIL"]
    if args.json:
        print(json.dumps({"checks": checks, "info": info, "ok": not failed, "failures": len(failed)}, ensure_ascii=False, indent=2))
    else:
        print(f"Darija Transcription Studio {APP_VERSION} — environment check")
        print("=" * 72)
        for check in checks:
            print(f"[{check['status']:4}] {check['name']}: {check['detail']}")
        print("=" * 72)
        print(f"Result: {len(checks) - len(failed)}/{len(checks)} checks ok, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
