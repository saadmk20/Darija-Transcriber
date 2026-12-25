"""Pinned GGUF model pairs and hardware recommendations."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import os

import psutil


@dataclass(frozen=True)
class ModelFile:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ModelPreset:
    key: str
    name: str
    family: str
    repo: str
    revision: str
    model: ModelFile
    projector: ModelFile
    description: str

    @property
    def size(self):
        return self.model.size + self.projector.size

    def folder(self, root: str | Path) -> Path:
        return Path(root) / self.key


R06 = 'fihriaLab/fihrIA-ASR-0.6B-GGUF'
R17 = 'fihriaLab/fihrIA-ASR-1.7B-GGUF'
V06 = '9214202587e33a5d26772567df96ab529b5e5343'
V17 = '954aa95cfc17651e02970357950528c01bfc7fb6'
P06 = ModelFile('mmproj-fihria-asr-0.6b-BF16.gguf', 378575520, '2391de296c0ae41d578a3eb9f946e81c245ea52043d9edbb0cb1075e5095ef35')
P17 = ModelFile('mmproj-fihria-asr-1.7b-BF16.gguf', 641773952, '63be5803069b43c290e03b78833e81c2343c75cde5969c6370b826a3341fd65a')
CATALOG = {p.key: p for p in (
    ModelPreset('fihria-06-q4', 'fihrIA 0.6B Q4', 'fihria', R06, V06,
        ModelFile('fihria-asr-0.6b-Q4_K_M.gguf', 342106720, '1d73087f5eb6089dd232dcd4e5678871ea1344529b462e76b9d206c1f38b2e8d'), P06,
        'Small, fast Darija model for CPU and low-memory machines.'),
    ModelPreset('fihria-06-bf16', 'fihrIA 0.6B BF16', 'fihria', R06, V06,
        ModelFile('fihria-asr-0.6b-BF16.gguf', 1067557664, 'ea3cea001647c50faa7d76b004531e49dd13d3305005163e98e282e55b8d2808'), P06,
        'Small model at higher precision, with more memory and disk use than Q4.'),
    ModelPreset('fihria-17-q4', 'fihrIA 1.7B Q4', 'fihria', R17, V17,
        ModelFile('fihria-asr-1.7b-Q4_K_M.gguf', 999944608, 'f7cd488acee8dc3379bf51dedae0e698a7388b44d94e3b327ed22fd839b3850e'), P17,
        'Larger Darija model with a good quality and memory balance.'),
    ModelPreset('fihria-17-bf16', 'fihrIA 1.7B BF16', 'fihria', R17, V17,
        ModelFile('fihria-asr-1.7b-BF16.gguf', 3187831584, 'a7b9f585b374b92a5f24fec5ab9b5aa7e5bd5fc71f9edb454db2142b5223bc67'), P17,
        'Higher-precision 1.7B model for machines with ample memory.'),
    ModelPreset('moulsot-q8', 'MoulSot v0.3 Q8', 'moulsot', 'mradermacher/moulsot.v0.3-GGUF', 'b2e4c406f2e0166c927025501c957b2ccc7cb724',
        ModelFile('moulsot.v0.3.Q8_0.gguf', 1834423296, '540763b4bdf10dbb63dc04ff5060e9e9a56f9a4f14d742bf7bc98b20ea82ce56'),
        ModelFile('moulsot.v0.3.mmproj-Q8_0.gguf', 355709984, 'd530672efeaee3a0dad721334019e9155d2cea6184eeb126834fa6df2a8aa26c'),
        'MoulSot Moroccan Arabic model in 8-bit GGUF format, useful for comparison.'),
)}


@dataclass(frozen=True)
class Hardware:
    cpu: str
    cores: int
    ram: int
    available_ram: int
    gpu: str
    vram: int
    free_disk: int


def scan_hardware(directory: str | Path) -> Hardware:
    import platform
    folder = Path(directory).expanduser().resolve()
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    gpu, vram = '', 0
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=4, check=True,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        devices = [line.rsplit(',', 1) for line in result.stdout.splitlines() if ',' in line]
        if devices:
            name, memory = max(devices, key=lambda pair: int(pair[1].strip()))
            gpu, vram = name.strip(), int(memory.strip()) * 1024**2
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    memory = psutil.virtual_memory()
    return Hardware(platform.processor() or platform.machine(), os.cpu_count() or 1,
                    memory.total, memory.available, gpu, vram, shutil.disk_usage(folder).free)


def recommend(hw: Hardware) -> str:
    gib = 1024**3
    # Conservative estimates include runtime and cache headroom.
    if hw.available_ram >= 6 * gib and (hw.vram >= 4 * gib or hw.available_ram >= 10 * gib):
        return 'fihria-17-q4'
    return 'fihria-06-q4'


def installed(preset: ModelPreset, root: str | Path) -> bool:
    try:
        return all((preset.folder(root) / f.name).stat().st_size == f.size for f in (preset.model, preset.projector))
    except OSError:
        return False
