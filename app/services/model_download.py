"""Resumable, checksum-verified downloads and imports for pinned model pairs."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import urllib.request

from app.services.model_catalog import ModelPreset, ModelFile


class DownloadPaused(Exception):
    pass


def verify_file(path: Path, spec: ModelFile) -> bool:
    if not path.is_file() or path.stat().st_size != spec.size:
        return False
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest() == spec.sha256


def install_model(preset: ModelPreset, root: Path, *, source: Path | None = None, progress=None, stop=None):
    folder = preset.folder(root)
    folder.mkdir(parents=True, exist_ok=True)
    completed = 0
    for spec in (preset.model, preset.projector):
        target = folder / spec.name
        if verify_file(target, spec):
            completed += spec.size
            if progress:
                progress(completed / preset.size)
            continue
        partial = folder / (spec.name + '.part')
        if source is not None:
            local = source / spec.name
            if not verify_file(local, spec):
                raise ValueError(f'Missing or invalid file: {local}')
            stream = local.open('rb')
            offset, mode = 0, 'wb'
        else:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset >= spec.size:
                offset = 0
            url = f'https://huggingface.co/{preset.repo}/resolve/{preset.revision}/{spec.name}'
            request = urllib.request.Request(url, headers={'Range': f'bytes={offset}-'} if offset else {})
            stream = urllib.request.urlopen(request, timeout=30)
            if offset and getattr(stream, 'status', 200) != 206:
                offset = 0
            if offset and not stream.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                stream.close()
                raise ValueError('The server returned an unexpected byte range.')
            mode = 'ab' if offset else 'wb'
        with stream, partial.open(mode) as output:
            count = offset
            while block := stream.read(1024 * 1024):
                if stop and stop.is_set():
                    raise DownloadPaused('Download paused. You can resume later.')
                count += len(block)
                if count > spec.size:
                    raise ValueError('Downloaded file exceeds its expected size.')
                output.write(block)
                if progress:
                    progress((completed + count) / preset.size)
        if not verify_file(partial, spec):
            partial.unlink(missing_ok=True)
            raise ValueError(f'Checksum failed for {spec.name}. Retry the download.')
        os.replace(partial, target)
        completed += spec.size
    return folder
