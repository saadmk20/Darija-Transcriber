"""Durable per-project transcription checkpoints."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from app.data.database import Database
from app.engine.asr_interface import ASRResult
from app.models.transcript import TranscriptSegment


def source_fingerprint(path: str | Path) -> str:
    """Hash the source bytes so replaced files cannot reuse old checkpoints."""
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class CheckpointMismatchError(ValueError):
    pass


class CheckpointStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    def status(self, project_id: str) -> str | None:
        with self.db.lock:
            row = self.db.connection.execute(
                "SELECT status FROM transcription_runs WHERE project_id=?", (project_id,)
            ).fetchone()
        return row[0] if row else None

    def running_ids(self) -> set[str]:
        with self.db.lock:
            return {row[0] for row in self.db.connection.execute(
                "SELECT project_id FROM transcription_runs WHERE status='running'"
            )}

    def begin(self, project_id: str, fingerprint: str, signature: str) -> None:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM transcription_runs WHERE project_id=?", (project_id,)).fetchone()
            if row and row["status"] == "running":
                if row["source_fingerprint"] != fingerprint or row["settings_signature"] != signature:
                    raise CheckpointMismatchError("The recording or model settings changed. Start over to use the new settings.")
                return
            conn.execute("DELETE FROM transcription_runs WHERE project_id=?", (project_id,))
            conn.execute("INSERT INTO transcription_runs VALUES (?, ?, ?, 'running')",
                         (project_id, fingerprint, signature))

    def reset(self, project_id: str) -> None:
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM transcription_runs WHERE project_id=?", (project_id,))

    def get(self, project_id: str, index: int, start: float, end: float) -> ASRResult | None:
        with self.db.lock:
            row = self.db.connection.execute(
                "SELECT * FROM transcription_chunks WHERE project_id=? AND chunk_index=?", (project_id, index)
            ).fetchone()
        if not row:
            return None
        if abs(row["start_seconds"] - start) > 0.00001 or abs(row["end_seconds"] - end) > 0.00001:
            raise CheckpointMismatchError("Audio chunk boundaries changed. Start over to continue.")
        data = json.loads(row["result_json"])
        data["segments"] = [TranscriptSegment.from_dict(s) for s in data.get("segments", [])]
        return ASRResult(**data)

    def put(self, project_id: str, index: int, start: float, end: float, result: ASRResult) -> None:
        payload = json.dumps(asdict(result), ensure_ascii=False, default=str)
        with self.db.transaction() as conn:
            conn.execute("INSERT OR REPLACE INTO transcription_chunks VALUES (?, ?, ?, ?, ?)",
                         (project_id, index, start, end, payload))

    def finish(self, project_id: str) -> None:
        with self.db.transaction() as conn:
            conn.execute("UPDATE transcription_runs SET status='complete' WHERE project_id=?", (project_id,))
