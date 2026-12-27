"""Bounded file ingestion and real preflight. Does not launch an analysis job."""

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

MAX_UPLOAD_BYTES = 2 * 1024**3


class UploadError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class UploadStore:
    def __init__(self, root, max_bytes=MAX_UPLOAD_BYTES):
        self.root = Path(root).resolve()
        self.max_bytes = max_bytes

    def receive(self, stream, length, filename, sport):
        if sport not in {"football", "futsal"}:
            raise UploadError("Choose football or futsal")
        if type(length) is not int or length <= 0:
            raise UploadError("A positive Content-Length is required", 411)
        if length > self.max_bytes:
            raise UploadError("File exceeds configured upload limit", 413)
        self.root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(self.root).free < length + 100 * 1024**2:
            raise UploadError("Insufficient free disk space", 507)
        key = uuid4().hex
        folder = self.root / key
        folder.mkdir()
        display = Path(filename.replace("\\", "/")).name[:200] or "video"
        extension = Path(display).suffix.lower()
        if extension not in {".mp4", ".mov", ".avi", ".webm", ".mkv", ".m4v"}:
            extension = ".bin"
        partial = folder / "source.partial"
        dest = folder / ("source" + extension)
        record = {
            "upload_id": key,
            "filename": display,
            "sport": sport,
            "bytes_expected": length,
            "created_utc": datetime.now(UTC).isoformat(),
            "status": "receiving",
        }

        def save():
            temp = folder / ("manifest." + uuid4().hex + ".tmp")
            with temp.open("x", encoding="utf8") as f:
                json.dump(record, f, indent=2)
            temp.replace(folder / "manifest.json")

        save()
        received = 0
        try:
            with partial.open("xb") as output:
                while received < length:
                    chunk = stream.read(min(1024**2, length - received))
                    if not chunk:
                        raise UploadError("Upload ended before declared length")
                    output.write(chunk)
                    received += len(chunk)
            partial.rename(dest)
            record.update(status="inspecting", bytes_received=received)
            save()
            from src.analysis_preflight import inspect_video

            preflight = inspect_video(dest)
            record.update(
                status="ready_for_configuration"
                if preflight["can_attempt"]
                else "inspection_failed",
                preflight=preflight,
            )
            save()
            return record
        except (ValueError, OSError) as error:
            record.update(status="failed", bytes_received=received, error=str(error))
            save()
            if isinstance(error, UploadError):
                raise
            raise UploadError(
                "Video inspection failed. Uploaded bytes are preserved for review."
            ) from error
