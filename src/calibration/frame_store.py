"""Read-only, identity-checked calibration sidecars for Tactical Analytics."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from src.calibration.frame_contract import CONVENTION, validate_record
from src.storage.cache import BoundedCache, file_version


class CalibrationStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.cache = BoundedCache(8)
        self.identities = BoundedCache(8)

    def path(self, key):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError("Invalid analysis key")
        return self.root / "data/tactical/calibration" / (key + ".json")

    def version(self, key):
        path = self.path(key)
        return file_version(path) if path.exists() else None

    def get(self, key, frame, video, metadata, geometry, shot=None):
        path = self.path(key)
        version = self.version(key)
        if version is None:
            return None
        data = self.cache.get(version)
        if data is None:
            try:
                data = json.loads(path.read_bytes())
            except (ValueError, OSError):
                return {"accepted": False, "reason": "Unreadable calibration sidecar"}
            self.cache.put(version, data, path.stat().st_size * 8)
        rejected = {
            "accepted": False,
            "reason": "Calibration sidecar identity mismatch",
        }
        if not isinstance(data, dict):
            return rejected
        if (
            data.get("schema_version") != 2
            or data.get("coordinate_convention") != CONVENTION
        ):
            return rejected
        identity_key = file_version(video)
        digest = self.identities.get(identity_key)
        if digest is None:
            with video.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            self.identities.put(identity_key, digest)
        if not isinstance(data.get("records"), dict) or not isinstance(
            data.get("reviews", {}), dict
        ):
            return rejected
        record = data["records"].get(str(frame))
        if not isinstance(record, dict):
            return {
                "accepted": False,
                "reason": "No calibration record for source frame",
            }
        if (
            record.get("source_sha256") != digest
            or data.get("source_sha256") != digest
            or record.get("frame") != frame
            or record.get("image_size") != [metadata["width"], metadata["height"]]
            or record.get("geometry")
            != {k: geometry[k] for k in ("sport", "length", "width")}
            or not isinstance(record.get("timestamp"), (int, float))
            or not np.isfinite(record["timestamp"])
            or abs(record["timestamp"] - frame / metadata["fps"]) > 1e-6
            or shot is not None
            and record.get("shot") != shot
        ):
            return rejected
        review = data.get("reviews", {}).get(str(frame))
        result = validate_record(record, review)
        return {
            **result,
            "record": record,
            "inverse": record.get("pitch_to_image") if result["accepted"] else None,
            "source": str(path.relative_to(self.root)),
            "matrix": np.asarray(record["image_to_pitch"])
            if result["accepted"]
            else None,
        }
