"""Reuse shared role-model detections with exact source-frame verification."""

import hashlib
import json
from pathlib import Path

from src.detection.ball_detector import BallCandidate


class RecordedBallDetector:
    def __init__(self, directory, first_frame=0):
        self.directory = Path(directory)
        self.index = first_frame

    def detect(self, image):
        path = self.directory / f"{self.index:06d}.json"
        record = json.loads(path.read_bytes())
        if (
            record["frame"] != self.index
            or hashlib.sha256(image.tobytes()).hexdigest() != record["image_sha256"]
        ):
            raise ValueError("Shared detections do not match the requested frame")
        names = record["class_names"]
        ball_classes = {
            int(k)
            for k, v in names.items()
            if v.lower() in {"ball", "football", "soccer ball", "sports ball"}
        }
        if not ball_classes:
            raise ValueError("Shared model has no ball class")
        candidates = [
            BallCandidate(tuple(row["xyxy"]), row["confidence"], "shared_role")
            for row in record["predictions"]
            if row["class_id"] in ball_classes
        ]
        self.index += 1
        return sorted(candidates, key=lambda row: row.confidence, reverse=True)
