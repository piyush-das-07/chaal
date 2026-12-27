"""Local YOLO ball detection with ranked image-space candidates."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class BallCandidate:
    xyxy: tuple[float, float, float, float]
    confidence: float
    detector_source: str = "specialist"

    @property
    def center(self) -> tuple[float, float]:
        left, top, right, bottom = self.xyxy
        return (left + right) / 2, (top + bottom) / 2


class BallDetector:
    """Read a local checkpoint and return each surviving ball candidate."""

    def __init__(
        self, weights: Path, *, image_size: int = 1280,
        confidence: float = 0.15, device: str | None = None,
    ):
        from ultralytics import YOLO

        if not weights.is_file():
            raise FileNotFoundError(f"Local ball checkpoint not found: {weights}")
        if image_size < 32 or not 0 < confidence <= 1:
            raise ValueError("Use a valid inference size and confidence in (0, 1].")
        self.model = YOLO(str(weights))
        if self.model.task != "detect":
            raise ValueError("The ball checkpoint must be a detection model.")
        self.classes = [
            class_id for class_id, name in self.model.names.items()
            if name.strip().lower() in {"ball", "sports ball", "football", "soccer ball"}
        ]
        if not self.classes:
            raise ValueError("Checkpoint has no recognized ball class.")
        self.image_size = image_size
        self.confidence = confidence
        self.device = device

    def detect(self, frame: np.ndarray) -> list[BallCandidate]:
        if frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
            raise ValueError("Expected a non-empty BGR image.")
        boxes = self.model.predict(
            frame, classes=self.classes, imgsz=self.image_size,
            conf=self.confidence, device=self.device, verbose=False,
        )[0].boxes
        if boxes is None:
            return []
        candidates = [
            BallCandidate(tuple(map(float, box)), float(score))
            for box, score in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), strict=True)
        ]
        return sorted(candidates, key=lambda candidate: candidate.confidence, reverse=True)
