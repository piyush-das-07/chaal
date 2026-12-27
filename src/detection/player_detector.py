"""Reusable YOLO-based player detection."""

from pathlib import Path

import torch
from ultralytics import YOLO


class PlayerDetector:
    """Detect football players in individual video frames."""

    def __init__(
        self,
        model_path="models/yolo11n.pt",
        confidence=0.10,
        image_size=960,
        device=None,
    ):
        # Check that the model file exists.
        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"YOLO model not found: {model_path}"
            )

        # Automatically select GPU or CPU.
        if device is None:
            device = 0 if torch.cuda.is_available() else "cpu"

        self.device = device
        self.confidence = confidence
        self.image_size = image_size

        # Load the trained YOLO model.
        self.model = YOLO(str(model_path))

    def detect(self, frame):
        """Return player detections from one video frame."""

        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty.")

        # Run YOLO on the supplied frame.
        result = self.model.predict(
            source=frame,
            conf=self.confidence,
            imgsz=self.image_size,
            classes=[0],
            device=self.device,
            verbose=False,
        )[0]

        detections = []

        # Convert YOLO output into simple Python dictionaries.
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()

            for box, confidence in zip(boxes, confidences):
                x1, y1, x2, y2 = box.tolist()

                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": float(confidence),
                })

        return detections