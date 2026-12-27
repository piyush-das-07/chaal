import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ultralytics.engine.results import Results

from src.detection.recorded_ball_detector import RecordedBallDetector
from src.tracking.detection_cache import DetectionRecorder


def test_people_filtered_after_all_class_recording(tmp_path):
    weights = tmp_path / "weights"
    weights.write_bytes(b"local test identity")
    image = np.zeros((100, 100, 3), np.uint8)
    boxes = torch.tensor([[10, 10, 20, 20, 0.8, 0], [30, 30, 50, 90, 0.9, 2]])
    result = Results(image, "frame", {0: "ball", 2: "player"}, boxes=boxes)
    result.feats = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    recorder = DetectionRecorder(weights, tmp_path / "cache", tracking_classes=[2])
    recorder.frame_index = 7
    recorder(SimpleNamespace(results=[result], args=None))
    assert result.boxes.cls.tolist() == [2]
    assert result.feats.tolist() == [[3.0, 4.0]]
    record = json.loads((tmp_path / "cache/000007.json").read_bytes())
    assert len(record["predictions"]) == 2
    assert record["image_sha256"] == hashlib.sha256(image.tobytes()).hexdigest()
    detector = RecordedBallDetector(tmp_path / "cache", 7)
    candidates = detector.detect(image)
    assert len(candidates) == 1 and candidates[0].center == (15, 15)
    with pytest.raises(ValueError):
        RecordedBallDetector(tmp_path / "cache", 7).detect(image + 1)
