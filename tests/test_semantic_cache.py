"""Verify warm-cache semantic inference needs neither GPU nor model loading."""

import hashlib
import json
import sys

import numpy as np

from src.calibration.semantic_backend import SemanticBackend


def test_cached_prediction_skips_model_loading_and_registers_geometry_source(tmp_path):
    source = tmp_path / "reviewed_source"
    source.mkdir()
    backend = SemanticBackend(tmp_path, source=source)
    backend.identity = "fixture"
    image = np.zeros((10, 10, 3), np.uint8)
    digest = hashlib.sha256(image.tobytes() + str(image.shape).encode()).hexdigest()
    target = tmp_path / f"{digest}_fixture_pnl_sv_v1.json"
    target.write_text(json.dumps({"calibration": None, "status": "cached"}))
    backend._load = lambda: (_ for _ in ()).throw(AssertionError("Must reuse cached inference"))
    try:
        assert backend.predict(image)["status"] == "cached"
        assert str(source.resolve()) in sys.path
    finally:
        sys.path.remove(str(source.resolve()))


def test_numeric_detector_device_is_converted_for_torch(tmp_path):
    backend = SemanticBackend(tmp_path, source=tmp_path, device="0")
    assert backend.device == "cuda:0"
    sys.path.remove(str(tmp_path.resolve()))
