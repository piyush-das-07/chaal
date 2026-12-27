"""Exercise semantic initialization and withholding without loading a model."""

import sys
from types import SimpleNamespace

import numpy as np

import src.calibration.adaptive_pipeline as adaptive
from src.calibration.adaptive_pipeline import AdaptivePipeline
from src.calibration.playing_area import make_playing_area


def test_semantic_anchor_initializes_and_failed_fit_withholds(monkeypatch):
    worlds = [[10, 10], [40, 10], [10, 40], [40, 40]]
    monkeypatch.setitem(sys.modules, "utils.utils_calib",
                        SimpleNamespace(keypoint_world_coords_2D=worlds))

    class Backend:
        failed = False

        def predict(self, image):
            return {
                "calibration": None if self.failed else {"homography": np.eye(3)},
                "keypoints_normalized": {} if self.failed else {
                    i+1: {"x": x/100, "y": y/100} for i, (x, y) in enumerate(worlds)
                },
            }

    backend = Backend()
    pipeline = AdaptivePipeline(make_playing_area(), backend, interval=1)
    image = np.zeros((100, 100, 3), np.uint8)
    first = pipeline.map_frame_points(image, [[20, 20]])
    assert first.reliable and first.motion_method == "semantic"
    np.testing.assert_allclose(first.pitch_points, [[20, 20]])
    backend.failed = True
    result = pipeline.map_frame_points(image, [[20, 20]])
    assert not result.reliable and result.pitch_points is None


def setup_policy(monkeypatch, policy, interval=3, maximum=4):
    worlds = [[10, 10], [40, 10], [10, 40], [40, 40]]
    monkeypatch.setitem(sys.modules, "utils.utils_calib",
                        SimpleNamespace(keypoint_world_coords_2D=worlds))

    class Backend:
        calls = 0

        def predict(self, frame):
            self.calls += 1
            return {"calibration": {"homography": np.eye(3)}, "keypoints_normalized": {
                i + 1: {"x": x / 100, "y": y / 100} for i, (x, y) in enumerate(worlds)}}

    backend = Backend()
    monkeypatch.setattr(adaptive, "registration_candidates", lambda *args, **kwargs:
                        ({"whole_frame": np.eye(3), "turf": np.eye(3)}, {}))
    return AdaptivePipeline(make_playing_area(), backend, interval=interval,
                            refresh_policy=policy, max_anchor_age=maximum), backend


def test_fixed_schedule_withholds_disagreement_until_scheduled_refresh(monkeypatch):
    pipeline, backend = setup_policy(monkeypatch, "fixed")
    image = np.zeros((100, 100, 3), np.uint8)
    assert pipeline.map_frame_points(image, [[20, 20]]).reliable
    shifted = np.eye(3)
    shifted[0, 2] = 10
    monkeypatch.setattr(adaptive, "registration_candidates", lambda *args, **kwargs:
                        ({"whole_frame": np.eye(3), "turf": shifted}, {}))
    assert not pipeline.map_frame_points(image, [[20, 20]]).reliable
    assert not pipeline.map_frame_points(image, [[20, 20]]).reliable
    assert backend.calls == 1
    assert pipeline.map_frame_points(image, [[20, 20]]).reliable
    assert backend.calls == 2


def test_event_policy_has_a_hard_anchor_age_limit(monkeypatch):
    pipeline, backend = setup_policy(monkeypatch, "event", interval=2, maximum=4)
    image = np.zeros((100, 100, 3), np.uint8)
    for _ in range(4):
        assert pipeline.map_frame_points(image, [[20, 20]]).reliable
    assert backend.calls == 1
    assert pipeline.map_frame_points(image, [[20, 20]]).reliable
    assert backend.calls == 2
    assert pipeline.last_diagnostics["refresh_reasons"] == ["maximum_anchor_age"]


def test_failed_initialization_retry_gap_withholds_coordinates(monkeypatch):
    pipeline, backend = setup_policy(monkeypatch, "adaptive")
    pipeline.minimum_refresh_gap = 3
    pipeline.last_refresh_index = -3
    backend.predict = lambda frame: {"calibration": None, "keypoints_normalized": {}}
    image = np.zeros((100, 100, 3), np.uint8)
    assert not pipeline.map_frame_points(image, [[20, 20]]).reliable
    assert not pipeline.map_frame_points(image, [[20, 20]]).reliable
    assert pipeline.last_diagnostics["semantic_refresh"] is False
    assert pipeline.last_refresh_index == 0
    assert not pipeline.map_frame_points(image, [[20, 20]]).reliable
    assert not pipeline.map_frame_points(image, [[20, 20]]).reliable
    assert pipeline.last_refresh_index == 3
