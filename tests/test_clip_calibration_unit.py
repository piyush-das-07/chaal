"""Exercise mapping and rejection without media or model inference."""

import numpy as np
import pytest

from experiments.validate_calibration import measure_errors
from src.calibration.calibration_pipeline import CalibrationPipeline
from src.calibration.camera_motion import CameraMotionResult
from src.calibration.pitch_geometry import SoccerPitch
from src.tracking.map_player_clip import map_observations


class ScriptedMotion:
    """Return known transforms while recording which frames were matched."""

    def __init__(self, *results):
        self.results = iter(results)
        self.pairs = []

    def estimate(self, previous, current):
        self.pairs.append((previous[0, 0], current[0, 0]))
        return next(self.results)


def translation(offset):
    return np.array([[1.0, 0, offset], [0, 1, 0], [0, 0, 1]])


def accepted(matrix):
    return CameraMotionResult(matrix, 20, 20, 1.0, True, "Accepted")


def configured_pipeline(estimator):
    pipeline = CalibrationPipeline()
    pipeline.reference_calibrated = True
    pipeline.calibrator.transformer.matrix = np.eye(3)
    pipeline.motion_estimator.estimator = estimator
    pipeline.motion_estimator.initialize(np.zeros((80, 80), dtype=np.uint8))
    return pipeline


def test_empty_frame_advances_calibration_and_composes_motion():
    estimator = ScriptedMotion(accepted(translation(3)), accepted(translation(4)))
    pipeline = configured_pipeline(estimator)
    assert not map_observations(pipeline, np.full((80, 80), 1), [], [], [], 1, 30)
    rows = map_observations(
        pipeline, np.full((80, 80), 2), [[6, 3, 10, 11]], [9], [0.8], 2, 30
    )
    assert (rows[0]["pitch_x"], rows[0]["pitch_y"]) == pytest.approx((15.0, 10.0))
    assert rows[0]["track_id"] == 9
    assert estimator.pairs == [(0, 1), (1, 2)]


def test_rejected_update_blanks_output_and_matches_last_accepted_frame():
    rejected = CameraMotionResult(None, 5, 0, 0.0, False, "Too few matches")
    estimator = ScriptedMotion(rejected, accepted(translation(5)))
    pipeline = configured_pipeline(estimator)
    bad = map_observations(
        pipeline, np.full((80, 80), 1), [[6, 3, 10, 11]], [9], [0.8], 1, 30
    )[0]
    assert bad["pitch_x"] is None and bad["pitch_y"] is None
    assert not bad["calibration_reliable"]
    good = map_observations(
        pipeline, np.full((80, 80), 2), [[6, 3, 10, 11]], [9], [0.8], 2, 30
    )[0]
    assert good["pitch_x"] == pytest.approx(13.0)
    assert estimator.pairs == [(0, 1), (0, 2)]


def test_projective_horizon_does_not_become_a_midfield_observation():
    homography = np.eye(3)
    homography[2, 0] = -0.125
    pipeline = configured_pipeline(ScriptedMotion(accepted(homography)))
    result = pipeline.map_frame_points(np.ones((80, 80)), [[8, 10]])
    assert not result.reliable
    assert result.pitch_points is None


def test_landmark_errors_use_euclidean_distance_and_model_coordinates():
    positions = [[3, 4], [52.5, -34]]
    result = measure_errors(
        {"center": [10, 20], "top_right_corner": [30, 40]}, positions, SoccerPitch()
    )
    assert result["mean_error_metres"] == pytest.approx(2.5)
    assert result["max_error_metres"] == pytest.approx(5.0)
