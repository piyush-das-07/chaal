"""Verify cut invalidation, successful re-anchoring and safe failed fits."""

import numpy as np
import pytest

from src.calibration.calibration_pipeline import CalibrationPipeline
from src.calibration.camera_motion import CameraMotionResult
from src.calibration.incremental_camera_motion import IncrementalCameraMotionEstimator
from src.calibration.turf_mask import turf_feature_mask
from src.video.shot_cut_detector import ShotCutDetector


class IdentityMotion:
    def __init__(self):
        self.calls = 0

    def estimate(self, previous, current):
        self.calls += 1
        return CameraMotionResult(np.eye(3), 20, 20, 1.0, True, "identity")


def test_cut_stays_invalid_until_successful_calibration():
    estimator = IdentityMotion()
    motion = IncrementalCameraMotionEstimator(estimator, cut_detector=ShotCutDetector())
    pipeline = CalibrationPipeline(motion_estimator=motion)
    first = np.zeros((90, 160, 3), dtype=np.uint8)
    second = np.full_like(first, 255)
    image_points = [[10, 10], [100, 10], [10, 60], [100, 60]]
    names = ["top_left_corner", "top_right_corner", "bottom_left_corner", "bottom_right_corner"]
    pipeline.calibrate_reference(first, image_points, names)
    assert pipeline.map_frame_points(first.copy(), [[55, 35]]).reliable

    for frame in (second, second, first):
        result = pipeline.map_frame_points(frame, [[55, 35]])
        assert not result.reliable and result.pitch_points is None
    assert estimator.calls == 1
    with pytest.raises(ValueError):
        pipeline.calibrate_reference(second, image_points[:2], names[:2])
    assert not pipeline.map_frame_points(second, [[55, 35]]).reliable

    pipeline.calibrate_reference(second, image_points, names)
    result = pipeline.map_frame_points(second, [[55, 35]])
    assert result.reliable
    np.testing.assert_allclose(result.pitch_points, [[0, 0]], atol=1e-4)
    assert estimator.calls == 2


def test_turf_mask_retains_narrow_paint_but_excludes_distant_background():
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    frame[50:350, 50:550] = (30, 120, 35)
    frame[160:162, 100:500] = 255
    mask = turf_feature_mask(frame)
    assert mask.dtype == np.uint8
    assert mask[160, 300] == 255
    assert mask[20, 300] == 0


def test_periodic_registration_replaces_the_chain_and_can_fall_back():
    class PairMotion:
        def estimate(self, previous, current):
            values = {
                (0, 1): (3, 20), (0, 2): (5, 40), (2, 3): (2, 20),
                (0, 4): (99, 20), (3, 4): (2, 20),
            }
            dx, inliers = values[int(previous[0, 0]), int(current[0, 0])]
            matrix = np.eye(3)
            matrix[0, 2] = dx
            return CameraMotionResult(matrix, inliers, inliers, 1.0, True, "translation")

    motion = IncrementalCameraMotionEstimator(PairMotion(), reanchor_interval=2)
    motion.initialize(np.zeros((20, 20), dtype=np.uint8))
    outputs = [motion.update(np.full((20, 20), i, dtype=np.uint8)) for i in range(1, 5)]
    assert [result.method for result in outputs] == [
        "incremental", "direct_reference", "incremental", "incremental",
    ]
    assert [result.homography_to_reference[0, 2] for result in outputs] == [3, 5, 7, 9]
