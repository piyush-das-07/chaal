from types import SimpleNamespace

import numpy as np

import src.calibration.hybrid_registration as module


def test_registration_transform_returns_to_native_pixels(monkeypatch):
    class Estimator:
        def __init__(self, **kwargs):
            pass

        def estimate(self, first, second):
            assert first.shape == second.shape == (50, 100, 3)
            return SimpleNamespace(
                reliable=True,
                homography=np.array([[1, 0, 5], [0, 1, -3], [0, 0, 1.0]]),
                matches=30,
                inliers=30,
                inlier_ratio=1,
                reason="test",
            )

    monkeypatch.setattr(module, "CameraMotionEstimator", Estimator)
    image = np.zeros((100, 200, 3), np.uint8)
    candidates, _ = module.registration_candidates(
        image, image, np.eye(3), maximum_width=100
    )
    for matrix in candidates.values():
        np.testing.assert_allclose(matrix, [[1, 0, 10], [0, 1, -6], [0, 0, 1]])
