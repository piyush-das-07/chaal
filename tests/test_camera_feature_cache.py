"""Exact-content ORB reuse must preserve matches and invalidate changed inputs."""

import cv2
import numpy as np

from src.calibration.camera_motion import CameraMotionEstimator


def test_feature_reuse_preserves_homography_and_mask_updates():
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    current = cv2.warpAffine(image, np.float32([[1, 0, 3], [0, 1, 2]]), (320, 240))
    estimator = CameraMotionEstimator()
    cv2.setRNGSeed(42)
    first = estimator.estimate(image, current)
    cv2.setRNGSeed(42)
    second = estimator.estimate(image.copy(), current.copy())
    assert first.reliable and second.reliable
    assert np.array_equal(first.homography, second.homography)
    assert first.matches == second.matches
    assert estimator.feature_cache.info()["hits"] == 2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.full(gray.shape, 255, np.uint8)
    estimator._features(gray, mask)
    before = estimator.feature_cache.info()["misses"]
    mask[:] = 0
    assert estimator._features(gray, mask)[1] is None
    assert estimator.feature_cache.info()["misses"] == before + 1


def test_orb_parameter_and_mutated_image_invalidate():
    gray = np.random.default_rng(7).integers(0, 256, (160, 200), dtype=np.uint8)
    estimator = CameraMotionEstimator()
    estimator._features(gray, None)
    estimator.orb.setMaxFeatures(100)
    estimator._features(gray, None)
    gray[0, 0] ^= 255
    estimator._features(gray, None)
    assert estimator.feature_cache.info()["misses"] == 3
