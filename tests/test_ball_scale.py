"""Ground-plane scale invariants, perspective, assumptions and invalid geometry."""

from math import pi

import numpy as np
import pytest

from src.detection.ball_scale import ground_ball_scale


def estimate(matrix, point=(200, 200), **kwargs):
    return ground_ball_scale(matrix, point, calibration_usable=True,
                             ground_assumed=True, **kwargs)


def test_affine_scale_and_homography_normalization():
    matrix = np.diag([0.1, 0.1, 1.0])
    result = estimate(matrix)
    np.testing.assert_allclose(result["horizontal_diameter_pixels"], np.array([.68, .70])*10/pi)
    assert result == estimate(matrix * -7)
    assert result["sphere_height_pixels"] is None
    assert not result["hard_rejection_allowed"]


def test_perspective_scale_changes_with_location():
    # Synthetic camera: x=20*X/(1+.02*Y), y=20*Y/(1+.02*Y).
    inverse = np.array([[20., 0, 0], [0, 20., 0], [0, .02, 1]])
    matrix = np.linalg.inv(inverse)
    near = estimate(matrix, (400, 0))["horizontal_diameter_pixels"][0]
    far = estimate(matrix, (400/1.4, 400/1.4))["horizontal_diameter_pixels"][0]
    assert near > far > 0


def test_rejected_calibration_airborne_off_pitch_and_singular():
    assert not ground_ball_scale(None, None, calibration_usable=False,
                                 ground_assumed=True)["available"]
    assert not ground_ball_scale(None, None, calibration_usable=True,
                                 ground_assumed=False)["available"]
    assert not estimate(np.zeros((3, 3)))["available"]
    assert estimate(np.eye(3), (-1, 0))["available"]
    assert not estimate(np.eye(3), (-53, 0))["available"]
    with pytest.raises(ValueError):
        estimate(np.eye(3), circumference_metres=(.7, .6))


def test_horizon_and_footprint_crossing_rejected():
    matrix = np.array([[1., 0, 0], [0, 1., 0], [0, -.02, 1.]])
    assert not estimate(matrix, (1, 50))["available"]
    # Inverse projects a disc centred on X=1 across a horizon at X=1.01.
    inverse = np.array([[1., 0, 0], [0, 1., 0], [1., 0, -1.01]])
    point = (inverse @ [1., 1., 1.])
    assert not estimate(np.linalg.inv(inverse), point[:2]/point[2])["available"]
