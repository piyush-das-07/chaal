"""The diagnostic bounds pixel perturbations, never independent positional error."""

import numpy as np
import pytest

from src.calibration.contact_sensitivity import ground_contact_sensitivity


def sensitivity(matrix, point=(0, 0), radius=2, **kwargs):
    return ground_contact_sensitivity(
        matrix, point, radius_pixels=radius,
        calibration_usable=True, ground_assumed=True, **kwargs,
    )


def project(matrix, point):
    value = matrix @ np.append(point, 1.)
    return value[:2] / value[2]


def test_affine_bound_is_exact_at_largest_gain_and_scale_invariant():
    matrix = np.array([[.1, 0, -1], [0, .2, -2], [0, 0, 1.]])
    result = sensitivity(matrix)
    assert result["displacement_bound_metres"] == pytest.approx(.4)
    assert result["principal_gains_metres_per_pixel"] == pytest.approx([.2, .1])
    assert result["nominal_pitch_metres"] == [-1, -2]
    for multiplier in (1e-12, -1., 1e12):
        scaled = sensitivity(matrix * multiplier)
        assert scaled["displacement_bound_metres"] == pytest.approx(.4)
    assert not result["hard_rejection_allowed"]


def test_projective_bound_contains_actual_disk_perturbations_and_jacobian():
    matrix = np.array([[.03, .01, -10], [.01, .06, -20], [1e-4, -2e-4, 1.]])
    point = np.array([500., 400.])
    result = sensitivity(matrix, point, radius=5)
    base = project(matrix, point)
    angles = np.linspace(0, 2*np.pi, 1001)
    displaced = np.array([project(matrix, point+5*np.array([np.cos(a), np.sin(a)])) for a in angles])
    assert np.max(np.linalg.norm(displaced-base, axis=1)) <= result["displacement_bound_metres"]
    eps = 1e-3
    finite_diff = np.column_stack([
        (project(matrix, point+np.eye(2)[j]*eps)-project(matrix, point-np.eye(2)[j]*eps))/(2*eps)
        for j in range(2)])
    np.testing.assert_allclose(result["jacobian_metres_per_pixel"], finite_diff, atol=1e-9)


def test_invalid_support_and_missing_assumptions_are_withheld():
    matrix = np.array([[1., 0, 0], [0, 1, 0], [1., 0, 1.]])
    assert sensitivity(matrix, radius=1)["reason"] == "contact_disk_reaches_projective_horizon"
    assert sensitivity(np.zeros((3, 3)))["reason"] == "singular_homography"
    assert sensitivity(np.eye(3), (100, 0))["reason"] == "nominal_contact_outside_pitch"
    result = ground_contact_sensitivity(None, None, radius_pixels=2,
                                        calibration_usable=False, ground_assumed=True)
    assert result["reason"] == "calibration_unavailable"
    result = ground_contact_sensitivity(None, None, radius_pixels=2,
                                        calibration_usable=True, ground_assumed=False)
    assert result["reason"] == "ground_assumption_required"
    for bad_radius in (-1, np.nan, np.inf):
        with pytest.raises(ValueError):
            sensitivity(np.eye(3), radius=bad_radius)
    with pytest.raises(ValueError):
        sensitivity(np.eye(3), pitch_size=(0, 20))


def test_zero_radius_and_configured_futsal_geometry():
    assert sensitivity(np.eye(3), radius=0)["displacement_bound_metres"] == 0
    assert sensitivity(np.eye(3), (30, 0))["available"]
    assert not sensitivity(np.eye(3), (30, 0), pitch_size=(40, 20))["available"]
