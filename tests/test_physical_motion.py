"""Validate motion mathematics on known trajectories, not unverified match estimates."""

import pytest

from src.evaluation.physical_motion import estimate_motion


def samples(acceleration=0, error=0):
    return [{"frame": i, "timestamp": i / 30, "track_id": 1, "tracking_shot": 0,
             "pitch_x": 5 * i / 30 + .5 * acceleration * (i / 30) ** 2, "pitch_y": 0,
             "position_error_bound_metres": error, "role": "OUTFIELD_PLAYER",
             "calibration_reliable": True, "inside_pitch": True,
             "position_validation_id": "synthetic_exact", "identity_validation_id": "synthetic_exact",
             "role_validation_id": "synthetic_exact"}
            for i in range(31)]


def test_known_constant_speed_and_distance():
    result = estimate_motion(samples())
    assert result["available"]
    assert result["window_secant_speed_metres_per_second"] == pytest.approx(5)
    assert result["observed_polyline_distance_metres"] == pytest.approx(5)
    assert result["finite_difference_acceleration_metres_per_second_squared"] == pytest.approx(0)


def test_constant_acceleration_and_conservative_bounds():
    result = estimate_motion(samples(acceleration=2, error=.1))
    assert result["window_secant_speed_metres_per_second"] == pytest.approx(6)
    assert result["finite_difference_acceleration_metres_per_second_squared"] == pytest.approx(2)
    assert result["speed_coordinate_error_bounds"] == pytest.approx([5.8, 6.2])


def test_missing_validation_gaps_and_identity_changes_withhold():
    data = samples()
    data[0].pop("position_validation_id")
    assert not estimate_motion(data)["available"]
    data = samples()
    del data[10]
    assert not estimate_motion(data)["available"]
    data = samples()
    data[-1]["tracking_shot"] = 1
    assert not estimate_motion(data)["available"]
