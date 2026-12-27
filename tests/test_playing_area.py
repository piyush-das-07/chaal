"""Check sport geometry, calibration and the no-reference path."""

import numpy as np
import pytest

from src.app import analysis_config
from src.calibration.calibration_pipeline import CalibrationPipeline
from src.calibration.camera_calibrator import CameraCalibrator
from src.calibration.playing_area import layout, make_playing_area
from src.tracking.map_player_clip import map_observations


def test_futsal_geometry_uses_curves_and_two_penalty_marks():
    area = make_playing_area("futsal", (42, 22))
    geometry = layout(area)
    assert geometry["players_per_side"] == 5
    assert area.point_dict["right_penalty_spot"] == (15, 0)
    assert area.point_dict["right_second_penalty_spot"] == (11, 0)
    assert "right_goal_area_top" not in area.point_dict
    curve = geometry["lines"][3]
    assert len(curve) == 66
    assert min(x for x, _ in curve) == pytest.approx(-21)
    assert max(x for x, _ in curve) == pytest.approx(-15)
    assert max(y for _, y in curve) == pytest.approx(7.58)
    assert geometry["model_validation"] == "experimental"


def test_shared_futsal_homography_maps_a_held_out_centre():
    pitch = make_playing_area("futsal")
    calibrator = CameraCalibrator(pitch)
    pixels = [(10, 10), (410, 10), (10, 210), (410, 210)]
    names = ["top_left_corner", "top_right_corner", "bottom_left_corner", "bottom_right_corner"]
    calibrator.calibrate(pixels, names)
    np.testing.assert_allclose(calibrator.transform_point((210, 110)), (0, 0), atol=1e-4)


def test_no_anchor_keeps_video_observations_and_withholds_pitch():
    frame = np.zeros((120, 160, 3), np.uint8)
    rows = map_observations(CalibrationPipeline(), frame, [[10, 12, 30, 44]], [1], [0.8], 5, 25)
    assert rows[0]["foot_x"] == 20
    assert rows[0]["pitch_x"] is None
    assert rows[0]["inside_pitch"] is None


def test_launcher_config_has_fixed_models_and_validates_dimensions(tmp_path):
    config = analysis_config(tmp_path / "clip.mp4", "futsal", (40, 20), 0, 29, "cpu", ball=False)
    assert config["sport"] == "futsal"
    assert config["device"] == "cpu"
    assert "reference" not in config and "ball" not in config
    with pytest.raises(ValueError, match="cannot contain"):
        make_playing_area("futsal", (40, 12))
