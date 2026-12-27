"""Metric axes, partial coverage, validity and duplicate-identity safeguards."""

import pytest

from src.evaluation.team_shape import observed_team_shapes


def row(identity,x,y):
    return {"track_id":identity,"pitch_x":x,"pitch_y":y,"team":"TEAM_1","role":"OUTFIELD_PLAYER",
            "inside_pitch":True,"calibration_reliable":True}


def test_rectangle_width_depth_area_and_centroid():
    rows = [row(1,-10,-5),row(2,10,-5),row(3,10,5),row(4,-10,5)]
    shape = observed_team_shapes(rows)["TEAM_1"]
    assert shape["width_metres"] == 10
    assert shape["depth_metres"] == 20
    assert shape["convex_hull_area_square_metres"] == 200
    assert shape["centroid_metres"] == [0,0]
    assert shape["rms_radius_metres"] == pytest.approx(125**.5)


def test_invalid_coordinates_roles_and_duplicate_ids_withhold_metrics():
    rows = [row(1,0,0),row(2,1,1),row(3,2,2)]
    rows[2]["role"] = "REFEREE"
    assert not observed_team_shapes(rows)["TEAM_1"]["available"]
    rows[2] = row(2,2,2)
    assert not observed_team_shapes(rows)["TEAM_1"]["available"]
    rows[2] = row(3,float("nan"),2)
    assert not observed_team_shapes(rows)["TEAM_1"]["available"]
