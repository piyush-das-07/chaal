"""Temporal support keeps actual detections and respects gaps and camera cuts."""

from src.tracking.ball_confirmation import confirm_observations


def frame(index, ball=True, cut=False):
    return {"frame": index, "shot_boundary_suspected": cut,
            "candidates": [{"xyxy": [0, 0, 4, 4], "confidence": .5}] if ball else []}


def test_adjacent_measurements_are_confirmed_without_interpolation():
    result = confirm_observations([frame(0), frame(1), frame(2, False), frame(3)])
    assert [row["ball_status"] for row in result] == ["observed", "observed", "no_detection", "candidate_unconfirmed"]
    assert result[2]["ball"] is None
    assert result[0]["ball"]["center_pixels"] == (2, 2)


def test_cut_and_missing_frame_do_not_supply_support():
    assert all(row["ball"] is None for row in confirm_observations([frame(0), frame(1, cut=True)]))
    assert all(row["ball"] is None for row in confirm_observations([frame(0), frame(2)]))
