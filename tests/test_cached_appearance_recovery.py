"""Reject ambiguous recovery associations instead of inventing cached boxes."""

from src.teams.recover_cached_appearance import associate_boxes


def test_mutual_matches_keep_original_row_indices():
    rows = [{"foot_x": 100, "foot_y": 199}, {"foot_x": 300, "foot_y": 399}]
    boxes = [[280, 250, 320, 400], [80, 100, 120, 200]]
    assert associate_boxes(rows, boxes) == {0: (1, 0.0), 1: (0, 0.0)}


def test_ambiguous_and_distant_boxes_are_withheld():
    rows = [{"foot_x": 100, "foot_y": 199}]
    assert associate_boxes(rows, [[80, 100, 118, 200], [82, 100, 120, 200]]) == {}
    assert associate_boxes(rows, [[300, 100, 340, 200]]) == {}
    assert associate_boxes(rows, []) == {}


def test_two_cached_tracks_cannot_claim_one_box():
    rows = [{"foot_x": 100, "foot_y": 199}, {"foot_x": 101, "foot_y": 199}]
    assert associate_boxes(rows, [[80, 100, 120, 200]]) == {}
