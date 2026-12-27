"""Ensure adaptive selection follows fresh geometry and can abstain."""

import numpy as np

from src.calibration.hybrid_registration import select_geometry


def test_geometry_can_select_either_candidate_and_reject_both():
    pixels = [[0, 0], [10, 0], [0, 10], [10, 10]]
    shifted = np.eye(3)
    shifted[0, 2] = 7
    candidates = {"whole_frame": np.eye(3), "turf": shifted}
    assert select_geometry(candidates, pixels, pixels, 1).method == "whole_frame"
    targets = np.asarray(pixels) + [7, 0]
    assert select_geometry(candidates, pixels, targets, 1).method == "turf"
    assert select_geometry(candidates, pixels, targets + 30, 1).matrix is None


def test_missing_semantics_and_horizon_crossing_withhold():
    assert select_geometry({}, [], [], 1).matrix is None
    points = [[0, 0], [10, 0], [0, 10], [10, 10]]
    matrix = np.eye(3)
    matrix[2] = [1, 0, -5]
    decision = select_geometry({"bad": matrix}, points, points, 100)
    assert decision.matrix is None
