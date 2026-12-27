"""Overlapping duplicate boxes must not eliminate distinct ball hypotheses."""

import pytest

from src.detection.ball_detector import BallCandidate
from src.tracking.ball_duplicates import deduplicate_candidates


def test_same_box_keeps_stronger_source_without_mutation():
    weak = BallCandidate((0, 0, 10, 10), .5, "specialist")
    strong = BallCandidate((0, 0, 10, 10), .8, "role")
    values = [weak, strong]
    assert deduplicate_candidates(values) == [strong]
    assert values == [weak, strong]


def test_nearby_distinct_boxes_and_different_scales_remain():
    values = [
        BallCandidate((0, 0, 10, 10), .8),
        BallCandidate((5, 0, 15, 10), .7),
        BallCandidate((2, 2, 4, 4), .6),
    ]
    assert deduplicate_candidates(values) == values


def test_invalid_threshold_and_box():
    with pytest.raises(ValueError):
        deduplicate_candidates([], 0)
    with pytest.raises(ValueError):
        deduplicate_candidates([BallCandidate((2, 0, 1, 1), .8)])
    with pytest.raises(ValueError):
        deduplicate_candidates([BallCandidate((0, 0, float("nan"), 1), .8)])


def test_ties_keep_the_first_source():
    first = BallCandidate((0, 0, 10, 10), .8, "first")
    second = BallCandidate((0, 0, 10, 10), .8, "second")
    assert deduplicate_candidates([first, second]) == [first]
