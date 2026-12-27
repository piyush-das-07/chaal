"""General-purpose model classes must be resolved by semantic name."""

import pytest

from experiments.coco_ball_control import resolve_ball_class


def test_ball_class_resolution_does_not_assume_coco_numeric_id():
    assert resolve_ball_class({7: "sports ball", 32: "other"}) == 7
    assert resolve_ball_class(["person", " Sports Ball "]) == 1
    with pytest.raises(ValueError):
        resolve_ball_class({32: "football"})
    with pytest.raises(ValueError):
        resolve_ball_class({1: "sports ball", 2: "sports ball"})
