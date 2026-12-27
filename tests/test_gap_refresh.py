"""Two-pass paths preserve measured rows, respect cuts and require support."""

import pytest

from src.tracking.gap_refresh import preserve_measurements


def arm(xs):
    return {
        "layers": [[[0.6, x, 10]] if x is not None else [] for x in xs],
        "path": [0 if x is not None else None for x in xs],
    }


def test_gap_requires_continuity_at_both_joins():
    first = arm([100, None, None, 180])
    assert preserve_measurements(first, arm([100, 120, 160, 180]), []) == [0, 0, 0, 0]
    assert preserve_measurements(first, arm([100, 110, 120, 180]), []) == first["path"]
    assert preserve_measurements(first, arm([100, 330, 340, 180]), []) == first["path"]
    assert first["path"] == [0, None, None, 0]


def test_cut_does_not_support_a_singleton():
    first = arm([10, None, None])
    second = arm([10, 20, None])
    assert preserve_measurements(first, second, []) == [0, 0, None]
    assert preserve_measurements(first, second, [1]) == first["path"]


def test_cannot_shift_a_recorded_measurement():
    with pytest.raises(ValueError):
        preserve_measurements(arm([20]), arm([21]), [])
    with pytest.raises(ValueError):
        preserve_measurements(arm([20]), arm([20, None]), [])
    changed = arm([20, 35])
    changed["path"][0] = None
    assert preserve_measurements(arm([20, None]), changed, []) == [0, 0]
