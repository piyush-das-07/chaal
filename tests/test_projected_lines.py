"""Projected overlays must agree with the actual cached coordinate pairs."""

from src.visualization.projected_lines import projected_lines


def rows():
    return [{"foot_x": x * 10 + 100, "foot_y": y * 10 + 200,
             "pitch_x": x, "pitch_y": y, "calibration_reliable": True}
            for x, y in [(0, 0), (5, 0), (5, 5), (0, 5), (2, 3), (4, 1)]]


def test_projection_reproduces_cached_transform():
    import numpy as np
    result = projected_lines(rows(), [[[0, 0], [5, 5]]])
    assert np.allclose(result, [[[100, 200], [150, 250]]])


def test_inconsistent_or_missing_geometry_withholds_overlay():
    data = rows()
    data[-1]["pitch_x"] += 10
    assert projected_lines(data, [[[0, 0], [5, 5]]]) == []
    assert projected_lines(data[:3], [[[0, 0], [5, 5]]]) == []
