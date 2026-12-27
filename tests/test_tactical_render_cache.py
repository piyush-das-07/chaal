"""ROI blending and reused pitch backgrounds preserve exact rendering."""

import cv2
import numpy as np

from src.tactical.render import draw_paths, pitch_image
from tests.test_tactical import repository


def test_roi_blending_matches_full_frame_algorithm():
    original = np.random.default_rng(9).integers(0, 256, (100, 120, 3), dtype=np.uint8)
    for polygon in ([[20, 20], [70, 40], [30, 80]], [[-20, -5], [40, 15], [10, 75]]):
        points = np.array(polygon, dtype=np.int32)
        expected = original.copy()
        overlay = expected.copy()
        colour = (246, 139, 167)
        cv2.fillPoly(overlay, [points], colour)
        cv2.addWeighted(overlay, 0.16, expected, 0.84, 0, expected)
        cv2.polylines(expected, [points], True, colour, 2, cv2.LINE_AA)
        actual = original.copy()
        draw_paths(
            actual,
            [{"team": "TEAM_1", "points": polygon, "closed": True, "fill": True}],
            np.asarray,
        )
        assert np.array_equal(actual, expected)


def test_background_cache_is_not_mutated_by_callers(tmp_path):
    bundle = repository(tmp_path).analyze("demo", 0)
    first = pitch_image(bundle)
    second = pitch_image(bundle)
    assert np.array_equal(first, second)
    first[:] = 0
    assert np.array_equal(pitch_image(bundle), second)
