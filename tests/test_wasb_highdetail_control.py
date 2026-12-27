"""Candidate extraction at doubled input detail preserves native suppression scale."""

import numpy as np

from experiments.wasb_highdetail_control import peaks


def test_peak_coordinates_and_suppression_match_in_native_pixels():
    baseline = np.zeros((40, 50), np.float32)
    detailed = np.zeros((80, 100), np.float32)
    for x, value in [(10, 0.9), (12, 0.8), (16, 0.7)]:
        baseline[10, x] = value
        detailed[20, 2 * x] = value
    left = peaks(baseline, 3.75, 7)
    right = peaks(detailed, 1.875, 13)
    assert left == right
    assert len(left) == 2
    assert left[0][1:] == [37.5, 37.5]
