"""Heatmap diagnosis distinguishes capped candidates from missing local response."""

import numpy as np

from experiments.diagnose_wasb_context import map_diagnostic


def test_below_floor_and_peak_outside_reference_neighbourhood():
    h = np.zeros((60, 70), np.float32)
    assert (
        map_diagnostic(h, np.array([100, 100]))["category"]
        == "below_floor_neighbourhood"
    )
    h[40, 40] = 0.9
    r = map_diagnostic(h, np.array([100, 100]))
    assert r["category"] == "below_floor_neighbourhood"
    assert r["nearest_above_floor_peak_px"] > 20


def test_uncapped_true_peak_beyond_budget_is_distinguished():
    h = np.zeros((90, 100), np.float32)
    for i in range(9):
        h[5 + i * 8, 5] = 0.9
    h[70, 70] = 0.1
    r = map_diagnostic(h, np.array([70 * 3.75, 70 * 3.75]))
    assert r["category"] == "matching_peak_before_cap"
    assert r["matching_peak_best_rank"] == 10
    assert not r["matching_peak_survives_top8"]


def test_response_above_floor_without_local_maximum_near_reference():
    h = np.tile(np.arange(70, dtype=np.float32) / 100, (60, 1))
    r = map_diagnostic(h, np.array([100, 100]))
    assert r["neighbourhood_max"] > 0.05
    assert r["category"] == "above_floor_but_no_matching_local_maximum"
    assert r["matching_peak_best_rank"] is None
