"""Temporal outputs at different times must never be unioned as one target."""

from src.detection.ball_context_candidates import context_candidates


def test_target_time_channel_alignment_and_duplicate_provenance():
    windows = {k: [[[0.5, k * 10 + j, 0]] for j in range(3)] for k in range(3)}
    result = context_candidates(windows, 2, radius=0)
    assert [p["point"][0] for p in result["raw_union"]] == [2, 11, 20]
    assert result["middle"][0]["point"] == [11, 0]
    assert all(p["target_frame"] == 2 for p in result["raw_union"])
    assert context_candidates(windows, 1) is None
    windows[0][2] = [[0.9, 11, 0]]
    result = context_candidates(windows, 2, radius=1)
    assert len(result["unique_union"]) == 2
    assert result["budget_union"][0]["window_start"] == 0
    assert result["budget_union"][0]["point"] == [11, 0]


def test_invalid_budgets_radii_and_measurements_are_rejected():
    import pytest

    windows = {k: [[[0.5, 10, 20]] for j in range(3)] for k in range(3)}
    for limit in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            context_candidates(windows, 2, limit=limit)
    for radius in (float("nan"), float("inf"), -1, None):
        with pytest.raises(ValueError):
            context_candidates(windows, 2, radius=radius)
    for peak in ([0.5, float("nan"), 20], [float("inf"), 10, 20], [0.5, 10], None):
        bad = {k: [list(p) for p in rows] for k, rows in windows.items()}
        bad[0][2] = [peak]
        with pytest.raises(ValueError):
            context_candidates(bad, 2)
