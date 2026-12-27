"""Metric calibration preserves feature semantics and exposes scale controls."""

import numpy as np
import pytest

from src.tracking.appearance_metric import GalleryMetric


def gallery():
    return np.array([[10, 1, 0], [10, 0, 1], [10, -1, 0], [10, 0, -1]], dtype=float)


def test_raw_control_matches_cosine_and_scaled_median_is_one():
    x = gallery()
    raw = GalleryMetric(scaled=False).fit(x)
    expected = 1 - (x[0] @ x[1]) / (np.linalg.norm(x[0])*np.linalg.norm(x[1]))
    assert raw.distance(x[0], x[1]) == pytest.approx(expected)
    scaled = GalleryMetric().fit(x)
    assert np.median([scaled.distance(a, b) for i, a in enumerate(x) for b in x[i+1:]]) == pytest.approx(1.)
    assert scaled.distance(x[0]*2, x[1]*3) == pytest.approx(scaled.distance(x[0], x[1]))


def test_whitening_handles_rank_deficiency_and_missing_evidence():
    x = gallery()
    metric = GalleryMetric("whiten").fit(x)
    assert np.isfinite(metric.whitener).all()
    assert metric.distance(x[0], x[0]) == pytest.approx(0.)
    assert metric.distance(None, x[0]) is None
    assert metric.distance(np.zeros(3), x[0]) is None
    with pytest.raises(ValueError):
        metric.distance([1, 2], x[0])
    with pytest.raises(ValueError):
        GalleryMetric().fit(np.ones((4, 3)))
    with pytest.raises(ValueError):
        GalleryMetric().fit([[1, np.nan]] * 4)
