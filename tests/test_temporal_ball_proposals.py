"""Safety and coordinate tests for the additive temporal candidate pool."""

import numpy as np
import pytest

from src.detection.temporal_proposals import temporal_proposals


def test_moving_component_and_stationary_limit():
    base = np.zeros((30, 40), np.uint8)
    current = base.copy()
    current[12:15, 20:23] = 200
    mask = np.ones_like(base)
    result = temporal_proposals(current, [(base, mask)] * 3)
    assert len(result) == 1
    assert result[0]["point"] == [21, 13]
    assert result[0]["state"] == "uncertain"
    assert temporal_proposals(current, [(current, mask)] * 3) == []


def test_invalid_borders_and_missing_support_abstain():
    current = np.zeros((20, 20), np.uint8)
    current[0:3, 0:3] = 255
    base = np.zeros_like(current)
    mask = np.ones_like(current)
    mask[:4, :4] = 0
    assert temporal_proposals(current, [(base, mask)] * 3) == []
    assert temporal_proposals(current, [(base, mask)] * 2) == []
    with pytest.raises(ValueError):
        temporal_proposals(current.astype(float), [])
