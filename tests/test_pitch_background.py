import numpy as np

from src.tracking.pitch_background import aligned_patch, background_residual


def test_temporal_patch_requires_geometry_and_support():
    image = np.full((80, 80, 3), 100, np.uint8)
    m = np.eye(3)
    assert aligned_patch(image, None, m, [40, 40]) is None
    assert aligned_patch(image, m, m, [1, 1]) is None
    patch = aligned_patch(image, m, m, [40, 40])
    assert background_residual(patch, [patch] * 2) is None
    assert background_residual(patch, [patch] * 3)["excess"] == 0
    changed = patch.copy()
    changed[10:15, 10:15] = 240
    assert background_residual(changed, [patch] * 3)["excess"] > 0
