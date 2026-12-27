import numpy as np

from experiments.spot_attachment_trial import risk


def test_projection_risk_scales_with_camera_and_missing_geometry():
    matrix = np.array([[0.1, 0, -50], [0, 0.1, -30], [0, 0, 1.0]])
    box = [495, 295, 505, 305]
    first, detail = risk(matrix, box)
    assert detail["spot_metres"] == (0, 0) and first == 1
    scaled = matrix @ np.diag([0.5, 0.5, 1])
    second, _ = risk(scaled, [v * 2 for v in box])
    assert abs(second - first) < 1e-10
    assert risk(None, box) == (0, None)
    far, _ = risk(matrix, [595, 295, 605, 305])
    assert far < first
