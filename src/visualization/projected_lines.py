"""Recover cached mapping geometry for inspection, never for new observations."""

from itertools import pairwise

import cv2
import numpy as np


def projected_lines(players, lines, tolerance_metres=0.02):
    """Reconstruct the exported transform only when every cached pair agrees.

    These projections visualize existing estimates; they are not independent
    calibration evidence. Missing, degenerate or inconsistent pairs yield no lines.
    """
    rows = [row for row in players if row.get("calibration_reliable")
            and all(isinstance(row.get(key), (int, float)) for key in
                    ("foot_x", "foot_y", "pitch_x", "pitch_y"))]
    if len(rows) < 5:
        return []
    image = np.array([[row["foot_x"], row["foot_y"]] for row in rows], dtype=float)
    ground = np.array([[row["pitch_x"], row["pitch_y"]] for row in rows], dtype=float)
    if not np.isfinite(image).all() or not np.isfinite(ground).all():
        return []
    matrix, _ = cv2.findHomography(image, ground, method=0)
    if matrix is None or not np.isfinite(matrix).all():
        return []
    estimate = cv2.perspectiveTransform(image[None], matrix)[0]
    if np.max(np.linalg.norm(estimate - ground, axis=1)) > tolerance_metres:
        return []
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return []
    output = []
    for line in lines:
        points = np.asarray(line, dtype=float)
        homogeneous = np.column_stack((points, np.ones(len(points)))) @ inverse.T
        # Split at the projective horizon instead of joining across infinity.
        for first, last in pairwise(homogeneous):
            if first[2] * last[2] <= 0 or min(abs(first[2]), abs(last[2])) < 1e-9:
                continue
            segment = np.array([first[:2] / first[2], last[:2] / last[2]])
            if np.isfinite(segment).all() and np.max(np.abs(segment)) < 1e6:
                output.append(segment.tolist())
    return output
