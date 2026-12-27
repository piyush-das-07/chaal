"""Patch comparisons in a common ground plane. Scores are not ball probabilities."""

import cv2
import numpy as np


def aligned_patch(image, current_to_pitch, other_to_pitch, center, radius=12):
    if current_to_pitch is None or other_to_pitch is None:
        return None
    try:
        transform = np.linalg.solve(other_to_pitch, current_to_pitch)
    except np.linalg.LinAlgError:
        return None
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    coords = np.stack([xx + center[0], yy + center[1]], axis=-1).astype(np.float32)
    mapped = cv2.perspectiveTransform(coords.reshape(-1, 1, 2), transform).reshape(
        coords.shape
    )
    h, w = image.shape[:2]
    if (
        not np.isfinite(mapped).all()
        or (mapped[:, :, 0] < 0).any()
        or (mapped[:, :, 1] < 0).any()
        or (mapped[:, :, 0] >= w - 1).any()
        or (mapped[:, :, 1] >= h - 1).any()
    ):
        return None
    return cv2.remap(image, mapped[:, :, 0], mapped[:, :, 1], cv2.INTER_LINEAR)


def background_residual(current, others):
    """Match ring brightness before comparing central foreground to temporal median."""
    if current is None or len(others) < 3:
        return None
    base = cv2.cvtColor(current, cv2.COLOR_BGR2LAB).astype(float)
    n = base.shape[0]
    r = n // 2
    yy, xx = np.mgrid[:n, :n]
    distances = np.hypot(xx - r, yy - r)
    ring = (distances > r * 0.65) & (distances < r)
    core = distances < r * 0.3
    aligned = []
    for patch in others:
        value = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(float)
        shift = np.median(base[ring] - value[ring], axis=0)
        aligned.append(value + shift)
    median = np.median(aligned, axis=0)
    difference = np.linalg.norm(base - median, axis=2)
    return {
        "center_residual": float(np.median(difference[core])),
        "ring_residual": float(np.median(difference[ring])),
        "excess": float(np.median(difference[core]) - np.median(difference[ring])),
        "support": len(others),
    }
