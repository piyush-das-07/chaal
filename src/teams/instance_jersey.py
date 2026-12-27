"""Extract only visible torso pixels from a per-person mask."""

import cv2
import numpy as np


def visible_descriptor(image, box, polygon, other_polygons=()):
    a, b, c, d = map(int, box)
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    if polygon is None or len(polygon) < 3:
        return None
    cv2.fillPoly(mask, [np.int32(polygon)], 255)
    for p in other_polygons:
        if p is not None and len(p) >= 3:
            cv2.fillPoly(mask, [np.int32(p)], 0)
    torso = np.zeros_like(mask)
    x1, x2 = max(0, a + int((c - a) * 0.20)), min(w, c - int((c - a) * 0.20))
    y1, y2 = max(0, b + int((d - b) * 0.15)), min(h, b + int((d - b) * 0.55))
    if x2 <= x1 or y2 <= y1:
        return None
    torso[y1:y2, x1:x2] = 255
    selected = cv2.bitwise_and(mask, torso)
    count = cv2.countNonZero(selected)
    if count < 20 or count / ((x2 - x1) * (y2 - y1)) < 0.25:
        return None
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    return np.median(lab[selected > 0], axis=0).tolist()


def silhouette_base(box, polygon):
    """Tentative lower silhouette, not proof of ground contact."""
    if polygon is None or len(polygon) < 3:
        return None
    p = np.asarray(polygon, dtype=float)
    if not np.isfinite(p).all():
        return None
    bottom = np.quantile(p[:, 1], 0.9)
    foot = p[p[:, 1] >= bottom]
    if not len(foot):
        return None
    a, b, c, d = box
    if c <= a or d <= b or bottom < b + 0.7 * (d - b):
        return None
    return [float(np.median(foot[:, 0])), float(np.median(foot[:, 1]))]
