"""Visible-body-part colour histograms. Supporting appearance, never proof of identity."""

import cv2
import numpy as np

PARTS = ((0.15, 0.50), (0.50, 0.75), (0.75, 1.0))


def describe(image, box, polygon=None, occluders=()):
    a, b, c, d = map(int, box)
    h, w = image.shape[:2]
    if c - a < 8 or d - b < 16:
        return [None] * 3
    # Work on a bounded per-person crop.
    x1, y1 = max(0, a), max(0, b)
    x2, y2 = min(w, c), min(h, d)
    if x2 <= x1 or y2 <= y1:
        return [None] * 3
    roi = image[y1:y2, x1:x2]
    visible = np.ones(roi.shape[:2], np.uint8) * 255
    if polygon is not None:
        visible[:] = 0
        cv2.fillPoly(visible, [np.int32(polygon) - [x1, y1]], 255)
    for poly in occluders:
        cv2.fillPoly(visible, [np.int32(poly) - [x1, y1]], 0)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    result = []
    for low, high in PARTS:
        mask = np.zeros_like(visible)
        left = max(0, round(a + 0.15 * (c - a)) - x1)
        right = min(x2 - x1, round(c - 0.15 * (c - a)) - x1)
        top = max(0, round(b + low * (d - b)) - y1)
        bottom = min(y2 - y1, round(b + high * (d - b)) - y1)
        if right <= left or bottom <= top:
            result.append(None)
            continue
        mask[top:bottom, left:right] = visible[top:bottom, left:right]
        count = cv2.countNonZero(mask)
        if count < 12 or count / ((right - left) * (bottom - top)) < 0.25:
            result.append(None)
            continue
        hist = cv2.calcHist([lab], [0, 1, 2], mask, [8, 8, 8], [0, 256] * 3).ravel()
        result.append((hist / hist.sum()).tolist())
    return result


def aggregate(samples):
    result = []
    for i in range(3):
        valid = [s[i] for s in samples if s[i] is not None]
        hist = np.mean(valid, axis=0) if valid else None
        result.append(hist.tolist() if hist is not None else None)
    return result


def distance(a, b):
    values = []
    for x, y in zip(a, b, strict=True):
        if x is not None and y is not None:
            coefficient = np.sqrt(
                np.maximum(0, np.asarray(x)) * np.maximum(0, np.asarray(y))
            ).sum()
            values.append(float(np.sqrt(max(0, 1 - min(1.0, coefficient)))))
    return float(np.mean(values)) if values else None
