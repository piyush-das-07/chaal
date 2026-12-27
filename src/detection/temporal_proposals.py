"""Experimental registered temporal proposals; never a paint-rejection rule."""

import cv2
import numpy as np


def temporal_proposals(current, neighbours, threshold=25, minimum_support=3):
    """Extract small residual components from already registered grayscale images.

    Neighbours are (image, valid mask) pairs in current-image coordinates.
    Returned centres are uncertain motion proposals, never observed ball labels.
    Stationary appearance detections must remain in a separate unchanged pool.
    """
    if current.ndim != 2 or current.dtype != np.uint8:
        raise ValueError("Expected uint8 grayscale image")
    if not 0 < threshold <= 255 or minimum_support < 1:
        raise ValueError("Invalid threshold or support")
    if len(neighbours) < minimum_support:
        return []
    values, masks = [], []
    for image, mask in neighbours:
        if image.shape != current.shape or mask.shape != current.shape:
            raise ValueError("Registered images and masks must match current shape")
        values.append(image)
        masks.append(mask.astype(bool))
    valid = np.logical_and.reduce(masks)
    background = np.median(np.stack(values), axis=0)
    residual = np.abs(current.astype(float) - background)
    binary = ((residual >= threshold) & valid).astype(np.uint8)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(binary, 8)
    sums = np.bincount(labels.ravel(), weights=residual.ravel())
    result = []
    for label in range(1, count):
        x, y, w, h, area = map(int, stats[label])
        if 2 <= area <= 300 and max(w, h) / min(w, h) <= 4:
            result.append(
                {
                    "point": centers[label].tolist(),
                    "box": [x, y, x + w, y + h],
                    "area": area,
                    "score": float(sums[label] / area),
                    "state": "uncertain",
                    "source": "registered_temporal_residual",
                }
            )
    return result
