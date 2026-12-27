"""Conservative box deduplication before single-ball ambiguity scoring."""

from math import isfinite


def deduplicate_candidates(candidates, minimum_iou=0.7):
    """Keep the strongest overlapping measurement, preserving candidate objects.

    High box IoU is required. Nearby centres alone cannot merge two balls.
    Sorting is stable so tied scores retain the detector's original order.
    """
    if not 0 < minimum_iou <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    candidates = list(candidates)
    for candidate in candidates:
        if (len(candidate.xyxy) != 4
                or not all(isfinite(v) for v in (*candidate.xyxy, candidate.confidence))
                or not 0 < candidate.confidence <= 1):
            raise ValueError("Expected finite boxes and confidence in (0, 1]")
    kept = []
    for candidate in sorted(candidates, key=lambda c: c.confidence, reverse=True):
        a, b, c, d = candidate.xyxy
        if c <= a or d <= b:
            raise ValueError("Invalid ball box")
        duplicate = False
        for other in kept:
            x, y, z, w = other.xyxy
            intersection = max(0, min(c, z) - max(a, x)) * max(0, min(d, w) - max(b, y))
            union = (c - a) * (d - b) + (z - x) * (w - y) - intersection
            if intersection / union >= minimum_iou:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept
