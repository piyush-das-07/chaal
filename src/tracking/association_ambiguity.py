"""Select columns where two motion associations compete. Scores are heuristic."""

import numpy as np


def ambiguous_columns(iou_cost, gate=0.5, margin=0.15):
    cost = np.asarray(iou_cost, dtype=float)
    if cost.ndim != 2:
        raise ValueError("Expected track by detection costs")
    active = np.zeros(cost.shape[1], dtype=bool)
    if cost.shape[0] < 2:
        return active
    ranked = np.sort(cost, axis=0)
    active = (ranked[1] <= gate) & (ranked[1] - ranked[0] <= margin)
    return active
