"""Experimental person-only conflict controls. Retain original detection indices."""

import numpy as np


def resolve_role_conflicts(
    predictions, method="original", overlap=0.8, new_threshold=0.25
):
    """Return tracker inputs, not modified detector outputs.

    Different roles can survive per-class NMS at the same location. A demoted
    measurement may update a track in the low-score stage but cannot start one.
    """
    if method not in {"original", "suppress", "demote"}:
        raise ValueError(method)
    rows = [
        (i, p)
        for i, p in enumerate(predictions)
        if p["class_id"] in (1, 2, 3) and p["confidence"] >= 0.10
    ]
    values = np.array(
        [[*r["xyxy"], r["confidence"], r["class_id"]] for _, r in rows],
        dtype=np.float32,
    ).reshape(-1, 6)
    indices = np.array([k for k, _ in rows], dtype=int)
    if method == "original" or len(rows) < 2:
        return values, indices, []
    if not 0 < overlap <= 1 or not 0.1 < new_threshold <= 1:
        raise ValueError("Invalid conflict thresholds")
    boxes = values[:, :4]
    areas = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(1)
    left, right = np.triu_indices(len(rows), k=1)
    different = values[left, 5] != values[right, 5]
    left, right = left[different], right[different]
    shared = np.maximum(
        0,
        np.minimum(boxes[left, 2:], boxes[right, 2:])
        - np.maximum(boxes[left, :2], boxes[right, :2]),
    ).prod(1)
    iou = shared / np.maximum(1.0, areas[left] + areas[right] - shared)
    candidates = {}
    for j in np.flatnonzero(iou >= overlap):
        a, b = sorted((left[j], right[j]), key=lambda k: (-values[k, 4], k))
        candidates.setdefault(a, []).append((b, float(iou[j])))
    flags = []
    keep = np.ones(len(rows), bool)
    for a in np.argsort(-values[:, 4], kind="stable"):
        if not keep[a]:
            continue
        for b, ratio in candidates.get(a, []):
            if not keep[b]:
                continue
            flags.append(
                {"winner": int(indices[a]), "secondary": int(indices[b]), "iou": ratio}
            )
            keep[b] = False
    if method == "demote":
        values[~keep, 4] = np.minimum(
            values[~keep, 4], np.nextafter(np.float32(new_threshold), np.float32(0))
        )
        return values, indices, flags
    return values[keep], indices[keep], flags
