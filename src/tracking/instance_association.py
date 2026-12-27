"""Conservative one-to-one association of optional masks to existing detections."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def overlap_regions(boxes, minimum=0.35, padding=50):
    """Connected severe-overlap groups for bounded optional segmentation calls."""
    if not len(boxes):
        return []
    data = np.asarray(boxes, dtype=float)[:, :4]
    area = np.maximum(0, data[:, 2:] - data[:, :2]).prod(1)
    groups = [{i} for i in range(len(data))]
    for i in range(len(data)):
        for j in range(i + 1, len(data)):
            shared = np.maximum(
                0,
                np.minimum(data[i, 2:], data[j, 2:])
                - np.maximum(data[i, :2], data[j, :2]),
            ).prod()
            if min(area[i], area[j]) <= 0 or shared / min(area[i], area[j]) < minimum:
                continue
            left = next(g for g in groups if i in g)
            right = next(g for g in groups if j in g)
            if left is not right:
                left.update(right)
                groups.remove(right)
    return [
        {
            "indices": sorted(g),
            "roi": [
                max(0, float(data[list(g), 0].min()) - padding),
                max(0, float(data[list(g), 1].min()) - padding),
                float(data[list(g), 2].max()) + padding,
                float(data[list(g), 3].max()) + padding,
            ],
        }
        for g in groups
        if len(g) > 1
    ]


def attach_masks(boxes, instances, minimum=0.3, margin=0.1):
    if not len(boxes) or not len(instances):
        return {}
    a = np.asarray(boxes)[:, :4]
    b = np.asarray(instances)[:, :4]
    shared = np.maximum(
        0,
        np.minimum(a[:, None, 2:], b[None, :, 2:])
        - np.maximum(a[:, None, :2], b[None, :, :2]),
    ).prod(2)
    aa = np.maximum(0, a[:, 2:] - a[:, :2]).prod(1)
    bb = np.maximum(0, b[:, 2:] - b[:, :2]).prod(1)
    iou = shared / np.maximum(1e-9, aa[:, None] + bb[None, :] - shared)
    cost = np.where(iou >= minimum, 1 - iou, 1e5)
    row, col = linear_sum_assignment(
        np.column_stack((cost, np.full((len(a), len(a)), 1 - minimum)))
    )
    result = {}
    for i, j in zip(row, col, strict=True):
        if j >= len(b) or iou[i, j] < minimum:
            continue
        second = max(
            np.delete(iou[i], j).max(initial=0), np.delete(iou[:, j], i).max(initial=0)
        )
        if iou[i, j] - second >= margin:
            result[int(i)] = int(j)
    return result
