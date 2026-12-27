"""Experimental offline ball refresh limited to missing source observations."""

from itertools import pairwise
from math import dist


def preserve_measurements(first, second, cuts, max_step=55.0):
    """Insert only measured paths with adjacent support and no jump at a join.

    The second run must keep the exact candidate rows on every observed frame.
    Joins are checked in native 1080p pixels against the same continuity
    diagnostic as the original replay. No reset is allowed to span a cut.
    """
    n = len(first["path"])
    if not all(len(v[key]) == n for v in (first, second) for key in ("path", "layers")):
        raise ValueError("Inconsistent replay lengths")

    def point(arm, k):
        j = arm["path"][k]
        return arm["layers"][k][j][1:] if j is not None else None

    result = first["path"].copy()
    for i, v in enumerate(result):
        if v is not None and first["layers"][i] != second["layers"][i]:
            raise ValueError("Retained candidate order differs")
    i = 0
    while i < n:
        if result[i] is not None or second["path"][i] is None:
            i += 1
            continue
        end = i + 1
        while (
            end < n
            and end not in cuts
            and result[end] is None
            and second["path"][end] is not None
        ):
            end += 1
        block = [point(second, k) for k in range(i, end)]
        if i > 0 and i not in cuts and first["path"][i - 1] is not None:
            block.insert(0, point(first, i - 1))
        if end < n and end not in cuts and first["path"][end] is not None:
            block.append(point(first, end))
        if len(block) >= 2 and all(dist(a, b) <= max_step for a, b in pairwise(block)):
            result[i:end] = second["path"][i:end]
        i = end
    return result
