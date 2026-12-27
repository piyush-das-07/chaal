"""Offline control for false departures from a persistent pitch landmark."""

from math import dist


def sustained_motion(details, shots, i, j):
    """Require a coherent short path in either direction. Missing data stays unknown."""
    origin = details[i][j]["ground"]
    observed = False
    for direction in (-1, 1):
        current = origin
        travel = 0
        previous_far = False
        for step in range(1, 7):
            k = i + direction * step
            if k < 0 or k >= len(details) or shots[k] != shots[i]:
                break
            points = [d["ground"] for d in details[k] if d]
            if not points:
                break
            nxt = min(points, key=lambda p: dist(p, current))
            shift = dist(nxt, current)
            if shift >= 0.85:
                break
            travel += shift
            displacement = dist(origin, nxt)
            far = displacement > 0.65
            if previous_far and far and displacement >= 0.7 * travel:
                return True
            if step >= 4:
                observed = True
            previous_far = far
            current = nxt
    return False if observed else None


def control(details, shots, i, j):
    """Retain a partial discount if the prior departure looks like registration jitter."""
    evidence = details[i][j] or {}
    cost = evidence.get("penalty", 0.0)
    if not evidence.get("departure") or evidence.get("interaction") or not cost:
        return cost
    if sustained_motion(details, shots, i, j) is False:
        # Midpoint between the original 15% motion discount factor and no discount.
        return 0.575 * 1.05 * evidence["proximity"] * evidence["persistence"]
    return cost
