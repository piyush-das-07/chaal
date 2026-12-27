"""Review-only reciprocal crossing hypotheses. No edits to original tracking records."""

from collections import Counter
from itertools import combinations


def reciprocal_crossings(changes, overlaps):
    """Require simultaneous opposing transitions, direct overlap and unique pairing."""
    evidence = []
    for a, b in combinations(changes, 2):
        if a["id"] == b["id"] or a["shot"] != b["shot"]:
            continue
        if (
            a["before"]["team"] != b["after"]["team"]
            or b["before"]["team"] != a["after"]["team"]
        ):
            continue
        left = min(a["before"]["last"], b["before"]["last"])
        right = max(a["after"]["first"], b["after"]["first"])
        if right - left > 45:
            continue
        pair = sorted([a["id"], b["id"]])
        events = [
            r
            for r in overlaps
            if sorted(r["ids"]) == pair
            and left - 5 <= r["peak"] <= right + 5
            and r["ios"] >= 0.45
            and r["iou"] < 0.8
            and r["last"] - r["first"] >= 2
        ]
        if not events:
            continue
        # Restrict the displayed hypothesis to the two stable flanks of this event.
        evidence.append(
            {
                "ids": pair,
                "shot": a["shot"],
                "first": max(a["before"]["first"], b["before"]["first"], left - 45),
                "last": min(a["after"]["last"], b["after"]["last"], right + 45),
                "uncertain_from": left + 1,
                "post_from": right,
                "peak": max(events, key=lambda q: q["ios"])["peak"],
            }
        )
    incidence = Counter(k for e in evidence for k in e["ids"])
    return [e for e in evidence if all(incidence[k] == 1 for k in e["ids"])]


def local_hypothesis(event, i, track):
    """A one-to-one permutation on the exit flank. Missing rows remain missing."""
    if track not in event["ids"] or not event["first"] <= i <= event["last"]:
        return None
    if i < event["uncertain_from"]:
        return track
    if i < event["post_from"]:
        return None
    return next(k for k in event["ids"] if k != track)
