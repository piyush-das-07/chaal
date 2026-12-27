"""Locate overlap/occlusion review windows without inferring true identities."""

from collections import defaultdict
from math import isfinite


def overlap_fraction(first, second):
    """Intersection over smaller area catches partial overlaps, not just duplicate boxes."""
    values = [[row.get("bbox_"+name) for name in ("x1", "y1", "x2", "y2")]
              for row in (first, second)]
    if any(not isinstance(value, (int, float)) or not isfinite(value) for box in values for value in box):
        return 0.
    (a,b,c,d), (x,y,z,w) = values
    area = min(max(0,c-a)*max(0,d-b), max(0,z-x)*max(0,w-y))
    intersection = max(0,min(c,z)-max(a,x)) * max(0,min(d,w)-max(b,y))
    return intersection / area if area else 0.


def review_overlaps(frames, minimum_fraction=.2):
    """Rank actual overlapping observations; disappearances are hypotheses, not GT events."""
    if not 0 < minimum_fraction <= 1:
        raise ValueError("Overlap threshold must be in (0,1].")
    episodes, active = defaultdict(list), {}
    for frame in frames:
        rows = [row for row in frame["players"] if row.get("track_id") is not None]
        scopes = {(row.get("tracking_shot", 0), row["track_id"]) for row in rows}
        shots = {key[0] for key in scopes}
        for pair, last in active.items():
            if (not frame.get("shot_boundary_suspected") and pair[0][0] in shots
                    and last["frame"] == frame["frame"]-1 and any(key not in scopes for key in pair)):
                episodes[pair].append({"frame": frame["frame"], "event": "disappearance_after_overlap",
                                       "status": "review hypothesis, not verified occlusion"})
        current = {}
        for index, first in enumerate(rows):
            for second in rows[index+1:]:
                if first.get("tracking_shot", 0) != second.get("tracking_shot", 0):
                    continue
                pair = tuple(sorted(((first.get("tracking_shot",0), first["track_id"]),
                                     (second.get("tracking_shot",0), second["track_id"]))))
                if pair[0] == pair[1]:
                    continue
                fraction = overlap_fraction(first, second)
                if fraction >= minimum_fraction:
                    event = {"frame": frame["frame"], "overlap_fraction": fraction,
                             "event": "box_overlap", "status": "observations only"}
                    episodes[pair].append(event)
                    current[pair] = event
        active = current
    results = [{"shot": pair[0][0], "track_ids": [pair[0][1], pair[1][1]], "events": events,
                "maximum_overlap": max((row.get("overlap_fraction",0) for row in events),default=0)}
               for pair, events in episodes.items()]
    return {"status": "Review candidates only; no ID merge or HOTA/IDF1 claim",
            "threshold": minimum_fraction,
            "pairs": sorted(results, key=lambda row: row["maximum_overlap"], reverse=True)}
