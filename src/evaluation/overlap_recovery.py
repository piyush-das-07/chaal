"""Cached proposal retention and local-ID support; never identity accuracy.

Anchors come from a fixed detector-only grid, including non-emitted proposals.
Tracker IDs are resolved independently in each arm at the same raw index.
"""

from collections import Counter, defaultdict
from math import isfinite

from src.evaluation.player_overlap import overlap_fraction


def _groups(candidates, severe):
    boxes = [dict(zip(("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"), p["box"], strict=True))
             for p in candidates]
    groups = {}
    for i, candidate in enumerate(candidates):
        others = [(j, overlap_fraction(boxes[i], b)) for j, b in enumerate(boxes) if j != i]
        maximum = max((v for _, v in others), default=0.0)
        conflict = any(v >= .8 and candidates[j]["class_id"] != candidate["class_id"]
                       for j, v in others)
        groups[candidate["index"]] = {
            "risk": "severe" if maximum >= severe else "below_severe",
            "confidence_band": "high" if candidate["confidence"] >= .5 else "low",
            "cross_role_conflict": conflict,
            "max_ios": maximum,
        }
    return groups


def audit_overlap_recovery(frames, windows, phase_frames=5, severe=.35):
    """Use before=[-5,-1], during=[0,4], after=[5,9] with default parameters.

    Grid spacing is three phase lengths, starting five frames after each window
    start. Select all person candidates, without consulting tracking outcomes.
    Windows are half-open and separate tracker namespaces. Missing source frames
    or invalid raw-to-tracker links raise rather than becoming dropout evidence.
    """
    if type(phase_frames) is not int or phase_frames < 1 or not 0 < severe <= 1:
        raise ValueError("Invalid phase length or overlap fraction")
    expected = []
    for first, last in windows:
        if type(first) is not int or type(last) is not int or not 0 <= first < last:
            raise ValueError("Invalid source window")
        expected.extend(range(first, last))
    if len(set(expected)) != len(expected):
        raise ValueError("Overlapping source windows")
    if len(frames) != len(expected) or [f["frame"] for f in frames] != expected:
        raise ValueError("Complete ordered source windows required")
    arms = set(frames[0]["arms"]) if frames else set()
    if not arms:
        raise ValueError("Tracker arms required")
    by_frame, groups, links, identities = {}, {}, {}, {}
    proposal_counts = defaultdict(Counter)
    for frame in frames:
        number = frame["frame"]
        candidates = frame["candidates"]
        indices = [p["index"] for p in candidates]
        if len(indices) != len(set(indices)) or any(type(i) is not int or i < 0 for i in indices):
            raise ValueError("Duplicate or invalid raw detector index")
        for candidate in candidates:
            box = candidate["box"]
            if (len(box) != 4 or not all(isinstance(x, (int, float)) and isfinite(x) for x in box)
                    or box[2] <= box[0] or box[3] <= box[1]
                    or candidate["class_id"] not in (1, 2, 3)
                    or not .1 <= candidate["confidence"] <= 1):
                raise ValueError("Invalid person candidate")
        if set(frame["arms"]) != arms:
            raise ValueError("Inconsistent tracker arms")
        by_frame[number] = frame
        groups[number] = _groups(candidates, severe)
        links[number], identities[number] = {}, {}
        for arm, rows in frame["arms"].items():
            raw = [r["index"] for r in rows]
            ids = [r["id"] for r in rows]
            if (len(set(raw)) != len(raw) or len(set(ids)) != len(ids)
                    or not set(raw) <= set(indices)
                    or any(type(i) is not int or i < 0 for i in ids)):
                raise ValueError("Duplicate or unregistered tracker link")
            links[number][arm] = dict(zip(raw, ids, strict=True))
            identities[number][arm] = set(ids)
            for candidate in candidates:
                g = groups[number][candidate["index"]]
                key = (arm, g["risk"], g["confidence_band"], g["cross_role_conflict"])
                proposal_counts[key]["proposals"] += 1
                proposal_counts[key]["emitted"] += candidate["index"] in links[number][arm]
    events = []
    offsets = {"before": range(-phase_frames, 0), "during": range(phase_frames),
               "after": range(phase_frames, 2 * phase_frames)}
    for first, last in windows:
        for anchor in range(first + phase_frames, last - 2 * phase_frames + 1, 3 * phase_frames):
            for candidate in by_frame[anchor]["candidates"]:
                index = candidate["index"]
                event = {"window_start": first, "frame": anchor, "raw_index": index,
                         **groups[anchor][index], "arms": {}}
                for arm in sorted(arms):
                    local_id = links[anchor][arm].get(index)
                    support = None if local_id is None else {
                        phase: sum(local_id in identities[anchor + d][arm] for d in ds)
                        for phase, ds in offsets.items()
                    }
                    event["arms"][arm] = {"anchor_id": local_id, "phase_support": support}
                events.append(event)
    summaries = defaultdict(Counter)
    for event in events:
        for arm, result in event["arms"].items():
            key = (arm, event["risk"], event["confidence_band"], event["cross_role_conflict"])
            count = summaries[key]
            count["anchors"] += 1
            count["anchor_emitted"] += result["anchor_id"] is not None
            if result["phase_support"] is not None:
                for phase, support in result["phase_support"].items():
                    count[phase + "_supported_frames"] += support
                    count[phase + "_full_support"] += support == phase_frames

    def records(counts):
        return [{"arm": a, "risk": r, "confidence_band": c, "cross_role_conflict": d,
                 **dict(values)} for (a, r, c, d), values in sorted(counts.items())]

    return {
        "status": "Proposal retention and same-local-ID support only; no identity ground truth",
        "parameters": {"phase_frames": phase_frames, "severe_ios": severe,
                       "high_confidence": .5, "cross_role_conflict_ios": .8,
                       "grid_step": 3 * phase_frames},
        "frames": len(frames), "windows": windows,
        "proposal_retention": records(proposal_counts), "anchor_summary": records(summaries),
        "events": events,
    }
