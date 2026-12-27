"""Validate explicit native-frame ball boxes without inventing supervision.

This checks annotation structure, not human truth or training rights. Call the
separate connected-source eligibility audit before admitting data to training.
Reviewed empty frames require an explicit state; missing boxes are never negatives.
"""

import math
from collections import Counter
from collections.abc import Mapping
from numbers import Real


def _integer(value, minimum):
    return type(value) is int and value >= minimum


def _valid_box(box, width, height):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    if not all(
        isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)
        for v in box
    ):
        return False
    x1, y1, x2, y2 = box
    return 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


def audit_ball_frame_labels(records):
    """Reject malformed/duplicate annotations; never clip boxes or widen points.

    Each record has source_sha256, frame_index, width/height, human review status
    and reviewer, label_format=native_ball_xyxy, state=boxes/reviewed_empty,
    and a boxes list. Coordinates use continuous native pixel edges: [0,width]
    and [0,height]. Duplicate source/frame keys invalidate all copies, including
    conflicting positive/empty labels. Returned acceptance is syntax only.
    """
    rows = list(records)
    keys = [
        (r.get("source_sha256"), r.get("frame_index"))
        if isinstance(r, Mapping)
        and isinstance(r.get("source_sha256"), str)
        and _integer(r.get("frame_index"), 0)
        else None
        for r in rows
    ]
    counts = Counter(k for k in keys if k is not None)
    decisions = []
    for i, record in enumerate(rows):
        reasons = []
        r = record if isinstance(record, Mapping) else {}
        digest = r.get("source_sha256")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            reasons.append("invalid_source_sha256")
        if not _integer(r.get("frame_index"), 0):
            reasons.append("invalid_frame_index")
        if keys[i] is not None and counts[keys[i]] > 1:
            reasons.append("duplicate_source_frame")
        dimensions_valid = all(_integer(r.get(k), 1) for k in ("width", "height"))
        if not dimensions_valid:
            reasons.append("invalid_native_dimensions")
        if (
            r.get("review_status") != "human_verified"
            or not isinstance(r.get("reviewed_by"), str)
            or not r["reviewed_by"].strip()
        ):
            reasons.append("missing_human_review_provenance")
        if r.get("label_format") != "native_ball_xyxy":
            reasons.append("native_ball_box_format_unconfirmed")
        boxes = r.get("boxes")
        state = r.get("state")
        if not isinstance(boxes, list):
            reasons.append("missing_or_invalid_boxes_list")
        elif state == "reviewed_empty":
            if boxes:
                reasons.append("empty_state_has_boxes")
        elif state == "boxes":
            if not boxes:
                reasons.append("positive_state_has_no_boxes")
            elif dimensions_valid and not all(
                _valid_box(b, r["width"], r["height"]) for b in boxes
            ):
                reasons.append("invalid_native_box")
        else:
            reasons.append("missing_or_invalid_reviewed_state")
        decisions.append({"record_index": i, "valid": not reasons, "reasons": reasons})
    return {
        "status": "structural validation only; source eligibility and review truth required",
        "records": len(rows),
        "valid_indices": [d["record_index"] for d in decisions if d["valid"]],
        "decisions": decisions,
        "blocker_counts": dict(Counter(r for d in decisions for r in d["reasons"])),
    }
