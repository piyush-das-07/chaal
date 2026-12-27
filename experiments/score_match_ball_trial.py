"""Score frozen candidate pools once reviewed development labels are available."""

import argparse
import json
from math import dist, isfinite
from pathlib import Path
from statistics import mean


def evaluate(items, reviews):
    by_key = {(r["video_sha256"], r["frame"]): r for r in reviews}
    expected = {(r["video_sha256"], r["frame"]) for r in items}
    if set(by_key) != expected or len(by_key) != len(reviews):
        raise ValueError("Review each requested frame exactly once")
    report = {}
    for row in items:
        review = by_key[row["video_sha256"], row["frame"]]
        state = review["visibility"]
        if not review["reviewed"] or state not in {
            "visible",
            "absent",
            "out_of_view",
            "uncertain",
            "occluded",
        }:
            raise ValueError("Incomplete review")
        if state in {"uncertain", "occluded"}:
            continue
        visible = state == "visible"
        point = review.get("center_pixels")
        if visible and (
            not point
            or len(point) != 2
            or not all(
                isfinite(v) and 0 <= v < limit
                for v, limit in zip(point, (1920, 1080), strict=True)
            )
        ):
            raise ValueError("Visible ball requires a point in the native image")
        for name, run in row["candidates"].items():
            totals = report.setdefault(
                name, {"frames": 0, "visible": 0, "count": 0, "errors": []}
            )
            totals["frames"] += 1
            totals["visible"] += visible
            totals["count"] += len(run["peaks"])
            if visible:
                error = min(
                    (dist(p[1:], point) for p in run["peaks"]), default=float("inf")
                )
                if error <= 20:
                    totals["errors"].append(error)
    for totals in report.values():
        hits = len(totals["errors"])
        totals.update(
            recall=hits / totals["visible"] if totals["visible"] else None,
            precision=hits / totals["count"] if totals["count"] else None,
            fp_per_frame=(totals["count"] - hits) / totals["frames"],
            mean_matched_px=mean(totals["errors"]) if hits else None,
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    pools = json.loads(
        Path("exports/match_ball_frames_v1/frozen_candidates.json").read_bytes()
    )
    print(
        json.dumps(
            evaluate(pools["items"], json.loads(args.review.read_bytes())["items"]),
            indent=2,
        )
    )
