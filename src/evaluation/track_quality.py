"""Audit cached person tracks without modifying identities or running inference."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import pairwise
from math import hypot, isfinite
from pathlib import Path
from statistics import median


def finite_point(row, x="foot_x", y="foot_y"):
    values = (row.get(x), row.get(y))
    return all(isinstance(value, (int, float)) and isfinite(value) for value in values)


def audit(frames, residual_heights=2.0, minimum_pixels=40.0):
    """Separate observation accounting from unverified switch/camera warnings.

    Subtract median displacement of persistent IDs in consecutive frames as a
    translation-only camera proxy. Large remaining jumps are review candidates,
    not measured ID switches: zoom, parallax and detection noise can also cause them.
    """
    if residual_heights <= 0 or minimum_pixels <= 0:
        raise ValueError("Use positive audit thresholds.")
    tracks, flags, duplicates = defaultdict(list), [], []
    previous = {}
    previous_frame = None
    coverage, balls = Counter(), Counter()
    for frame in frames:
        index = frame["frame"]
        if previous_frame is not None and index <= previous_frame:
            raise ValueError("Source frame indices must be strictly increasing.")
        rows = frame["players"]
        ids = [row["track_id"] for row in rows if row.get("track_id") is not None]
        duplicate_ids = {key for key, count in Counter(ids).items() if count > 1}
        duplicates.extend({"frame": index, "track_id": key} for key in sorted(duplicate_ids))
        current = {row["track_id"]: row for row in rows
                   if row.get("track_id") is not None and row["track_id"] not in duplicate_ids}
        common = [key for key, row in current.items() if key in previous
                  and index == previous_frame + 1
                  and row.get("tracking_shot") == previous[key].get("tracking_shot")
                  and finite_point(row) and finite_point(previous[key])]
        if len(common) >= 4:
            offsets = [(current[key]["foot_x"] - previous[key]["foot_x"],
                        current[key]["foot_y"] - previous[key]["foot_y"]) for key in common]
            dx, dy = median(value[0] for value in offsets), median(value[1] for value in offsets)
            for key, (x, y) in zip(common, offsets, strict=True):
                row = current[key]
                height = (row.get("bbox_y2") or 0) - (row.get("bbox_y1") or 0)
                if height <= 0:
                    continue
                residual = hypot(x - dx, y - dy)
                limit = max(minimum_pixels, residual_heights * height)
                if residual > limit:
                    flags.append({"frame": index, "track_id": key,
                                  "residual_pixels": residual, "threshold_pixels": limit,
                                  "reason": "Review identity, camera motion or detection jitter."})
        for key, row in current.items():
            tracks[key].append((index, row))
        coverage["frames"] += 1
        coverage["person_observations"] += len(rows)
        coverage["mapped_observations"] += sum(finite_point(row, "pitch_x", "pitch_y") for row in rows)
        coverage["frames_with_mapping"] += any(finite_point(row, "pitch_x", "pitch_y") for row in rows)
        coverage["explicitly_off_pitch"] += sum(row.get("inside_pitch") is False for row in rows)
        balls[frame.get("ball_status", "not_recorded")] += 1
        previous, previous_frame = current, index
    details = []
    for key, values in sorted(tracks.items()):
        gaps = [b[0] - a[0] - 1 for a, b in pairwise(values) if b[0] > a[0] + 1]
        teams = Counter(row.get("team", "UNASSIGNED") for _, row in values)
        details.append({"track_id": key, "first_frame": values[0][0], "last_frame": values[-1][0],
                        "observations": len(values), "missing_frames_within_span": sum(gaps),
                        "gap_count": len(gaps), "team_counts": dict(teams),
                        "multiple_assigned_teams": sum(name.startswith("TEAM_") for name in teams) > 1})
    return {"status": "diagnostic only; no ground-truth identity/role evaluation",
            "parameters": {"residual_box_heights": residual_heights, "minimum_pixels": minimum_pixels},
            "coverage": dict(coverage), "local_track_count": len(tracks),
            "duplicate_ids": duplicates, "jump_review_candidates": flags,
            "ball_status_counts": dict(balls), "tracks": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads((args.run_dir / "observations.json").read_text(encoding="utf-8"))
    report = audit(data["frames"])
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print(json.dumps({key: value for key, value in report.items() if key not in
                      {"tracks", "jump_review_candidates", "duplicate_ids"}}, indent=2))
    print(f"Jump review candidates: {len(report['jump_review_candidates'])}")


if __name__ == "__main__":
    main()
