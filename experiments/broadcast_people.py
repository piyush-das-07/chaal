"""Offline kit, duplicate-box and fragmentation diagnostics for the preserved broadcast."""

import itertools
import json
import time
from collections import Counter, defaultdict
from math import dist
from pathlib import Path

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from experiments.broadcast_evidence import CACHE, SOURCE
from src.teams.local_kits import TEAMS, classify_track, duplicate_hypotheses, fit

OUT = Path("exports/broadcast_replay_v1")


def blocks():
    for path in sorted((CACHE / "blocks").glob("*.json")):
        yield from json.loads(path.read_bytes())


def metrics(rows, field):
    result = {}
    for t in TEAMS:
        tp = sum(p[field] == t == p["truth"] for p in rows)
        pred = sum(p[field] == t for p in rows)
        truth = sum(p["truth"] == t for p in rows)
        result[t] = {
            "precision": tp / pred if pred else None,
            "recall": tp / truth if truth else None,
        }
    return {
        "per_team": result,
        "correct": sum(p[field] == p["truth"] for p in rows),
        "n": len(rows),
        "withheld": sum(p[field] not in TEAMS for p in rows),
        "balanced_accuracy": sum(result[t]["recall"] for t in TEAMS) / 2
        if all(result[t]["recall"] is not None for t in TEAMS)
        else None,
    }


def review_cases(tracks):
    """Development crop inspection, not independent labels or player identification."""
    rows = []
    # Read visually from the pre-experiment source montage. Skip the ambiguous final
    # partly obscured crop of 3. The team names refer to this broadcast's palette.
    for key, first_yellow in [(3, 4), (12, 12), (809, 5)]:
        track = tracks[key]
        for i in range(24):
            if key == 3 and i == 23:
                continue
            p = track[round(i * (len(track) - 1) / 23)]
            rows.append(
                {
                    "id": key,
                    "frame": p["frame"],
                    "truth": TEAMS[int(i >= first_yellow)],
                    "team": p["team"],
                    "local": p["local"],
                    "overlap": p["overlap"],
                }
            )
    return {
        "rows": rows,
        "saved": metrics(rows, "team"),
        "experimental": metrics(rows, "local"),
    }


def raw_evidence(i, p, q):
    """Match duplicate hypotheses back to distinct post-NMS boxes in native pixels."""
    raw = json.loads((SOURCE / "person_predictions" / f"{i:06}.json").read_bytes())
    people = [v for v in raw["predictions"] if v["class_id"] != 0]
    indices = []
    for item in (p, q):
        best = min(
            range(len(people)),
            key=lambda k: dist(people[k]["xyxy"], item["box"]),
            default=None,
        )
        if best is None or dist(people[best]["xyxy"], item["box"]) > 10:
            return "unresolved"
        indices.append(best)
    if len(set(indices)) == 1:
        return "unresolved"
    return (
        "different_classes"
        if len({people[j]["class_id"] for j in indices}) == 2
        else "same_class"
    )


def main():
    start = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    tracks = defaultdict(list)
    frames = []
    for f in blocks():
        assert f["frame"] == len(frames)
        for p in f["players"]:
            p["frame"] = f["frame"]
            tracks[p["id"]].append(p)
        frames.append((f["players"], f["pairs"]))
    assert len(frames) == 8932 and len(tracks) == 1405
    lengths = {key: len(v) for key, v in tracks.items()}
    changes = []
    with threadpool_limits(2):
        centers = fit(p for rows in tracks.values() for p in rows)
    print("centers", centers, flush=True)
    for rows in tracks.values():
        changes.extend(classify_track(rows, centers))
    pairs = Counter()
    raw = Counter()
    counts = Counter()
    periods = []
    current = {}
    casualties = []
    disagreements = []
    with (OUT / "people.jsonl").open("w") as stream:
        for i, (people, overlaps) in enumerate(frames):
            flagged = duplicate_hypotheses(people, overlaps, lengths)
            ids = {p["id"] for p in people}
            now = set()
            for a, b, ios, iou in overlaps:
                x, y = people[a], people[b]
                key = tuple(sorted((x["id"], y["id"])))
                now.add(key)
                if key not in current:
                    current[key] = {
                        "first": i,
                        "last": i,
                        "peak": i,
                        "ids": key,
                        "ios": 0,
                        "iou": 0,
                    }
                    periods.append(current[key])
                ev = current[key]
                ev["last"] = i
                if ios > ev["ios"]:
                    ev.update(peak=i, ios=ios, iou=iou)
                pairs["partial" if ios < 0.6 else "severe"] += 1
                if iou >= 0.8:
                    pairs["near_duplicate"] += 1
                    raw[raw_evidence(i, x, y)] += 1
                if "REFEREE" in (x["role"], y["role"]):
                    pairs["referee"] += 1
                if x["team"] in TEAMS and y["team"] in TEAMS:
                    pairs[
                        "same_saved_team"
                        if x["team"] == y["team"]
                        else "opposite_saved_team"
                    ] += 1
            for key in list(current):
                if key not in now:
                    event = current.pop(key)
                    if not ids.issuperset(key):
                        event["missing_next"] = sorted(set(key) - ids)
                        casualties.append(event)
            rows = []
            for p in people:
                dup = p["id"] in flagged
                counts["observations"] += 1
                counts["possible_duplicate"] += dup
                counts["unknown_local"] += p["local"] not in TEAMS
                counts["partial"] += 0.2 <= p["overlap"] < 0.6
                counts["severe"] += p["overlap"] >= 0.6
                counts["outside_or_unmapped"] += p["inside"] is not True
                if (
                    p["team"] in TEAMS
                    and p["local"] in TEAMS
                    and p["local"] != p["team"]
                ):
                    counts["kit_disagreement"] += 1
                    if p["frame"] % 30 == 0:
                        disagreements.append([i, p["id"], p["team"], p["local"]])
                rows.append(
                    [p["id"], p["local"], p["agreement"], p["overlap"], int(dup)]
                )
            stream.write(json.dumps(rows, separators=(",", ":")) + "\n")
    for ev in changes:
        a, b = ev["before"]["last"], ev["after"]["first"]
        near = [p for p in tracks[ev["id"]] if a - 10 <= p["frame"] <= b + 10]
        ev["near_max_overlap"] = max(p["overlap"] for p in near)
        ev["near_max_gap"] = max(
            (r["frame"] - l["frame"] - 1 for l, r in itertools.pairwise(near)),
            default=0,
        )
    cases = review_cases(tracks)
    short = [v for v in tracks.values() if len(v) < 10]
    summary = {
        "frames": len(frames),
        "counts": counts,
        "pair_frames": pairs,
        "high_iou_raw_evidence": raw,
        "episodes": len(periods),
        "disappearance_after_overlap": len(casualties),
        "tracks": len(tracks),
        "shots": sorted({v[0]["shot"] for v in tracks.values()}),
        "track_observation_percentiles": dict(
            zip(
                ["p25", "median", "p75", "p95", "max"],
                np.percentile(list(lengths.values()), [25, 50, 75, 95, 100]).tolist(),
                strict=True,
            )
        ),
        "singleton": sum(n == 1 for n in lengths.values()),
        "short_lt10": len(short),
        "short_start_roles": Counter(v[0]["role"] for v in short),
        "short_first_near_edge": sum(
            v[0]["box"][0] < 30 or v[0]["box"][2] > 1890 for v in short
        ),
        "short_first_overlap": sum(v[0]["overlap"] >= 0.2 for v in short),
        "short_first_off_or_unknown": sum(v[0]["inside"] is not True for v in short),
        "kit_centers": centers,
        "kit_breaks": len(changes),
        "ids_with_breaks": len({e["id"] for e in changes}),
        "breaks_near_overlap": sum(e["near_max_overlap"] >= 0.2 for e in changes),
        "reported": [e for e in changes if e["id"] in (3, 12, 809)],
        "saved": cases["saved"],
        "local": cases["experimental"],
        "seconds": time.perf_counter() - start,
        "rss_at_end": psutil.Process().memory_info().rss,
    }
    for name, data in [
        ("overlaps", periods),
        ("kit_changes", changes),
        ("case_study", cases),
        ("people_report", summary),
        ("disagreements", disagreements),
    ]:
        (OUT / f"{name}.json").write_text(json.dumps(data, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
