"""Read-only dashboard summaries of saved observations. No engine changes."""

import time
from collections import Counter
from math import isfinite


def summarize(repo, key, start=0, end=None, ids=(), team=""):
    record = repo.matches[key]
    summary = record["summary"]
    meta = summary["video_metadata"]
    n = meta["frame_count"]
    end = n - 1 if end is None else min(n - 1, end)
    if not 0 <= start <= end:
        raise ValueError("Invalid source interval")
    geometry = summary.get("geometry", {})
    futsal = geometry.get("sport") == "futsal"
    length = geometry.get("length_metres", 40.0 if futsal else 105.0)
    width = geometry.get("width_metres", 20.0 if futsal else 68.0)
    metadata = meta | {
        "sport": geometry.get("sport", "football"),
        "dimensions_metres": {"length": length, "width": width},
    }
    totals = Counter()
    tracks = {}
    timeline = {}
    bins = {}
    began = time.perf_counter()
    for page in range(start // 300, end // 300 + 1):
        try:
            frames = repo.frames(key, page)["frames"]
        except KeyError:
            continue
        for frame in frames:
            i = frame["frame"]
            if not start <= i <= end:
                continue
            totals["frames"] += 1
            bucket = timeline.setdefault(
                i // 30,
                {
                    "start_frame": i,
                    "end_frame": i,
                    "frames": 0,
                    "calibrated_frames": 0,
                    "ball_frames": 0,
                    "player_frames": 0,
                    "observations": 0,
                    "mapped_observations": 0,
                    "uncertain_player_observations": 0,
                    "cuts": [],
                },
            )
            bucket["end_frame"] = i
            bucket["frames"] += 1
            mapped = False
            people = 0
            seen = set()
            for p in frame["players"]:
                identity = p["original_track_id"]
                if ids and identity not in ids or team and p["team"] != team:
                    continue
                people += 1
                totals["player_observations"] += 1
                bucket["observations"] += 1
                if p["team"] not in {"TEAM_1", "TEAM_2"}:
                    totals["unknown_team_observations"] += 1
                overlap = p["quality"]["overlap"]
                confidence = p["confidence"]["detection"]
                if (
                    p["role"] == "UNKNOWN"
                    or overlap is not None
                    and overlap >= 0.35
                    or confidence is not None
                    and confidence < 0.3
                ):
                    bucket["uncertain_player_observations"] += 1
                pitch = p["pitch"]
                valid = pitch is not None and isfinite(pitch["x"] + pitch["y"])
                if valid:
                    totals["mapped_observations"] += 1
                    bucket["mapped_observations"] += 1
                    mapped = True
                t = tracks.setdefault(
                    identity,
                    {
                        "id": identity,
                        "team_counts": Counter(),
                        "role_counts": Counter(),
                        "observations": 0,
                        "mapped_observations": 0,
                        "first_frame": i,
                        "last_frame": i,
                        "sum_x": 0.0,
                        "sum_y": 0.0,
                        "confidence_sum": 0.0,
                        "confidence_n": 0,
                        "overlap_sum": 0.0,
                        "overlap_n": 0,
                        "visible_frames": 0,
                        "inbounds_n": 0,
                        "points": [],
                    },
                )
                t["team_counts"][p["team"]] += 1
                t["role_counts"][p["role"]] += 1
                t["observations"] += 1
                t["last_frame"] = i
                if identity not in seen:
                    t["visible_frames"] += 1
                    seen.add(identity)
                if confidence is not None:
                    t["confidence_sum"] += confidence
                    t["confidence_n"] += 1
                if overlap is not None:
                    t["overlap_sum"] += overlap
                    t["overlap_n"] += 1
                if valid:
                    t["mapped_observations"] += 1
                    if abs(pitch["x"]) <= length / 2 and abs(pitch["y"]) <= width / 2:
                        t["sum_x"] += pitch["x"]
                        t["sum_y"] += pitch["y"]
                        t["inbounds_n"] += 1
                        if identity in ids and i % 3 == 0 and len(t["points"]) < 3000:
                            t["points"].append(
                                {"x": pitch["x"], "y": pitch["y"], "frame": i}
                            )
                        if p["role"] in {"OUTFIELD_PLAYER", "GOALKEEPER"}:
                            group = bins.setdefault(
                                p["team"], {"bins": [0] * 1176, "observations": 0}
                            )
                            col = min(41, max(0, int((pitch["x"] / length + 0.5) * 42)))
                            row = min(27, max(0, int((pitch["y"] / width + 0.5) * 28)))
                            group["bins"][row * 42 + col] += 1
                            group["observations"] += 1
            totals["frames_with_mapping"] += mapped
            totals["frames_with_players"] += people > 0
            totals["frames_with_ball"] += frame["ball"] is not None
            bucket["calibrated_frames"] += frame["calibration"]["available"]
            bucket["player_frames"] += people > 0
            bucket["ball_frames"] += frame["ball"] is not None
            if frame.get("cut"):
                bucket["cuts"].append(i)
    for t in tracks.values():
        t["average_pitch"] = (
            [t["sum_x"] / t["inbounds_n"], t["sum_y"] / t["inbounds_n"]]
            if t["inbounds_n"]
            else None
        )
        t["visible_seconds"] = t["visible_frames"] / meta["fps"]
        t["coverage_fraction"] = t["mapped_observations"] / max(1, t["observations"])
        for kind in ("confidence", "overlap"):
            t[
                "mean_detection_confidence" if kind == "confidence" else "mean_overlap"
            ] = t[kind + "_sum"] / t[kind + "_n"] if t[kind + "_n"] else None
        for attr in (
            "sum_x",
            "sum_y",
            "confidence_sum",
            "confidence_n",
            "overlap_sum",
            "overlap_n",
        ):
            t.pop(attr)
    totals["unique_tracklets"] = sum(k is not None for k in tracks)
    for k in (
        "frames",
        "player_observations",
        "mapped_observations",
        "frames_with_mapping",
        "frames_with_ball",
        "unique_tracklets",
        "unknown_team_observations",
    ):
        totals.setdefault(k, 0)
    return {
        "schema_version": 1,
        "analysis_id": key,
        "metadata": metadata,
        "totals": totals,
        "tracks": list(tracks.values()),
        "timeline": list(timeline.values()),
        "scope": {
            "start_frame": start,
            "end_frame": end,
            "description": "Saved analysed frames; original tracklets",
        },
        "spatial": {
            "grid": {"columns": 42, "rows": 28, "length": length, "width": width},
            "teams": bins,
            "units": "observation count; incomplete sampling is not elapsed occupation",
            "non_players_excluded": True,
        },
        "provenance": {
            "source": "Saved analysis only",
            "identity": "Original unvalidated tracklets",
            "mapping": "Availability is not positional accuracy",
            "ball": "Saved candidates; active-ball identity unverified",
            "team_reliability": "Votes and roles are upstream estimates",
            "rendered_seconds": time.perf_counter() - began,
        },
        "exports": {
            name: f"/export/{key}/{name}"
            for name in ("player_positions.csv", "summary.json", "observations.json")
            if (record["folder"] / name).exists()
        },
    }
