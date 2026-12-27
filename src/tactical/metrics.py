"""Positional measurements on observed subsets, with explicit unavailable states."""

from collections import Counter, defaultdict
from math import isfinite

import numpy as np

from src.evaluation.team_shape import observed_team_shapes

TEAMS = ("TEAM_1", "TEAM_2")
FORMATIONS = {
    "football": (
        (4, 4, 2),
        (4, 3, 3),
        (4, 2, 3, 1),
        (3, 5, 2),
        (3, 4, 3),
        (4, 1, 4, 1),
        (5, 3, 2),
    ),
    "futsal": ((1, 2, 1), (2, 2), (3, 1)),
}


def accepted(players, length, width):
    """Retain finite mapped outfield observations and reject ambiguous duplicate IDs."""
    counts = Counter(p.get("track_id") for p in players)
    return [
        p
        for p in players
        if p.get("role") == "OUTFIELD_PLAYER"
        and p.get("team") in TEAMS
        and p.get("track_id") is not None
        and counts[p["track_id"]] == 1
        and p.get("calibration_reliable") is True
        and p.get("inside_pitch") is True
        and all(
            isinstance(p.get(k), (int, float)) and isfinite(p[k])
            for k in ("pitch_x", "pitch_y")
        )
        and abs(p["pitch_x"]) <= length / 2
        and abs(p["pitch_y"]) <= width / 2
    ]


def zones(x, y, length, width):
    """Absolute coordinate thirds, independent of an unknown attacking direction."""
    col = min(2, max(0, int((x / length + 0.5) * 3)))
    row = min(2, max(0, int((y / width + 0.5) * 3)))
    return row * 3 + col


def tactical_lines(rows, direction, sport, length):
    """Experimental spatial partition, requiring all expected outfield observations.

    Enumerate common formation counts and minimize within-line x variance.
    Require separation and a clear fit margin. This is not a learned role model.
    """
    if direction not in (-1, 1):
        return {"available": False, "reason": "Select attacking direction"}
    expected = 4 if sport == "futsal" else 10
    if len(rows) != expected:
        return {"available": False, "reason": "Incomplete outfield visibility"}
    ordered = sorted(rows, key=lambda p: direction * p["pitch_x"])
    x = np.array([direction * p["pitch_x"] for p in ordered])
    fits = []
    for counts in FORMATIONS[sport]:
        groups = np.split(np.arange(len(x)), np.cumsum(counts)[:-1])
        centers = [float(x[g].mean()) for g in groups]
        gaps = np.diff(centers)
        if min(gaps) < length * 0.035:
            continue
        cost = float(sum(np.sum((x[g] - x[g].mean()) ** 2) for g in groups))
        # Penalize additional lines so one-player partitions do not always win.
        cost += len(groups) * (length * 0.035) ** 2
        fits.append((cost, counts, groups, centers))
    fits.sort(key=lambda fit: fit[0])
    if not fits or len(fits) > 1 and fits[1][0] - fits[0][0] < (length * 0.02) ** 2:
        return {"available": False, "reason": "Ambiguous spatial partition"}
    cost, counts, groups, centers = fits[0]
    return {
        "available": True,
        "candidate": "-".join(map(str, counts)),
        "status": "Experimental spatial arrangement; physical identities unverified",
        "confidence": None,
        "fit_cost_square_metres": cost,
        "lines": [
            {
                "track_ids": [ordered[i]["track_id"] for i in g],
                "height_from_own_goal_metres": centers[k] + length / 2,
                "points": [
                    [ordered[i]["pitch_x"], ordered[i]["pitch_y"]]
                    for i in sorted(g, key=lambda i: ordered[i]["pitch_y"])
                ],
            }
            for k, g in enumerate(groups)
        ],
        "line_distances_metres": np.diff(centers).tolist(),
        "defensive_line_height_metres": centers[0] + length / 2,
        "attacking_line_height_metres": centers[-1] + length / 2,
        "midfield_line_heights_metres": [v + length / 2 for v in centers[1:-1]],
    }


def frame_metrics(frame, geometry, directions=None, spatial=False):
    """Every geometric result describes visible accepted players only."""
    length, width, sport = geometry["length"], geometry["width"], geometry["sport"]
    directions = directions or {}
    rows = accepted(frame["players"], length, width)
    shapes = observed_team_shapes(rows, length, width)
    points = np.array([[p["pitch_x"], p["pitch_y"]] for p in rows]).reshape(-1, 2)
    distance = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    individuals = []
    for i, p in enumerate(rows):
        same = [j for j, q in enumerate(rows) if q["team"] == p["team"] and i != j]
        opponents = [j for j, q in enumerate(rows) if q["team"] != p["team"]]
        center = shapes[p["team"]].get("centroid_metres")
        individuals.append(
            {
                "track_id": p["track_id"],
                "shot": p.get("shot", 0),
                "team_confidence": p.get("team_confidence"),
                "detection_confidence": p.get("detection_confidence"),
                "calibration_reliable": True,
                "coordinate_status": "Estimated mapped ground-contact proxy",
                "identity_status": "Original unverified tracklet",
                "team": p["team"],
                "x": p["pitch_x"],
                "y": p["pitch_y"],
                "zone": zones(p["pitch_x"], p["pitch_y"], length, width),
                "centroid_distance_metres": None
                if center is None
                else float(np.linalg.norm(points[i] - center)),
                "nearest_teammate_metres": min(distance[i, same]).item()
                if same
                else None,
                "nearest_opponent_metres": min(distance[i, opponents]).item()
                if opponents
                else None,
            }
        )
    for team, shape in shapes.items():
        group = [p for p in rows if p["team"] == team]
        shape["expected_outfield"] = 4 if sport == "futsal" else 10
        shape["coverage_fraction"] = len(group) / shape["expected_outfield"]
        shape["scope"] = "Visible subset; estimated mapping and team labels"
        shape["formation"] = tactical_lines(group, directions.get(team), sport, length)
        shape["zone_counts"] = [
            sum(zones(p["pitch_x"], p["pitch_y"], length, width) == z for p in group)
            for z in range(9)
        ]
        if shape["available"]:
            xy = np.array(shape["points"])
            pair = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
            shape["average_pair_distance_metres"] = float(
                pair[np.triu_indices(len(xy), 1)].mean()
            )
            shape["longitudinal_spread_metres"] = float(xy[:, 0].std())
            shape["transverse_spread_metres"] = float(xy[:, 1].std())
    centers = [s.get("centroid_metres") for s in shapes.values()]
    result = {
        "frame": frame["frame"],
        "timestamp": frame["timestamp"],
        "cut": frame.get("cut", False),
        "teams": shapes,
        "individuals": individuals,
        "accepted_players": len(rows),
        "observed_players": len(frame["players"]),
        "mapping_status": "Saved estimated positions; independent accuracy unverified",
        "projection_available": frame.get("calibration", {}).get(
            "projection_available", False
        ),
        "centroid_distance_metres": float(np.linalg.norm(np.subtract(*centers)))
        if all(c is not None for c in centers)
        else None,
        "physical_performance": {
            "available": False,
            "reason": "Identity and metric mapping not independently validated",
        },
        "ball_events": {
            "available": False,
            "reason": "Ball/player linkage not validated",
        },
    }
    if spatial:
        result["spatial"] = spatial_grid(rows, length, width)
    return result


def spatial_grid(rows, length, width, cols=24, bins=16):
    """Sampled Voronoi proximity, density and local counts, never possession."""
    if not rows or not all(any(p["team"] == t for p in rows) for t in TEAMS):
        return {
            "available": False,
            "reason": "Need accepted observations from both teams",
        }
    points = np.array([[p["pitch_x"], p["pitch_y"]] for p in rows])
    x, y = np.meshgrid(
        (np.arange(cols) + 0.5) * length / cols - length / 2,
        (np.arange(bins) + 0.5) * width / bins - width / 2,
    )
    cells = np.c_[x.ravel(), y.ravel()]
    distances = np.linalg.norm(cells[:, None] - points[None, :], axis=2)
    masks = [np.array([p["team"] == team for p in rows]) for team in TEAMS]
    nearest = np.stack([distances[:, mask].min(axis=1) for mask in masks], axis=1)
    owners = np.where(
        np.abs(nearest[:, 0] - nearest[:, 1]) < 1e-8,
        0,
        np.where(nearest[:, 0] < nearest[:, 1], 1, 2),
    )
    counts = [(distances[:, mask] <= 10).sum(axis=1) for mask in masks]
    return {
        "available": True,
        "columns": cols,
        "rows": bins,
        "owners": owners.tolist(),
        "nearest_distance_metres": distances.min(axis=1).tolist(),
        "local_advantage_10m": (counts[0] - counts[1]).tolist(),
        "free_space_threshold_metres": 10,
        "scope": "Sampled geometric proximity to visible players, not probabilistic pitch control",
    }


def aggregate(
    frames,
    geometry,
    fps,
    directions=None,
    selected_team="",
    selected_ids=(),
    sigma=1.4,
    metric_provider=None,
):
    """Time-weighted exposure without bridging missing frames or camera cuts."""
    if not isfinite(fps) or fps <= 0 or not 0 <= sigma <= 4:
        raise ValueError("Invalid fps or smoothing")
    frames = list(frames)
    tracks = defaultdict(list)
    heat = np.zeros((28, 42))
    team_values = defaultdict(list)
    frame_results = []
    cut_epoch = 0
    for frame in frames:
        if frame.get("cut"):
            cut_epoch += 1
        metric = (
            metric_provider(frame)
            if metric_provider
            else frame_metrics(frame, geometry, directions, spatial=True)
        )
        frame_results.append(metric)
        for team, shape in metric["teams"].items():
            if shape["available"]:
                team_values[team].append(shape)
        for p in metric["individuals"]:
            if (
                selected_team
                and p["team"] != selected_team
                or selected_ids
                and p["track_id"] not in selected_ids
            ):
                continue
            # A tracklet key includes camera shot; never transfer identity across cuts.
            original = next(
                q for q in frame["players"] if q.get("track_id") == p["track_id"]
            )
            key = ((original.get("shot", 0), cut_epoch), p["track_id"], p["team"])
            tracks[key].append(
                {**p, "frame": frame["frame"], "timestamp": frame["timestamp"]}
            )
            x = min(41, int((p["x"] / geometry["length"] + 0.5) * 42))
            y = min(27, int((p["y"] / geometry["width"] + 0.5) * 28))
            heat[y, x] += 1 / fps
    # Persist a spatial candidate only after one second of contiguous evidence.
    # This is a stability criterion rather than a calibrated confidence score.
    history = {team: [] for team in TEAMS}
    stable = {team: None for team in TEAMS}
    pending = {team: [] for team in TEAMS}
    previous_index = None
    for f in frame_results:
        if f["cut"] or previous_index is not None and f["frame"] != previous_index + 1:
            pending = {team: [] for team in TEAMS}
            stable = {team: None for team in TEAMS}
        previous_index = f["frame"]
        for team in TEAMS:
            formation = f["teams"][team]["formation"]
            candidate = formation.get("candidate")
            if not candidate:
                pending[team] = []
                stable[team] = None
            else:
                pending[team].append(candidate)
                pending[team] = pending[team][-max(1, int(np.ceil(fps))) :]
                counts = Counter(pending[team])
                winner, count = counts.most_common(1)[0]
                if len(pending[team]) >= fps and count / len(pending[team]) >= 0.8:
                    if winner != stable[team]:
                        history[team].append(
                            {
                                "frame": f["frame"],
                                "timestamp": f["timestamp"],
                                "candidate": winner,
                                "previous": stable[team],
                                "meaning": "Persistent visible spatial arrangement; not verified formation",
                            }
                        )
                    stable[team] = winner
            formation["stable_candidate"] = stable[team]
    summaries = []
    for ((shot, epoch), identity, team), rows in tracks.items():
        xy = np.array([[r["x"], r["y"]] for r in rows])
        mean = xy.mean(axis=0)
        summaries.append(
            {
                "shot": shot,
                "cut_epoch": epoch,
                "track_id": identity,
                "team": team,
                "observations": len(rows),
                "observed_seconds": len(rows) / fps,
                "average_position": mean.tolist(),
                "rms_deviation_metres": float(
                    np.sqrt(np.mean(np.sum((xy - mean) ** 2, axis=1)))
                ),
                "mean_centroid_distance_metres": (
                    float(
                        np.mean(
                            [
                                r["centroid_distance_metres"]
                                for r in rows
                                if r["centroid_distance_metres"] is not None
                            ]
                        )
                    )
                    if any(r["centroid_distance_metres"] is not None for r in rows)
                    else None
                ),
                "zone_seconds": [
                    sum(r["zone"] == z for r in rows) / fps for z in range(9)
                ],
                "points": rows,
                "identity_status": "Unverified tracklet within shot",
            }
        )
    if sigma:
        import cv2

        heat = cv2.GaussianBlur(heat, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    exposure = float(heat.sum())
    return {
        "schema_version": 1,
        "geometry": geometry,
        "frames": frame_results,
        "tracks": summaries,
        "frame_count": len(frames),
        "formation_history": history,
        "observed_duration_seconds": len(frames) / fps,
        "teams": {
            t: {
                "available_frames": len(values),
                "means": {
                    k: float(np.mean([s[k] for s in values]))
                    for k in (
                        "width_metres",
                        "depth_metres",
                        "convex_hull_area_square_metres",
                        "rms_radius_metres",
                        "average_pair_distance_metres",
                    )
                },
            }
            for t, values in team_values.items()
        },
        "heatmap": {
            "columns": 42,
            "rows": 28,
            "player_seconds": exposure,
            "probability": (heat / exposure if exposure else heat).ravel().tolist(),
            "sigma_cells": sigma,
            "normalization": "Per accepted player observation time",
        },
        "status": "Experimental visible-subset estimates",
        "filters": {
            "team": selected_team,
            "track_ids": list(selected_ids),
            "scope": "Heatmap and track summaries; team context retains all accepted observations",
        },
    }
