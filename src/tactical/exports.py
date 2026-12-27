"""Deterministic CSV/JSON and short diagnostic video exports from saved observations."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from src.tactical.render import pitch_image, video_overlay
from src.tactical.repository import TacticalRepository


def tables(report):
    """Flatten all scalar positional outputs, keeping nested JSON alongside CSV."""
    teams, people, lines = [], [], []
    for frame in report["frames"]:
        for team, shape in frame["teams"].items():
            center = shape.get("centroid_metres", [None, None])
            teams.append(
                {
                    "frame": frame["frame"],
                    "timestamp": frame["timestamp"],
                    "team": team,
                    "centroid_x": center[0],
                    "centroid_y": center[1],
                    "formation_candidate": shape["formation"].get("candidate"),
                    "stable_candidate": shape["formation"].get("stable_candidate"),
                    **{
                        k: v
                        for k, v in shape.items()
                        if v is None or isinstance(v, (str, int, float, bool))
                    },
                }
            )
            for i, line in enumerate(shape["formation"].get("lines", [])):
                for identity in line["track_ids"]:
                    lines.append(
                        {
                            "frame": frame["frame"],
                            "team": team,
                            "track_id": identity,
                            "line": i,
                            "height_metres": line["height_from_own_goal_metres"],
                        }
                    )
        people.extend(
            {"frame": frame["frame"], "timestamp": frame["timestamp"], **p}
            for p in frame["individuals"]
        )
    average = [
        {
            k: v
            for k, v in track.items()
            if k not in {"points", "zone_seconds", "average_position"}
        }
        | {
            "average_x": track["average_position"][0],
            "average_y": track["average_position"][1],
        }
        for track in report["tracks"]
    ]
    zones = [
        {
            "shot": track["shot"],
            "track_id": track["track_id"],
            "team": track["team"],
            "zone": i,
            "observed_seconds": value,
        }
        for track in report["tracks"]
        for i, value in enumerate(track["zone_seconds"])
    ]
    spatial = [
        {
            "frame": f["frame"],
            "timestamp": f["timestamp"],
            "cell": i,
            "nearest_team": owner,
            "nearest_distance_metres": f["spatial"]["nearest_distance_metres"][i],
            "local_advantage_10m": f["spatial"]["local_advantage_10m"][i],
            "status": "Visible-player geometric proximity",
        }
        for f in report["frames"]
        if f["spatial"]["available"]
        for i, owner in enumerate(f["spatial"]["owners"])
    ]
    return {
        "team_frames": teams,
        "player_frames": people,
        "tactical_lines": lines,
        "average_positions": average,
        "zone_occupancy": zones,
        "spatial_estimates": spatial,
    }


def csv_text(rows):
    import io

    stream = io.StringIO(newline="")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def export(repo, key, start, end, output, videos=False):
    """Preserve source frame cadence. Limit video exports to 300 frames."""
    if videos and end - start >= 300:
        raise ValueError("Start with at most 300 frames for diagnostic video exports")
    output.mkdir(parents=True, exist_ok=False)
    report = repo.interval(key, start, end)
    (output / "metrics.json").write_text(
        json.dumps(report, allow_nan=False), encoding="utf8"
    )
    for name, rows in tables(report).items():
        (output / (name + ".csv")).write_text(csv_text(rows), encoding="utf8")
    middle = repo.analyze(key, (start + end) // 2, spatial=True)
    cv2.imwrite(str(output / "pitch.png"), pitch_image(middle))
    heat = np.array(report["heatmap"]["probability"]).reshape(28, 42)
    heat = np.uint8(heat / heat.max() * 255) if heat.max() else np.uint8(heat)
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_MAGMA)
    cv2.imwrite(str(output / "heatmap.png"), cv2.resize(heat, (840, 560)))
    (output / "report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>CHAAL tactical evidence</title>'
        "<h1>Experimental visible-player analytics</h1><p>Pitch coordinates and teams are "
        "unvalidated estimates. See metrics.json for source frames and coverage.</p>"
        '<img src="pitch.png" width="720" alt="Observed pitch positions">'
        '<img src="heatmap.png" width="720" alt="Normalized accepted observation density">',
        encoding="utf8",
    )
    validation = {"frames": end - start + 1, "videos": {}, "detector_calls": 0}
    if videos:
        match = repo.library.matches[key]
        meta = match["summary"]["video_metadata"]
        capture = cv2.VideoCapture(str(match["video"]))
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
        writers = {}
        try:
            for name, size in (
                ("overlay", (meta["width"], meta["height"])),
                ("pitch", (960, 640)),
                ("comparison", (1920, 640)),
            ):
                writer = cv2.VideoWriter(
                    str(output / (name + ".mp4")),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    meta["fps"],
                    size,
                )
                if not writer.isOpened():
                    raise OSError("Video encoder unavailable")
                writers[name] = writer
            for index in range(start, end + 1):
                ok, image = capture.read()
                if not ok:
                    raise OSError(f"Could not decode source frame {index}")
                bundle = repo.analyze(key, index)
                video, pitch = video_overlay(image, bundle), pitch_image(bundle)
                writers["overlay"].write(video)
                writers["pitch"].write(pitch)
                # Letterbox footage rather than stretching its aspect ratio.
                panel = np.zeros((640, 960, 3), np.uint8)
                ratio = min(960 / image.shape[1], 640 / image.shape[0])
                w, h = round(image.shape[1] * ratio), round(image.shape[0] * ratio)
                x, y = (960 - w) // 2, (640 - h) // 2
                panel[y : y + h, x : x + w] = cv2.resize(video, (w, h))
                writers["comparison"].write(np.hstack([panel, pitch]))
        finally:
            capture.release()
            for writer in writers.values():
                writer.release()
        for name in writers:
            path = output / (name + ".mp4")
            check = cv2.VideoCapture(str(path))
            count = 0
            fps = check.get(cv2.CAP_PROP_FPS)
            while check.read()[0]:
                count += 1
            check.release()
            if count != end - start + 1 or abs(fps - meta["fps"]) > 0.01:
                raise ValueError("Export decoding or timing mismatch")
            validation["videos"][name] = {
                "decoded_frames": count,
                "fps": fps,
                "duration_seconds": count / fps,
            }
    source = repo.library.matches[key]["folder"] / "summary.json"
    validation["summary_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    match = repo.library.matches[key]
    inputs = (
        [
            match["blocks"] / f"{page:04}.json"
            for page in range(start // 300, end // 300 + 1)
        ]
        if match["blocks"]
        else [match["folder"] / "observations.json"]
    )
    validation["observation_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs
    }
    (output / "validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf8"
    )
    return validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--match", required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--videos", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            export(
                TacticalRepository(args.root),
                args.match,
                args.start,
                args.end,
                args.output,
                args.videos,
            ),
            indent=2,
        )
    )
