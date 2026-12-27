"""Recover missing detection boxes and kit features without retracking or remapping."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.teams.jersey_features import JerseyFeatureExtractor
from src.teams.team_assigner import TeamAssigner
from src.visualization.review_dashboard import render


def associate_boxes(rows, boxes, max_distance=16.0, ambiguity_margin=4.0):
    """Accept only mutual nearest feet with an unambiguous runner-up margin.

    Tight image-space gates preserve old IDs rather than forcing new detections
    into cached tracks. Parameters are provisional native-pixel recovery gates.
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if not rows or not len(boxes):
        return {}
    feet = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3] - 1))
    cached = np.array([[row["foot_x"], row["foot_y"]] for row in rows])
    distances = np.linalg.norm(cached[:, None] - feet[None], axis=2)
    if not np.isfinite(distances).all():
        raise ValueError("Association requires finite foot points and boxes.")
    accepted = {}
    for row_index, row_distances in enumerate(distances):
        box_index = int(row_distances.argmin())
        distance = float(row_distances[box_index])
        if distance > max_distance or distances[:, box_index].argmin() != row_index:
            continue
        row_order = np.sort(row_distances)
        column_order = np.sort(distances[:, box_index])
        if any(len(order) > 1 and order[1] - order[0] < ambiguity_margin
               for order in (row_order, column_order)):
            continue
        accepted[row_index] = (box_index, distance)
    return accepted


def recover(run_dir, output, weights, device="cpu"):
    """Write a separate enriched analysis; checkpoint each new frame prediction."""
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(weights)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    original = (run_dir / "observations.json").read_bytes()
    data = json.loads(original)
    if any(row.get("bbox_x1") is not None
           for frame in data["frames"] for row in frame["players"]):
        raise ValueError("This recovery is for legacy caches without boxes; reuse existing boxes instead.")
    identity = hashlib.sha256(weights.read_bytes()).hexdigest()
    provenance = {"parent_sha256": hashlib.sha256(original).hexdigest(),
                  "weights_sha256": identity, "device": device, "image_size": 960}
    if output.exists():
        if (output / "summary.json").exists() or not (output / "recovery_config.json").exists():
            raise FileExistsError("Use a fresh output, or an unfinished recovery with matching provenance.")
        if json.loads((output / "recovery_config.json").read_text()) != provenance:
            raise ValueError("Recovery provenance changed; use a fresh output directory.")
    else:
        output.mkdir(parents=True)
        (output / "recovery_config.json").write_text(json.dumps(provenance), encoding="utf-8")
    cache = output / "person_cache"
    cache.mkdir(exist_ok=True)
    detector = None
    extractor, teams = JerseyFeatureExtractor(), TeamAssigner()
    capture = cv2.VideoCapture(summary["source_video"])
    recovered = 0
    try:
        if not capture.isOpened():
            raise ValueError("Cannot open the original source video.")
        for frame in data["frames"]:
            index = frame["frame"]
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode source frame {index}.")
            # These are new detections, not the original tracker's measured boxes.
            image_hash = hashlib.sha256(image.tobytes()).hexdigest()
            cache_path = cache / f"{index:06d}.json"
            if cache_path.exists():
                record = json.loads(cache_path.read_text(encoding="utf-8"))
                if record["image_sha256"] != image_hash or record["weights_sha256"] != identity:
                    raise ValueError(f"Cached prediction provenance mismatch at frame {index}.")
                boxes = record["boxes"]
            else:
                if detector is None:
                    detector = YOLO(str(weights))
                result = detector.predict(image, classes=[0], conf=.10, imgsz=960,
                                          device=device, verbose=False)[0].boxes
                boxes = [] if result is None else result.xyxy.cpu().tolist()
                record = {"frame": index, "weights_sha256": identity,
                          "image_sha256": image_hash, "boxes": boxes,
                          "image_size": 960, "confidence_threshold": .10}
                temporary = cache_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(record), encoding="utf-8")
                temporary.replace(cache_path)
            matches = associate_boxes(frame["players"], boxes)
            for row_index, row in enumerate(frame["players"]):
                row["previous_team"] = row["team"]
                row["appearance_source"] = "unavailable"
                if row_index not in matches:
                    continue
                box_index, distance = matches[row_index]
                box = boxes[box_index]
                row.update(dict(zip(("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"), box,
                                    strict=True)))
                row["appearance_source"] = "redetected_mutual_nearest_foot"
                row["bbox_association_distance_pixels"] = distance
                recovered += 1
                if row.get("inside_pitch") is not False:
                    teams.add_player_features(row["track_id"], extractor.extract(image, box))
            if index % 30 == 0:
                print(f"Recovered frame {index}", flush=True)
    finally:
        capture.release()
    fit_error = None
    try:
        teams.fit_teams()
    except ValueError as error:
        fit_error = str(error)
    rows = [row for frame in data["frames"] for row in frame["players"]]
    for row in rows:
        if row["previous_team"] == "UNASSIGNED":
            row["team"] = (teams.get_status(row["track_id"])
                           if teams.classifier.is_fitted else "UNASSIGNED")
    audit = {"parent": str(run_dir.resolve()), "parent_observations_sha256":
             hashlib.sha256(original).hexdigest(), "recovered_boxes": recovered,
             "observations": len(rows), "team_counts": dict(Counter(row["team"] for row in rows)),
             "fit_error": fit_error, "status": "experimental kit clusters; roles unverified",
             "association_max_distance_pixels": 16, "association_margin_pixels": 4,
             "tracks_coordinates_and_ball": "preserved; no retracking or calibration inference"}
    feature_data = {str(track): [feature.tolist() for feature in values]
                    for track, values in teams.player_features.items()}
    (output / "jersey_features.json").write_text(json.dumps(feature_data), encoding="utf-8")
    summary.update(appearance_recovery=audit)
    (output / "observations.json").write_text(json.dumps(data), encoding="utf-8")
    (output / "appearance_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    csv_path = output / "player_positions.csv"
    temporary = csv_path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    render(output, output / "review.html")
    print(json.dumps(audit, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("models/yolo11n.pt"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    recover(args.run_dir, args.output, args.weights, args.device)


if __name__ == "__main__":
    main()
