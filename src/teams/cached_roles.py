"""Associate experimental role detections to cached boxes without changing tracks."""

import argparse
import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch

from src.detection.ball_detector import BallCandidate
from src.teams.person_roles import NON_PLAYER_ROLES, person_classes, role_prediction
from src.tracking.ball_confirmation import confirm_observations
from src.tracking.ball_tracker import BallTracker
from src.tracking.map_player_clip import write_positions
from src.visualization.review_dashboard import render


def match_roles(rows, predictions, minimum_iou=.4, margin=.05):
    """Only mutual best boxes with a clear runner-up can supply role evidence."""
    result = {}
    if not rows or not predictions:
        return result
    overlaps = np.zeros((len(rows), len(predictions)))
    for i, row in enumerate(rows):
        box = [row.get("bbox_" + key) for key in ("x1", "y1", "x2", "y2")]
        if not all(isinstance(value, (int, float)) and np.isfinite(value) for value in box):
            continue
        a, b, c, d = box
        for j, prediction in enumerate(predictions):
            x, y, z, w = prediction["xyxy"]
            intersection = max(0, min(c, z) - max(a, x)) * max(0, min(d, w) - max(b, y))
            union = max(0, c-a) * max(0, d-b) + max(0, z-x) * max(0, w-y) - intersection
            overlaps[i, j] = intersection / union if union > 0 else 0
    for i, scores in enumerate(overlaps):
        j = int(scores.argmax())
        if scores[j] < minimum_iou or overlaps[:, j].argmax() != i:
            continue
        if any(len(values) > 1 and values[-1] - values[-2] < margin
               for values in (np.sort(scores), np.sort(overlaps[:, j]))):
            continue
        result[i] = (j, float(scores[j]))
    return result


def enrich(run_dir, output, weights, device="cpu", fallback_ball=False, prediction_cache=None):
    """Write a new experiment; keep original person geometry and raw predictions."""
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(weights)
    output.mkdir(parents=True, exist_ok=False)
    cache = output / "predictions"
    cache.mkdir()
    raw = (run_dir / "observations.json").read_bytes()
    data = json.loads(raw)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    model = YOLO(str(weights))
    classes = person_classes(model.names)
    weight_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    capture = cv2.VideoCapture(summary["source_video"])
    tracker = BallTracker(max_jump_per_frame=50, max_gap_frames=3)
    counts, sources = Counter(), Counter()
    start = time.perf_counter()
    cuda = device != "cpu" and torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    try:
        for frame in data["frames"]:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame["frame"])
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {frame['frame']}.")
            image_hash = hashlib.sha256(image.tobytes()).hexdigest()
            saved = Path(prediction_cache) / f"{frame['frame']:06d}.json" if prediction_cache else None
            if saved is not None and saved.exists():
                record = json.loads(saved.read_text(encoding="utf-8"))
                if (record["image_sha256"] != image_hash or record["weights_sha256"] != weight_hash
                        or record["image_size"] != 640 or record["confidence_threshold"] != .10):
                    raise ValueError("Cached role prediction provenance differs from this source/protocol.")
                predictions = record["predictions"]
            else:
                detections = model.predict(image, imgsz=640, conf=.10, device=device, verbose=False)[0].boxes
                predictions = [
                    {"xyxy": box, "class_id": int(class_id), "confidence": confidence}
                    for box, class_id, confidence in zip(detections.xyxy.cpu().tolist(),
                        detections.cls.cpu().tolist(), detections.conf.cpu().tolist(), strict=True)]
                record = {"frame": frame["frame"], "image_sha256": image_hash,
                          "weights_sha256": weight_hash, "image_size": 640, "confidence_threshold": .10,
                          "predictions": predictions}
            (cache / f"{frame['frame']:06d}.json").write_text(json.dumps(record), encoding="utf-8")
            people = [row for row in predictions if row["class_id"] in classes and row["confidence"] >= .5]
            matches = match_roles(frame["players"], people)
            for index, row in enumerate(frame["players"]):
                row.update(role="UNKNOWN", role_source="unavailable", role_detection_confidence=None)
                if index in matches:
                    slot, overlap = matches[index]
                    detection = people[slot]
                    row.update(role_prediction(detection["class_id"], detection["confidence"], classes))
                    row["role_association_iou"] = overlap
                row["appearance_team_before_role"] = row["team"]
                if row["role"] in NON_PLAYER_ROLES:
                    row["team"] = "UNKNOWN"
                counts[row["role"]] += 1
            if fallback_ball:
                if frame.get("shot_boundary_suspected"):
                    tracker.reset()
                baseline = {key: frame.get(key) for key in
                            ("ball", "ball_status", "candidates", "candidate_count")}
                candidates = [BallCandidate(tuple(row["xyxy"]), row["confidence"], "specialist_cached")
                              for row in frame.get("candidates", [])]
                if not candidates:
                    candidates = [BallCandidate(tuple(row["xyxy"]), row["confidence"], "role_model_640_fallback")
                                  for row in predictions if model.names[row["class_id"]] == "ball"
                                  and row["confidence"] >= .15]
                selected = tracker.update(frame["frame"], candidates)
                frame.update(ball_baseline=baseline, candidates=[asdict(row) for row in candidates],
                             candidate_count=len(candidates),
                             ball=({"source": "detection", **asdict(selected),
                                    "center_pixels": selected.center} if selected else None),
                             ball_status="observed" if selected else
                             "association_rejected" if candidates else "no_detection")
                if selected:
                    sources[selected.detector_source] += 1
            if frame["frame"] % 30 == 0:
                print(f"Cached role frame {frame['frame']}", flush=True)
    finally:
        capture.release()
    if fallback_ball:
        confirm_observations(data["frames"])
        sources = Counter(frame["ball"]["detector_source"] for frame in data["frames"] if frame["ball"])
    audit = {"status": "experimental model predictions, not role/ball accuracy",
             "source": str(run_dir.resolve()), "parent_sha256": hashlib.sha256(raw).hexdigest(),
             "weights_sha256": weight_hash, "role_counts": dict(counts),
             "selected_ball_sources": dict(sources), "elapsed_seconds": time.perf_counter()-start,
             "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
             "image_size": 640, "role_minimum_score": .5, "association_iou": .4,
             "ball_fallback_minimum_score": .15 if fallback_ball else None}
    if fallback_ball:
        audit["temporal_support"] = "Adjacent-frame detections required; 1-frame lookahead; no interpolation."
    summary.update(role_experiment=audit, analysis_id=output.name)
    if fallback_ball:
        summary["ball_observed_frames"] = sum(frame["ball"] is not None for frame in data["frames"])
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "observations.json").write_text(json.dumps(data), encoding="utf-8")
    (output / "role_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    write_positions(output / "player_positions.csv", [row for frame in data["frames"] for row in frame["players"]])
    render(output, output / "review.html")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("models/football_roles_yolov8x.pt"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fallback-ball", action="store_true")
    parser.add_argument("--prediction-cache", type=Path)
    args = parser.parse_args()
    enrich(args.run_dir, args.output, args.weights, args.device, args.fallback_ball, args.prediction_cache)
