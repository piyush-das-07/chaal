"""Track and map a bounded clip using an existing pitch reference."""

import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.calibration.calibration_pipeline import (
    CalibrationPipeline,
    FrameCalibrationResult,
)
from src.calibration.incremental_camera_motion import IncrementalCameraMotionEstimator
from src.teams.jersey_features import JerseyFeatureExtractor
from src.teams.person_roles import NON_PLAYER_ROLES, person_classes, role_prediction
from src.teams.team_assigner import TeamAssigner
from src.tracking.detection_cache import DetectionRecorder
from src.video.shot_cut_detector import ShotCutDetector

POSITION_FIELDS = (
    "frame", "timestamp", "track_id", "team", "confidence",
    "foot_x", "foot_y", "pitch_x", "pitch_y", "inside_pitch",
    "calibration_reliable", "calibration_ratio", "calibration_method", "calibration_reason",
    "tracking_shot",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    "role", "role_source", "role_detection_confidence",
)


def map_observations(pipeline, frame, boxes, track_ids, confidences, frame_index, fps,
                     calibration_sink=None):
    """Map bottom-centre ground contacts and retain failed observations."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    feet = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3] - 1))
    height, width = frame.shape[:2]
    visible = (
        (feet[:, 0] >= 0) & (feet[:, 0] < width)
        & (feet[:, 1] >= 0) & (feet[:, 1] < height)
    )
    result = (
        pipeline.map_frame_points(frame, feet[visible]) if pipeline.reference_calibrated
        else FrameCalibrationResult(False, None, None, 0, "Reference calibration is unavailable.")
    )
    if calibration_sink is not None:
        calibration_sink(frame_index, frame_index / fps, frame, result, pipeline)
    mapped_by_index = {}
    if result.reliable:
        mapped_by_index = dict(zip(
            np.flatnonzero(visible),
            zip(result.pitch_points, result.inside_pitch, strict=True),
            strict=True,
        ))

    rows = []
    for index, (track_id, confidence, foot) in enumerate(
        zip(track_ids, confidences, feet, strict=True)
    ):
        coordinates, inside = mapped_by_index.get(index, ((None, None), None))
        rows.append({
            "frame": frame_index,
            "timestamp": frame_index / fps,
            "track_id": track_id,
            "confidence": float(confidence),
            "foot_x": float(foot[0]),
            "foot_y": float(foot[1]),
            "pitch_x": float(coordinates[0]) if inside else None,
            "pitch_y": float(coordinates[1]) if inside else None,
            "inside_pitch": bool(inside) if inside is not None else None,
            "calibration_reliable": result.reliable,
            "calibration_ratio": result.motion_inlier_ratio,
            "calibration_method": result.motion_method,
            "calibration_reason": (
                result.reason if visible[index] else "Foot point outside image."
            ),
            "bbox_x1": float(boxes[index, 0]), "bbox_y1": float(boxes[index, 1]),
            "bbox_x2": float(boxes[index, 2]), "bbox_y2": float(boxes[index, 3]),
            "role": "UNKNOWN", "role_source": "unavailable", "role_detection_confidence": None,
        })
    return rows


def track_clip(
    motion_video, tracking_video, reference, first, last, model_path, tracker_path, device,
    guard_shots=False, reanchor_interval=0, area=None, cut_histogram_threshold=0,
    automatic_calibration=False,
    semantic_roles=None,
    raw_detection_cache=None,
    frame_journal=None,
    minimum_semantic_refresh_gap=1,
    registration_maximum_width=None,
    shared_role_ball=False,
    calibration_sink=None,
):
    """Warm calibration chronologically and run inference only on the requested clip."""
    reference_index = reference.get("reference_frame")
    if not 0 <= first <= last or (reference_index is not None and reference_index < 0):
        raise ValueError("Use nonnegative, ordered frame indices.")
    detector = YOLO(str(model_path))
    recorder = DetectionRecorder(model_path, raw_detection_cache) if raw_detection_cache is not None else None
    if recorder is not None:
        detector.add_callback("on_predict_postprocess_end", recorder)
    class_roles = person_classes(detector.names)
    if shared_role_ball:
        if recorder is None or not any(str(name).lower() == "ball" for name in detector.names.values()):
            raise ValueError("Shared ball inference requires a role model and detection cache.")
        recorder.tracking_classes = list(class_roles)
    detection_size = 640 if any(role != "UNKNOWN" for role in class_roles.values()) else 960
    motions = IncrementalCameraMotionEstimator(
        cut_detector=ShotCutDetector(histogram_threshold=cut_histogram_threshold) if guard_shots
        else None,
        reanchor_interval=reanchor_interval,
    )
    pipeline = CalibrationPipeline(pitch=area, motion_estimator=motions)
    if automatic_calibration:
        from src.calibration.adaptive_pipeline import AdaptivePipeline
        from src.calibration.playing_area import make_playing_area
        from src.calibration.semantic_backend import SemanticBackend

        if reference_index is not None or reference.get("anchors"):
            raise ValueError("Choose either explicit references or experimental automatic calibration.")
        pipeline = AdaptivePipeline(
            area or make_playing_area(), SemanticBackend(Path("exports/semantic_cache"), device=device),
            minimum_refresh_gap=minimum_semantic_refresh_gap,
            registration_maximum_width=registration_maximum_width,
        )
    anchors = {} if reference_index is None else {reference_index: reference["image_landmarks"]}
    for anchor in reference.get("anchors", []):
        index = anchor["frame"]
        if index < 0 or (reference_index is not None and index <= reference_index) or index in anchors:
            raise ValueError("Additional calibration anchors must have distinct later indices.")
        anchors[index] = anchor["image_landmarks"]
    jersey_features = JerseyFeatureExtractor()
    teams = TeamAssigner()
    track_cut_detector = (
        ShotCutDetector(histogram_threshold=cut_histogram_threshold) if guard_shots else None
    )
    track_offset = last_track_id = tracking_shot = 0
    observations = []
    with ExitStack() as stack:
        capture = cv2.VideoCapture(str(motion_video))
        stack.callback(capture.release)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot decode a frame rate from {motion_video}.")
        tracking_capture = None
        if tracking_video is not None:
            tracking_capture = cv2.VideoCapture(str(tracking_video))
            stack.callback(tracking_capture.release)
            if (
                not tracking_capture.isOpened()
                or not np.isclose(tracking_capture.get(cv2.CAP_PROP_FPS), fps)
                or not tracking_capture.set(cv2.CAP_PROP_POS_FRAMES, first)
            ):
                raise ValueError("Cannot open the aligned tracking video at the same frame rate.")

        for frame_index in range(last + 1):
            success, frame = capture.read()
            if not success:
                raise ValueError(f"Cannot decode frame {frame_index}.")
            anchored = frame_index in anchors
            if anchored:
                labels = anchors[frame_index]
                pipeline.calibrate_reference(frame, list(labels.values()), list(labels))
                pipeline.reference_frame_index = frame_index
            if frame_index < first:
                if not anchored and pipeline.reference_calibrated and not automatic_calibration:
                    pipeline.motion_estimator.update(frame)
                continue

            # Persistent IDs belong to this clip and its tracker instance.
            tracking_frame = frame
            if tracking_capture is not None:
                success, tracking_frame = tracking_capture.read()
                if not success or tracking_frame.shape != frame.shape:
                    raise ValueError(f"Tracking frame {frame_index} is missing or mismatched.")
            # BoT-SORT can reuse integer IDs when reset. Keep each shot's IDs distinct.
            if track_cut_detector is not None:
                track_cut_detector.update(tracking_frame)
            if track_cut_detector is not None and track_cut_detector.is_boundary:
                for tracker in getattr(detector.predictor, "trackers", ()):
                    tracker.reset()
                track_offset = last_track_id
                tracking_shot += 1
            if recorder is not None:
                recorder.frame_index = frame_index
            tracked = detector.track(
                tracking_frame, persist=True, tracker=str(tracker_path), classes=None if shared_role_ball else list(class_roles),
                conf=0.10, imgsz=detection_size, device=device, verbose=False,
            )[0].boxes
            boxes, confidences, track_ids = [], [], []
            if tracked is not None:
                boxes = tracked.xyxy.cpu().numpy()
                confidences = tracked.conf.cpu().numpy()
                track_ids = (
                    [track_offset + raw_id for raw_id in tracked.id.int().cpu().tolist()]
                    if tracked.id is not None else [None] * len(boxes)
                )
                last_track_id = max(last_track_id, max(
                    (track_id for track_id in track_ids if track_id is not None), default=0
                ))
            pipeline.tracking_shot = tracking_shot
            pipeline.tracking_cut = bool(track_cut_detector and track_cut_detector.is_boundary)
            rows = map_observations(
                pipeline, frame, boxes, track_ids, confidences, frame_index, fps,
                calibration_sink=calibration_sink
            )
            detection_classes = tracked.cls.int().cpu().tolist() if tracked is not None else []
            for row, class_id in zip(rows, detection_classes, strict=True):
                row.update(role_prediction(class_id, row["confidence"], class_roles))
                row["tracking_shot"] = tracking_shot
            if semantic_roles is not None:
                semantic_roles.annotate(tracking_frame, rows, frame_index)
            for box, row in zip(boxes, rows, strict=True):
                if (row["inside_pitch"] is not False and row["track_id"] is not None
                        and row["role"] not in NON_PLAYER_ROLES | {"GOALKEEPER"}):
                    teams.add_player_features(
                        row["track_id"], jersey_features.extract(tracking_frame, box)
                    )
            if frame_journal is not None:
                frame_journal.write(frame_index, rows)
            observations.extend(rows)
    try:
        teams.fit_teams()
    except ValueError as error:
        print(f"Team fit unavailable: {error}")
    for row in observations:
        row["team"] = (
            teams.get_status(row["track_id"])
            if teams.classifier.is_fitted else "UNASSIGNED"
        )
        if row["role"] in NON_PLAYER_ROLES:
            row["team"] = "UNKNOWN"
    return observations


def main():
    """Export clip observations to a new CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/yolo11n.pt"))
    parser.add_argument("--tracker", type=Path, default=Path("experiments/botsort_custom.yaml"))
    parser.add_argument("--tracking-video", type=Path, help="Aligned video for YOLO and jersey crops")
    parser.add_argument("--guard-shots", action="store_true", help="Withhold mapping after sudden cuts")
    parser.add_argument("--reanchor-interval", type=int, default=0)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if not args.model.is_file():
        parser.error(f"Local model not found: {args.model}")
    observations = track_clip(
        reference["video"], args.tracking_video, reference, args.first, args.last,
        args.model, args.tracker, args.device, guard_shots=args.guard_shots,
        reanchor_interval=args.reanchor_interval,
    )
    write_positions(args.output, observations)
    print(f"Exported {len(observations)} observations to {args.output}.")
    print(f"Inside the mapped pitch: {sum(row['inside_pitch'] is True for row in observations)}")


def write_positions(path, observations):
    """Write mapped player observations to a fresh CSV file."""
    observations = list(observations)
    extra_fields = sorted({key for row in observations for key in row} - set(POSITION_FIELDS))
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=(*POSITION_FIELDS, *extra_fields))
        writer.writeheader()
        writer.writerows(observations)


if __name__ == "__main__":
    main()
