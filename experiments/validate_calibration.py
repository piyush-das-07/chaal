"""Score a frozen pitch calibration using independently labelled landmarks."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.calibration.calibration_pipeline import CalibrationPipeline
from src.calibration.camera_motion import CameraMotionEstimator
from src.calibration.incremental_camera_motion import IncrementalCameraMotionEstimator
from src.calibration.turf_mask import turf_feature_mask


def read_frame(capture, frame_index):
    """Read the next decoded frame or report its expected video index."""
    success, frame = capture.read()
    if not success:
        raise ValueError(f"Cannot decode frame {frame_index}.")
    return frame


def landmark_arrays(labels, pitch, frame_shape):
    """Validate named points in native image coordinates."""
    if not labels or not labels.keys() <= pitch.point_dict.keys():
        raise ValueError("Provide at least one point with a known pitch landmark name.")
    points = np.asarray(list(labels.values()), dtype=np.float32)
    if points.shape != (len(labels), 2) or not np.isfinite(points).all():
        raise ValueError("Each landmark needs two finite pixel coordinates.")
    height, width = frame_shape[:2]
    if (points < 0).any() or (points >= [width, height]).any():
        raise ValueError("Landmark pixels must lie inside the native image.")
    return points


def measure_errors(labels, mapped_points, pitch):
    """Compare mapped points with their named locations in the pitch model."""
    expected_points = np.asarray([pitch.point_dict[name] for name in labels])
    mapped_points = np.asarray(mapped_points)
    if mapped_points.shape != expected_points.shape or not np.isfinite(mapped_points).all():
        raise ValueError("Provide one finite mapped position per landmark.")
    errors = np.linalg.norm(mapped_points - expected_points, axis=1)
    return {
        "landmarks": {
            name: {
                "image_pixels": labels[name],
                "expected_metres": expected.tolist(),
                "mapped_metres": mapped.tolist(),
                "error_metres": float(error),
            }
            for name, expected, mapped, error in zip(
                labels, expected_points, mapped_points, errors, strict=True
            )
        },
        "median_error_metres": float(np.median(errors)),
        "mean_error_metres": float(errors.mean()),
        "max_error_metres": float(errors.max()),
    }


def evaluate(reference, validation, motion_video=None):
    """Keep the original single-target report interface."""
    report = evaluate_series(reference, [validation], motion_video)
    checkpoint = report.pop("checkpoints")[0]
    return {**report, **checkpoint}


def evaluate_series(
    reference, validations, motion_video=None, mask_features=False, direct_reference=False,
    reanchor_interval=0,
):
    """Score several labelled targets in one chronological pass."""
    start = perf_counter()
    first = reference["reference_frame"]
    by_frame = {validation["frame"]: validation for validation in validations}
    if (
        not by_frame or len(by_frame) != len(validations) or first < 0
        or any(index <= first or label["video"] != reference["video"]
               for index, label in by_frame.items())
    ):
        raise ValueError("Provide distinct later frames from the reference video.")
    last = max(by_frame)

    estimator = CameraMotionEstimator(feature_mask=turf_feature_mask if mask_features else None)
    if direct_reference and reanchor_interval:
        raise ValueError("Direct-reference and periodic re-anchoring modes are mutually exclusive.")
    pipeline = CalibrationPipeline(motion_estimator=IncrementalCameraMotionEstimator(
        estimator, reanchor_interval=reanchor_interval
    ))
    video = motion_video or reference["video"]
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open {video}.")
        for frame_index in range(first + 1):
            frame = read_frame(capture, frame_index)
        height, width = frame.shape[:2]
        if any(label["image_size"] != [width, height] for label in by_frame.values()):
            raise ValueError("Validation image size does not match the decoded video.")
        reference_labels = reference["image_landmarks"]
        reference_points = landmark_arrays(reference_labels, pipeline.pitch, frame.shape)
        reference_fit = pipeline.calibrate_reference(
            frame, reference_points, list(reference_labels)
        )
        reference_frame = frame
        rejected = []
        methods = Counter()
        checkpoints = []
        no_points = np.empty((0, 2), np.float32)
        indices = sorted(by_frame) if direct_reference else range(first + 1, last + 1)
        for frame_index in indices:
            if direct_reference:
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
                    raise ValueError(f"Cannot seek to frame {frame_index}.")
                pipeline.motion_estimator.initialize(reference_frame)
            frame = read_frame(capture, frame_index)
            label = by_frame.get(frame_index)
            pixels = (
                landmark_arrays(label["image_landmarks"], pipeline.pitch, frame.shape)
                if label else no_points
            )
            result = pipeline.map_frame_points(frame, pixels)
            if result.motion_method:
                methods["direct_reference" if direct_reference else result.motion_method] += 1
            if not result.reliable:
                rejected.append({
                    "frame": frame_index,
                    "inlier_ratio": result.motion_inlier_ratio,
                    "reason": result.reason,
                })
            if label:
                checkpoints.append({
                    "validation_frame": frame_index,
                    "final_motion_inlier_ratio": result.motion_inlier_ratio,
                    "final_mapping_reliable": result.reliable,
                    "accuracy": (
                        measure_errors(label["image_landmarks"], result.pitch_points, pipeline.pitch)
                        if result.reliable else None
                    ),
                })
    finally:
        capture.release()

    return {
        "motion_video": str(video),
        "reference_frame": first,
        "feature_mask": "turf" if mask_features else "none",
        "motion_mode": "direct_reference" if direct_reference else "incremental",
        "reanchor_interval": reanchor_interval,
        "successful_update_methods": dict(methods),
        "reference_fit": reference_fit,
        "motion_updates_attempted": len(indices),
        "rejected_updates": rejected,
        "elapsed_seconds": perf_counter() - start,
        "checkpoints": checkpoints,
    }


def main():
    """Read label files and create a new report without replacing prior results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--motion-video", type=Path, help="Verified aligned video variant")
    parser.add_argument("--additional-labels", type=Path, nargs="+", default=[])
    parser.add_argument("--mask-features", action="store_true")
    parser.add_argument("--direct-reference", action="store_true")
    parser.add_argument("--reanchor-interval", type=int, default=0)
    args = parser.parse_args()
    if args.report.exists():
        parser.error(f"Report already exists: {args.report}")
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    labels = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in [args.validation, *args.additional_labels]
    ]
    report = evaluate_series(
        reference, labels, args.motion_video, args.mask_features, args.direct_reference,
        args.reanchor_interval,
    )
    if not args.additional_labels:
        report.update(report.pop("checkpoints")[0])
    serialized = json.dumps(report, indent=2) + "\n"
    with args.report.open("x", encoding="utf-8") as file:
        file.write(serialized)
    output = {
        **report,
        "rejected_updates": len(report["rejected_updates"]),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
