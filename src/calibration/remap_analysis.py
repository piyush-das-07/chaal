"""Recalculate cached player positions without repeating detection or tracking."""

import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np

from src.calibration.calibration_pipeline import CalibrationPipeline
from src.calibration.incremental_camera_motion import IncrementalCameraMotionEstimator
from src.calibration.playing_area import make_playing_area
from src.pipeline import write_json
from src.tracking.map_player_clip import write_positions
from src.video.shot_cut_detector import ShotCutDetector


def remap(run_dir: Path, reference_path: Path, output: Path):
    """Use the exact source video and preserve every cached identity and ball observation."""
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    timeline = json.loads((run_dir / "observations.json").read_text(encoding="utf-8"))
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if Path(reference["video"]).resolve() != Path(summary["source_video"]).resolve():
        raise ValueError("Reference must identify the exact source video of the cached analysis.")
    geometry = summary["geometry"]
    if reference.get("sport", "football") != geometry["sport"]:
        raise ValueError("Reference sport differs from the cached analysis.")
    dimensions = [geometry["length_metres"], geometry["width_metres"]]
    if reference.get("dimensions_metres", dimensions) != dimensions:
        raise ValueError("Reference dimensions differ from the cached analysis.")
    area = make_playing_area(geometry["sport"], dimensions)
    pipeline = CalibrationPipeline(area, IncrementalCameraMotionEstimator(
        cut_detector=ShotCutDetector()
    ))
    anchors = {reference["reference_frame"]: reference["image_landmarks"]}
    for anchor in reference.get("anchors", []):
        if anchor["frame"] in anchors:
            raise ValueError("Duplicate anchor frame.")
        anchors[anchor["frame"]] = anchor["image_landmarks"]
    frames = copy.deepcopy(timeline["frames"])
    by_frame = {row["frame"]: row for row in frames}
    if not frames or min(anchors) < 0 or min(anchors) > max(by_frame):
        raise ValueError("Reference has no anchor applicable to this interval.")
    if output.exists():
        raise FileExistsError(output)
    cap = cv2.VideoCapture(summary["source_video"])
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open cached source video.")
        for index in range(max(by_frame) + 1):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode source frame {index}.")
            if index in anchors:
                labels = anchors[index]
                pipeline.calibrate_reference(image, list(labels.values()), list(labels))
            rows = by_frame.get(index, {}).get("players", [])
            pixels = np.asarray([[row["foot_x"], row["foot_y"]] for row in rows],
                                dtype=np.float32).reshape(-1, 2)
            result = None
            if pipeline.reference_calibrated:
                result = pipeline.map_frame_points(image, pixels)
            for slot, row in enumerate(rows):
                valid = result is not None and result.reliable
                inside = bool(result.inside_pitch[slot]) if valid else None
                point = result.pitch_points[slot] if valid and inside else (None, None)
                row.update(
                    pitch_x=float(point[0]) if point[0] is not None else None,
                    pitch_y=float(point[1]) if point[1] is not None else None,
                    inside_pitch=inside, calibration_reliable=valid,
                    calibration_ratio=result.motion_inlier_ratio if result else 0,
                    calibration_method=result.motion_method if result else None,
                    calibration_reason=result.reason if result else "Reference frame has not been reached.",
                )
    finally:
        cap.release()
    output.mkdir(parents=True)
    rows = [row for frame in frames for row in frame["players"]]
    write_positions(output / "player_positions.csv", rows)
    write_json(output / "observations.json", {**timeline, "frames": frames})
    updated = {**summary, "analysis_id": output.name, "remapped_from": str(run_dir),
               "reference": str(reference_path),
               "on_pitch_player_observations": sum(row["inside_pitch"] is True for row in rows),
               "spatial_plots": "pending_regeneration"}
    write_json(output / "summary.json", updated)
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = remap(args.run_dir, args.reference, args.output)
    print(f"Mapped {result['on_pitch_player_observations']} cached observations.")


if __name__ == "__main__":
    main()
