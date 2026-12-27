"""Produce image-space ball observations over a bounded video interval."""

from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from src.detection.ball_detector import BallDetector
from src.tracking.ball_tracker import BallTracker
from src.video.shot_cut_detector import ShotCutDetector


def observe_ball_clip(
    video: Path, first: int, last: int, detector: BallDetector,
    tracker: BallTracker, cut_detector: ShotCutDetector | None = None,
) -> list[dict]:
    """Record each candidate, the selected observation and whether selection was possible."""
    if not 0 <= first <= last:
        raise ValueError("Specify a nonempty, inclusive frame interval.")
    capture = cv2.VideoCapture(str(video))
    frames = []
    tracker.reset()
    if cut_detector is not None:
        cut_detector.reset()
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if (
            not capture.isOpened() or not np.isfinite(fps) or fps <= 0
            or not capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        ):
            raise ValueError(f"Cannot seek to frame {first} in {video}.")
        for index in range(first, last + 1):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode ball frame {index}.")
            if cut_detector is not None:
                cut_detector.update(frame)
            cut = cut_detector is not None and cut_detector.is_boundary
            if cut:
                tracker.reset()
                if hasattr(detector, "reset"):
                    detector.reset()
            candidates = detector.detect(frame)
            selected = tracker.update(index, candidates)
            frames.append({
                "frame": index,
                "timestamp": index / fps,
                "shot_boundary_suspected": cut,
                "candidate_count": len(candidates),
                "candidates": [asdict(candidate) for candidate in candidates],
                "ball": (
                    {"source": "detection", **asdict(selected), "center_pixels": selected.center}
                    if selected is not None else None
                ),
                "ball_status": (
                    "observed" if selected is not None
                    else "association_rejected" if candidates else "no_detection"
                ),
            })
            if hasattr(detector, "last_search"):
                frames[-1]["ball_search"] = detector.last_search
    finally:
        capture.release()
    return frames
