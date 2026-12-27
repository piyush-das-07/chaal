"""Offline temporal support for real detections; never interpolate missing balls."""

from dataclasses import asdict
from math import dist, isfinite

from src.detection.ball_detector import BallCandidate
from src.tracking.ball_tracker import BallTracker


def supported_candidates(frames, max_jump_per_frame=50):
    """Return every adjacent-supported measurement, independent of association policy."""
    if not isfinite(max_jump_per_frame) or max_jump_per_frame <= 0:
        raise ValueError("Use a finite positive support radius.")
    by_frame = {frame["frame"]: frame for frame in frames}
    if len(by_frame) != len(frames):
        raise ValueError("Duplicate source frames in ball confirmation.")
    supported_by_frame = {}
    previous_index = None
    for frame in frames:
        index = frame["frame"]
        if previous_index is not None and index <= previous_index:
            raise ValueError("Ball confirmation requires increasing frames.")
        raw = frame.get("raw_ball_candidates", frame.get("candidates", []))
        # Preserve raw candidates before modifying this timeline's selection.
        frame["raw_ball_candidates"] = raw
        confirmed = []
        for candidate in raw:
            x1, y1, x2, y2 = candidate["xyxy"]
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            supported = False
            for neighbor_index in (index - 1, index + 1):
                neighbor = by_frame.get(neighbor_index)
                if neighbor is None:
                    continue
                later = frame if neighbor_index < index else neighbor
                if later.get("shot_boundary_suspected"):
                    continue
                for other in neighbor.get("raw_ball_candidates", neighbor.get("candidates", [])):
                    a, b, c, d = other["xyxy"]
                    if dist(center, ((a + c) / 2, (b + d) / 2)) <= max_jump_per_frame:
                        supported = True
            if supported:
                confirmed.append(BallCandidate(tuple(candidate["xyxy"]), candidate["confidence"],
                                               candidate.get("detector_source", "specialist")))
        supported_by_frame[index] = confirmed
        previous_index = index
    return supported_by_frame


def confirm_observations(frames, max_jump_per_frame=50):
    """Require adjacent real measurements; isolated true balls remain unconfirmed."""
    supported = supported_candidates(frames, max_jump_per_frame)
    tracker = BallTracker(max_jump_per_frame, max_gap_frames=3)
    for frame in frames:
        if frame.get("shot_boundary_suspected"):
            tracker.reset()
        confirmed = supported[frame["frame"]]
        raw = frame["raw_ball_candidates"]
        selected = tracker.update(frame["frame"], confirmed)
        frame["ball"] = ({"source": "detection", **asdict(selected),
                          "center_pixels": selected.center} if selected else None)
        frame["ball_status"] = ("observed" if selected else "association_rejected" if confirmed
                                else "candidate_unconfirmed" if raw else "no_detection")
        frame["ball_confirmation"] = {"method": "adjacent_observation_support",
                                       "supported_candidates": len(confirmed), "lookahead_frames": 1}
    return frames
