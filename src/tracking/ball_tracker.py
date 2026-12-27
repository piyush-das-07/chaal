"""Temporal candidate association that never fills a missing ball observation."""

from math import dist, isfinite

from src.detection.ball_detector import BallCandidate


class BallTracker:
    """Associate detections within a configurable image-space speed gate."""

    def __init__(self, max_jump_per_frame: float, max_gap_frames: int = 3):
        if not isfinite(max_jump_per_frame) or max_jump_per_frame <= 0 or max_gap_frames < 0:
            raise ValueError("Use a positive speed limit and a nonnegative gap.")
        self.max_jump_per_frame = max_jump_per_frame
        self.max_gap_frames = max_gap_frames
        self.reset()

    def reset(self):
        """Discard association state at a known shot boundary."""
        self.last_frame: int | None = None
        self.last_detection: tuple[int, BallCandidate] | None = None

    def update(self, frame_index: int, candidates: list[BallCandidate]) -> BallCandidate | None:
        if frame_index < 0 or (self.last_frame is not None and frame_index <= self.last_frame):
            raise ValueError("Ball updates require strictly increasing frame indices.")
        self.last_frame = frame_index
        if self.last_detection is not None:
            previous_index, previous = self.last_detection
            elapsed = frame_index - previous_index
            if elapsed > self.max_gap_frames + 1:
                self.last_detection = None
            else:
                radius = elapsed * self.max_jump_per_frame
                candidates = [
                    candidate for candidate in candidates
                    if dist(candidate.center, previous.center) <= radius
                ]
        selected = max(candidates, key=lambda candidate: candidate.confidence, default=None)
        if selected is not None:
            self.last_detection = frame_index, selected
        return selected
