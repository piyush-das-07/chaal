
"""Estimate cumulative camera movement across consecutive video frames."""

from dataclasses import dataclass

import numpy as np

from src.calibration.camera_motion import (
    CameraMotionEstimator,
    CameraMotionResult,
)
from src.video.shot_cut_detector import ShotCutDetector


@dataclass
class IncrementalCameraMotionResult:
    """Store the cumulative camera-motion estimation for one frame."""

    reliable: bool
    homography_to_reference: np.ndarray | None
    frame_number: int
    matches: int
    inliers: int
    inlier_ratio: float
    reason: str
    method: str | None = None


class IncrementalCameraMotionEstimator:
    """Track camera movement relative to the first video frame."""

    def __init__(
        self, estimator=None, cut_detector: ShotCutDetector | None = None,
        reanchor_interval: int = 0,
    ):
        if reanchor_interval < 0:
            raise ValueError("Re-anchor interval must be nonnegative.")
        self.estimator = estimator or CameraMotionEstimator()
        self.cut_detector = cut_detector
        self.reanchor_interval = reanchor_interval
        self.reset()

    def reset(self):
        """Reset the estimator for a new video or camera shot."""

        self.previous_frame = None
        self.cumulative_homography = np.eye(3, dtype=np.float64)
        self.frame_number = 0
        self.requires_anchor = False
        self._updates = 0
        self._reference_frame = None
        if self.cut_detector is not None:
            self.cut_detector.reset()

    def initialize(self, reference_frame):
        """Set the first frame as the reference coordinate system."""

        if reference_frame is None:
            raise ValueError("Reference frame cannot be empty.")

        self.reset()
        self.previous_frame = reference_frame.copy()
        if self.reanchor_interval:
            self._reference_frame = self.previous_frame
        if self.cut_detector is not None:
            self.cut_detector.update(reference_frame)

        return IncrementalCameraMotionResult(
            reliable=True,
            homography_to_reference=self.cumulative_homography.copy(),
            frame_number=0,
            matches=0,
            inliers=0,
            inlier_ratio=1.0,
            reason="Reference frame initialized.",
        )

    def update(self, current_frame):
        """Estimate current-frame movement and accumulate its transformation."""

        if self.previous_frame is None:
            raise RuntimeError("Initialize the reference frame first.")

        if current_frame is None:
            raise ValueError("Current frame cannot be empty.")

        if self.cut_detector is not None:
            score = self.cut_detector.update(current_frame)
            if self.cut_detector.is_boundary:
                self.requires_anchor = True
                return self._unanchored(f"Shot boundary suspected (change {score:.3f}).")
        if self.requires_anchor:
            return self._unanchored("Calibration unavailable until a new shot anchor is fitted.")

        self._updates += 1
        method = "incremental"
        motion: CameraMotionResult | None = None
        if self.reanchor_interval and self._updates % self.reanchor_interval == 0:
            direct = self.estimator.estimate(self._reference_frame, current_frame)
            # Use a stronger gate for long-baseline matches than adjacent frames.
            if direct.reliable and direct.inliers >= 30 and direct.inlier_ratio >= 0.55:
                motion = direct
                method = "direct_reference"
        if motion is None:
            motion = self.estimator.estimate(self.previous_frame, current_frame)

        next_frame_number = self.frame_number + 1

        if not motion.reliable:
            return IncrementalCameraMotionResult(
                reliable=False,
                homography_to_reference=None,
                frame_number=next_frame_number,
                matches=motion.matches,
                inliers=motion.inliers,
                inlier_ratio=motion.inlier_ratio,
                reason=motion.reason,
            )

        # Compose current -> previous -> reference transformations.
        updated_homography = (
            motion.homography.copy() if method == "direct_reference"
            else self.cumulative_homography @ motion.homography
        )

        # Normalise the cumulative transformation.
        scale = updated_homography[2, 2]

        if abs(scale) < 1e-10 or not np.isfinite(updated_homography).all():
            return IncrementalCameraMotionResult(
                reliable=False,
                homography_to_reference=None,
                frame_number=next_frame_number,
                matches=motion.matches,
                inliers=motion.inliers,
                inlier_ratio=motion.inlier_ratio,
                reason="Invalid cumulative homography.",
            )

        updated_homography /= scale

        # Commit the update only after successful estimation.
        self.cumulative_homography = updated_homography
        self.previous_frame = current_frame.copy()
        self.frame_number = next_frame_number

        return IncrementalCameraMotionResult(
            reliable=True,
            homography_to_reference=self.cumulative_homography.copy(),
            frame_number=self.frame_number,
            matches=motion.matches,
            inliers=motion.inliers,
            inlier_ratio=motion.inlier_ratio,
            reason="Camera movement estimated successfully.",
            method=method,
        )

    def _unanchored(self, reason: str) -> IncrementalCameraMotionResult:
        return IncrementalCameraMotionResult(
            reliable=False,
            homography_to_reference=None,
            frame_number=self.frame_number + 1,
            matches=0,
            inliers=0,
            inlier_ratio=0.0,
            reason=reason,
        )
