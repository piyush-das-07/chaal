"""Integrate pitch calibration with incremental camera-motion estimation."""

from dataclasses import dataclass

import cv2
import numpy as np

from src.calibration.camera_calibrator import CameraCalibrator
from src.calibration.incremental_camera_motion import (
    IncrementalCameraMotionEstimator,
)
from src.calibration.pitch_geometry import SoccerPitch


@dataclass
class FrameCalibrationResult:
    """Store calibration and player-mapping results for one frame."""

    reliable: bool
    pitch_points: np.ndarray | None
    inside_pitch: np.ndarray | None
    motion_inlier_ratio: float
    reason: str
    motion_method: str | None = None
    image_to_pitch: np.ndarray | None = None


class CalibrationPipeline:
    """Map points from moving video frames into pitch coordinates."""

    def __init__(self, pitch=None, motion_estimator=None):
        self.pitch = pitch or SoccerPitch()

        self.calibrator = CameraCalibrator(self.pitch)
        self.motion_estimator = motion_estimator or IncrementalCameraMotionEstimator()

        self.reference_calibrated = False

    def calibrate_reference(
        self,
        reference_frame,
        image_points,
        landmark_names,
    ):
        """Calibrate the reference frame and initialize camera tracking."""

        if reference_frame is None:
            raise ValueError("Reference frame cannot be empty.")

        # Calculate the reference-frame image-to-pitch transformation.
        candidate = CameraCalibrator(self.pitch)
        report = candidate.calibrate(
            image_points,
            landmark_names,
        )

        # Initialize incremental camera tracking from this frame.
        self.motion_estimator.initialize(reference_frame)

        self.calibrator = candidate
        self.reference_calibrated = True

        return report

    def map_frame_points(self, current_frame, image_points):
        """Map points from the current frame into pitch coordinates."""

        if not self.reference_calibrated:
            raise RuntimeError("Calibrate the reference frame first.")

        if current_frame is None:
            raise ValueError("Current frame cannot be empty.")

        image_points = np.asarray(image_points, dtype=np.float32)

        if image_points.ndim != 2 or image_points.shape[1] != 2:
            raise ValueError("Image points must have shape (N, 2).")

        if not np.isfinite(image_points).all():
            raise ValueError("Image points must be finite.")

        # Estimate current-frame -> reference-frame transformation.
        motion = self.motion_estimator.update(current_frame)

        if not motion.reliable:
            return FrameCalibrationResult(
                reliable=False,
                pitch_points=None,
                inside_pitch=None,
                motion_inlier_ratio=motion.inlier_ratio,
                reason=motion.reason,
            )

        # Combine camera movement with reference pitch calibration.
        reference_to_pitch = self.calibrator.transformer.matrix
        current_to_reference = motion.homography_to_reference

        current_to_pitch = reference_to_pitch @ current_to_reference

        # Normalize the combined transformation.
        scale = current_to_pitch[2, 2]

        if abs(scale) < 1e-10:
            return FrameCalibrationResult(
                reliable=False,
                pitch_points=None,
                inside_pitch=None,
                motion_inlier_ratio=motion.inlier_ratio,
                reason="Invalid composed homography.",
            )

        current_to_pitch /= scale

        # Transform image coordinates into pitch coordinates.
        pitch_points = image_points
        if len(image_points):
            # OpenCV can return (0, 0) for a point with a zero projective divisor.
            denominators = image_points @ current_to_pitch[2, :2] + current_to_pitch[2, 2]
            if np.any(np.abs(denominators) <= np.finfo(np.float32).eps):
                return FrameCalibrationResult(
                    reliable=False,
                    pitch_points=None,
                    inside_pitch=None,
                    motion_inlier_ratio=motion.inlier_ratio,
                    reason="Image point cannot be projected onto the pitch plane.",
                )
            pitch_points = cv2.perspectiveTransform(
                image_points.reshape(-1, 1, 2),
                current_to_pitch,
            ).reshape(-1, 2)

        if not np.isfinite(pitch_points).all():
            return FrameCalibrationResult(
                reliable=False,
                pitch_points=None,
                inside_pitch=None,
                motion_inlier_ratio=motion.inlier_ratio,
                reason="Mapped coordinates contain invalid values.",
            )

        # Check which points fall inside the pitch boundaries.
        inside_pitch = (
            (pitch_points[:, 0] >= -self.pitch.LENGTH / 2)
            & (pitch_points[:, 0] <= self.pitch.LENGTH / 2)
            & (pitch_points[:, 1] >= -self.pitch.WIDTH / 2)
            & (pitch_points[:, 1] <= self.pitch.WIDTH / 2)
        )

        return FrameCalibrationResult(
            reliable=True,
            pitch_points=pitch_points,
            inside_pitch=inside_pitch,
            motion_inlier_ratio=motion.inlier_ratio,
            reason="Frame mapped successfully.",
            motion_method=motion.method,
            image_to_pitch=current_to_pitch.copy(),
        )
