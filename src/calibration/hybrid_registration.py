"""Rank image-to-pitch candidates against fresh semantic evidence."""

from dataclasses import dataclass

import cv2
import numpy as np

from src.calibration.camera_motion import CameraMotionEstimator
from src.calibration.turf_mask import turf_feature_mask


def registration_candidates(reference_frame, current_frame, reference_to_pitch, maximum_width=None,
                            estimators=None):
    """Generate both ORB candidates without making an accuracy-based choice."""
    candidates = {}
    diagnostics = {}
    scale_matrix = np.eye(3)
    if maximum_width is not None:
        if maximum_width < 32 or reference_frame.shape != current_frame.shape:
            raise ValueError("Registration needs matching images and a valid maximum width.")
        height, width = current_frame.shape[:2]
        scale = min(1.0, maximum_width / width)
        target = (round(width * scale), round(height * scale))
        scale_matrix = np.diag([target[0] / width, target[1] / height, 1.0])
        reference_frame = cv2.resize(reference_frame, target, interpolation=cv2.INTER_AREA)
        current_frame = cv2.resize(current_frame, target, interpolation=cv2.INTER_AREA)
    for name, mask in (("whole_frame", None), ("turf", turf_feature_mask)):
        estimator = estimators[name] if estimators is not None else CameraMotionEstimator(feature_mask=mask)
        motion = estimator.estimate(reference_frame, current_frame)
        diagnostics[name] = {
            "matches": motion.matches, "inliers": motion.inliers,
            "inlier_ratio": motion.inlier_ratio, "reason": motion.reason,
        }
        if motion.reliable:
            candidates[name] = reference_to_pitch @ np.linalg.inv(scale_matrix) @ motion.homography @ scale_matrix
    return candidates, diagnostics


@dataclass
class GeometryDecision:
    method: str | None
    matrix: np.ndarray | None
    errors_metres: dict[str, float]
    reason: str


def select_geometry(candidates, image_points, pitch_points, max_error_metres):
    """Rank against current semantic correspondences for consistency only.

    A semantic candidate can share these points with its own fitting process;
    this is not independent accuracy validation. Runtime checks are distinct
    from the held-out evaluation annotations.
    The application must record detector provenance and tune the tolerance for
    its intended use. Missing or degenerate evidence withholds the estimate.
    """
    if not np.isfinite(max_error_metres) or max_error_metres <= 0:
        raise ValueError("Specify a positive geometric tolerance in metres.")
    image = np.asarray(image_points, dtype=np.float64)
    pitch = np.asarray(pitch_points, dtype=np.float64)
    if (
        image.ndim != 2 or image.shape[1:] != (2,) or image.shape != pitch.shape
        or len(image) < 4 or not np.isfinite(image).all() or not np.isfinite(pitch).all()
    ):
        return GeometryDecision(None, None, {}, "Insufficient fresh semantic evidence.")
    for points in (image, pitch):
        if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
            return GeometryDecision(None, None, {}, "Semantic evidence is collinear.")
    homogeneous = np.column_stack((image, np.ones(len(image))))
    errors = {}
    valid = {}
    for name, candidate in candidates.items():
        matrix = np.asarray(candidate, dtype=np.float64)
        if (
            matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or np.linalg.matrix_rank(matrix) < 3
        ):
            continue
        projected = homogeneous @ matrix.T
        denominators = projected[:, 2]
        # Crossing the projective horizon inside the observed support is unsafe.
        if np.any(np.abs(denominators) < 1e-8) or np.any(
            np.sign(denominators) != np.sign(denominators[0])
        ):
            continue
        positions = projected[:, :2] / denominators[:, None]
        error = float(np.linalg.norm(positions - pitch, axis=1).max())
        errors[name] = error
        if error <= max_error_metres:
            valid[name] = matrix
    if not valid:
        return GeometryDecision(None, None, errors, "No candidate passed semantic geometry checks.")
    method = min(valid, key=lambda name: errors[name])
    return GeometryDecision(method, valid[method].copy(), errors, "Semantic geometry accepted.")
