"""Validate and invert an explicit frame-specific image-to-pitch homography."""

import numpy as np


def inverse_calibration(calibration, frame):
    """Require caller validation, frame identity and bounded reprojection error.

    These checks establish numerical and metadata consistency, not independent
    calibration accuracy. Missing evidence always suppresses video projection.
    """
    if (
        not calibration
        or calibration.get("reliable") is not True
        or calibration.get("validated") is not True
        or calibration.get("frame") != frame
        or not calibration.get("provenance")
    ):
        return None
    error = calibration.get("reprojection_error_pixels")
    if (
        not isinstance(error, (int, float))
        or not np.isfinite(error)
        or not 0 <= error <= 5
    ):
        return None
    try:
        matrix = np.asarray(calibration.get("image_to_pitch"), dtype=float)
    except (TypeError, ValueError):
        return None
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        return None
    norm = np.linalg.norm(matrix)
    if not norm or np.linalg.cond(matrix / norm) > 1e10:
        return None
    return np.linalg.inv(matrix)


def project(points, inverse):
    """Return no geometry when a polygon crosses the projective horizon."""
    if inverse is None:
        return None
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        return None
    mapped = np.c_[points, np.ones(len(points))] @ inverse.T
    w = mapped[:, 2]
    if not len(w) or np.any(np.abs(w) < 1e-8) or np.any(np.sign(w) != np.sign(w[0])):
        return None
    return (mapped[:, :2] / w[:, None]).tolist()
