"""Fixed-homography sensitivity to bounded contact-pixel error, not accuracy."""

import numpy as np


def ground_contact_sensitivity(
    image_to_pitch, image_point, *, radius_pixels,
    calibration_usable, ground_assumed, pitch_size=(105.0, 68.0),
):
    """Bound pitch displacement from a disk of possible image contact positions.

    H maps native pixels to centred pitch metres. Its local Jacobian gives
    metres per pixel. For ||delta|| <= r, the exact projective displacement
    is B delta / (w + c delta), B = H[:2,:2] - q c, c = H[2,:2].
    Thus ||displacement|| <= ||B||_2 r / (|w| - ||c||_2 r), provided the
    denominator stays away from zero. This is conditional on the supplied H
    and ground assumption; it excludes calibration, pitch-size and contact bias.
    No prediction is filtered, moved or assigned a statistical confidence.
    """
    if not calibration_usable:
        return {"available": False, "reason": "calibration_unavailable"}
    if not ground_assumed:
        return {"available": False, "reason": "ground_assumption_required"}
    matrix = np.asarray(image_to_pitch, dtype=float)
    point = np.asarray(image_point, dtype=float)
    size = np.asarray(pitch_size, dtype=float)
    if (matrix.shape != (3, 3) or point.shape != (2,) or size.shape != (2,)
            or not np.isfinite(matrix).all() or not np.isfinite(point).all()
            or not np.isfinite(size).all() or np.any(size <= 0)
            or not np.isfinite(radius_pixels) or radius_pixels < 0):
        raise ValueError("Supply finite geometry, positive pitch size and nonnegative radius")
    magnitude = np.max(np.abs(matrix))
    if magnitude == 0 or np.linalg.matrix_rank(matrix / magnitude) < 3:
        return {"available": False, "reason": "singular_homography"}
    matrix = matrix / magnitude
    homogeneous = matrix @ np.append(point, 1.)
    denominator = homogeneous[2]
    remaining = abs(denominator) - radius_pixels * np.linalg.norm(matrix[2, :2])
    if remaining <= 1e-12:
        return {"available": False, "reason": "contact_disk_reaches_projective_horizon"}
    ground = homogeneous[:2] / denominator
    if np.any(np.abs(ground) > size / 2):
        return {"available": False, "reason": "nominal_contact_outside_pitch"}
    numerator = matrix[:2, :2] - np.outer(ground, matrix[2, :2])
    jacobian = numerator / denominator
    gains = np.linalg.svd(jacobian, compute_uv=False)
    bound = np.linalg.norm(numerator, ord=2) * radius_pixels / remaining
    return {
        "available": True,
        "status": "conditional geometric sensitivity; not positional accuracy or confidence",
        "ground_assumed": True,
        "nominal_pitch_metres": ground.tolist(),
        "pixel_error_radius": float(radius_pixels),
        "jacobian_metres_per_pixel": jacobian.tolist(),
        "principal_gains_metres_per_pixel": gains.tolist(),
        "displacement_bound_metres": float(bound),
        "excluded_error_sources": ["calibration", "pitch_dimensions", "contact_bias", "airborne_height"],
        "hard_rejection_allowed": False,
    }
