"""Experimental ground-plane scale cue; never a ball detector or hard filter."""

from math import pi

import numpy as np


def ground_ball_scale(image_to_pitch, image_point, *, calibration_usable,
                      ground_assumed, pitch_size=(105.0, 68.0),
                      circumference_metres=(0.68, 0.70)):
    """Estimate a ball-sized *ground disc*, using a local projective Jacobian.

    image_to_pitch maps native pixels to pitch metres. IFAB football circumference
    defaults imply diameter = circumference / pi; other sports need explicit values.
    A plane homography does not determine a sphere's vertical silhouette or height.
    Horizontal extent is an approximate grounded-ball cue, not a validated bbox.
    No detections are accepted, rejected or moved here. The caller must supply
    current-frame geometry and an explicit ground assumption, never inferred truth.
    """
    if not calibration_usable:
        return {"available": False, "reason": "Calibration is unavailable or rejected."}
    if not ground_assumed:
        return {"available": False, "reason": "Ground proximity is not assumed."}
    matrix = np.asarray(image_to_pitch, dtype=float)
    point = np.asarray(image_point, dtype=float)
    size = np.asarray(pitch_size, dtype=float)
    circumference = np.asarray(circumference_metres, dtype=float)
    if (matrix.shape != (3, 3) or point.shape != (2,) or size.shape != (2,)
            or circumference.shape != (2,) or not np.isfinite(matrix).all()
            or not np.isfinite(point).all() or not np.isfinite(size).all()
            or not np.isfinite(circumference).all() or np.any(size <= 0)
            or circumference[0] <= 0 or circumference[1] < circumference[0]):
        raise ValueError("Supply finite geometry and positive ordered dimensions.")
    magnitude = np.max(np.abs(matrix))
    if magnitude == 0 or np.linalg.matrix_rank(matrix / magnitude) < 3:
        return {"available": False, "reason": "Singular calibration."}
    matrix = matrix / magnitude  # Homographies are unchanged by nonzero scaling.
    ground = matrix @ np.append(point, 1.0)
    if abs(ground[2]) < 1e-12:
        return {"available": False, "reason": "Point lies on the projective horizon."}
    ground = ground[:2] / ground[2]
    # Shared football/futsal geometry uses the centre spot as (0, 0).
    if np.any(ground < -size / 2) or np.any(ground > size / 2):
        return {"available": False, "reason": "Point is outside configured pitch geometry."}
    inverse = np.linalg.inv(matrix)
    homogeneous = inverse @ np.append(ground, 1.0)
    denominator = homogeneous[2]
    radius = circumference[1] / (2 * pi)
    # The entire disc must remain on one finite side of the projective horizon.
    if abs(denominator) <= radius * np.linalg.norm(inverse[2, :2]):
        return {"available": False, "reason": "Disc crosses the projective horizon."}
    projected = homogeneous[:2] / denominator
    jacobian = (inverse[:2, :2] - np.outer(projected, inverse[2, :2])) / denominator
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    horizontal = np.linalg.norm(jacobian[0]) * circumference / pi
    return {
        "available": True,
        "status": "Experimental local ground-disc approximation; not validated ball size.",
        "ground_assumed": True,
        "horizontal_diameter_pixels": horizontal.tolist(),
        "ground_disc_axes_pixels_at_mid_diameter":
            (singular_values * np.mean(circumference) / pi).tolist(),
        "ground_disc_jacobian_pixels_per_metre": jacobian.tolist(),
        "sphere_height_pixels": None,
        "hard_rejection_allowed": False,
    }
