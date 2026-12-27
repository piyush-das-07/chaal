"""Versioned calibration candidates and independent, frame-bound holdout checks."""

from dataclasses import dataclass

import cv2
import numpy as np

CONVENTION = "centre-origin:x-length-right:y-width-down:metres"


@dataclass(frozen=True)
class ValidationLimits:
    minimum_points: int = 4
    maximum_error_metres: float = 1.0
    maximum_error_pixels: float = 5.0
    minimum_image_hull_fraction: float = 0.05


def transform(points, matrix):
    """Reject singular, nonfinite and horizon-crossing mappings."""
    try:
        xy, h = np.asarray(points, float).reshape(-1, 2), np.asarray(matrix, float)
    except (TypeError, ValueError):
        return None
    if h.shape != (3, 3) or not np.isfinite(h).all() or not np.isfinite(xy).all():
        return None
    if np.linalg.matrix_rank(h) != 3:
        return None
    scale = np.linalg.norm(h)
    if not scale or not np.isfinite(scale):
        return None
    h = h / scale
    if np.linalg.cond(h) > 1e10:
        return None
    q = np.c_[xy, np.ones(len(xy))] @ h.T
    w = q[:, 2]
    if not len(w) or np.any(np.abs(w) < 1e-8) or np.any(np.sign(w) != np.sign(w[0])):
        return None
    return q[:, :2] / w[:, None]


def candidate_record(
    *,
    source_sha256,
    frame,
    timestamp,
    image_size,
    geometry,
    matrix,
    method,
    reference_frame,
    shot,
    frame_sha256,
    provenance,
    fit_annotation_ids=(),
    cut=False,
):
    """Persist an estimate without turning fit residuals into validation."""
    h = np.asarray(matrix, float) if matrix is not None else None
    valid = (
        h is not None
        and h.shape == (3, 3)
        and np.isfinite(h).all()
        and np.linalg.matrix_rank(h) == 3
    )
    return {
        "schema_version": 2,
        "coordinate_convention": CONVENTION,
        "source_sha256": source_sha256,
        "frame": frame,
        "timestamp": timestamp,
        "image_size": list(image_size),
        "geometry": geometry,
        "shot": shot,
        "frame_sha256": frame_sha256,
        "method": method,
        "reference_frame": reference_frame,
        "provenance": provenance,
        "fit_annotation_ids": list(fit_annotation_ids),
        "fit_landmark_names": [name.split(":")[-1] for name in fit_annotation_ids],
        "cut": bool(cut),
        "image_to_pitch": h.tolist() if valid else None,
        "pitch_to_image": np.linalg.inv(h).tolist() if valid else None,
        "status": "estimated" if valid else "rejected",
        "reason": "Independent landmark review required"
        if valid
        else "No nonsingular estimate",
    }


def validate_record(record, review, limits=None):
    """Evaluate separate manually confirmed measurements, never fitting them."""
    limits = limits or ValidationLimits()

    def unavailable(reason):
        return {"accepted": False, "reason": reason}

    if not isinstance(record, dict) or not isinstance(review, dict):
        return unavailable("Calibration or verified review unavailable")
    if (
        record.get("schema_version") != 2
        or record.get("coordinate_convention") != CONVENTION
    ):
        return unavailable("Incompatible calibration contract")
    if record.get("cut"):
        return unavailable("Camera-cut frame")
    if not review or review.get("confirmed") is not True or not review.get("reviewer"):
        return unavailable("Independent human verification pending")
    for field in ("source_sha256", "frame", "frame_sha256", "image_size", "geometry"):
        if review.get(field) != record.get(field):
            return unavailable("Review identity mismatch: " + field)
    points = review.get("points", [])
    if not isinstance(points, list) or not all(isinstance(p, dict) for p in points):
        return unavailable("Malformed holdout points")
    ids = [p.get("annotation_id") for p in points]
    if (
        len(points) < limits.minimum_points
        or any(not i for i in ids)
        or len(set(ids)) != len(ids)
    ):
        return unavailable("Insufficient distinct holdout measurements")
    if set(ids) & set(record.get("fit_annotation_ids", [])):
        return unavailable("Fitting annotations cannot validate the fitted homography")
    if record.get("frame") == record.get("reference_frame") and {
        p.get("name") for p in points
    } & set(record.get("fit_landmark_names", [])):
        return unavailable("Fitting landmarks reused on the reference frame")
    if any(
        p.get("usage") != "evaluation" or p.get("confirmed") is not True for p in points
    ):
        return unavailable("Unconfirmed or non-evaluation landmark")
    try:
        image = np.asarray([p["image"] for p in points], float)
        pitch = np.asarray([p["pitch"] for p in points], float)
        width, height = record["image_size"]
        if image.shape != (len(points), 2) or pitch.shape != image.shape:
            return unavailable("Invalid point dimensions")
        if not np.isfinite(image).all() or not np.isfinite(pitch).all():
            return unavailable("Nonfinite holdout")
        geometry = record["geometry"]
        if np.any(np.abs(pitch[:, 0]) > geometry["length"] / 2) or np.any(
            np.abs(pitch[:, 1]) > geometry["width"] / 2
        ):
            return unavailable("Holdout world coordinates outside configured pitch")
        if len(np.unique(image, axis=0)) != len(points) or len(
            np.unique(pitch, axis=0)
        ) != len(points):
            return unavailable("Repeated holdout coordinates")
        if (
            not np.all((image >= 0) & (image < [width, height]))
            or np.linalg.matrix_rank(image - image.mean(axis=0)) < 2
            or np.linalg.matrix_rank(pitch - pitch.mean(axis=0)) < 2
        ):
            return unavailable("Out-of-image or collinear holdout")
        area = cv2.contourArea(cv2.convexHull(image.astype(np.float32)))
        if area / (width * height) < limits.minimum_image_hull_fraction:
            return unavailable("Holdouts have insufficient image coverage")
        h = np.asarray(record["image_to_pitch"], float)
        inv = np.linalg.inv(h)
        if not np.allclose(np.asarray(record["pitch_to_image"], float), inv):
            return unavailable("Inverse matrix mismatch")
        mapped, reproj = transform(image, h), transform(pitch, inv)
        if mapped is None or reproj is None:
            return unavailable("Invalid homography or projective horizon")
        metres = np.linalg.norm(mapped - pitch, axis=1)
        pixels = np.linalg.norm(reproj - image, axis=1)
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
        return unavailable("Malformed calibration or review")
    accepted = (
        float(metres.max()) <= limits.maximum_error_metres
        and float(pixels.max()) <= limits.maximum_error_pixels
    )
    return {
        "accepted": accepted,
        "reason": "Independent frame checks passed"
        if accepted
        else "Independent error exceeds limits",
        "landmarks": len(points),
        "mean_error_metres": float(metres.mean()),
        "max_error_metres": float(metres.max()),
        "mean_error_pixels": float(pixels.mean()),
        "max_error_pixels": float(pixels.max()),
        "image_hull_fraction": area / (width * height),
        "reviewer": review["reviewer"],
        "scope": "Reviewed frame under configured pitch dimensions",
    }
