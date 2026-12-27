"""Bounded motion estimates, gated on independent position and identity evidence."""

from itertools import pairwise
from math import hypot, isfinite


def readiness(row):
    """A calibration fit or kit group alone does not authorize physical metrics."""
    if not all(row.get(key) for key in ("position_validation_id", "identity_validation_id", "role_validation_id")):
        return "Independent position/identity/role validation is missing."
    if row.get("role") not in {"OUTFIELD_PLAYER", "GOALKEEPER"}:
        return "Player role is not established."
    if not row.get("calibration_reliable") or row.get("inside_pitch") is not True:
        return "Usable on-pitch calibration is missing."
    for key in ("timestamp", "pitch_x", "pitch_y", "position_error_bound_metres"):
        value = row.get(key)
        if not isinstance(value, (float, int)) or not isfinite(value):
            return "Finite coordinates, time and an independently justified error bound are required."
    if row["position_error_bound_metres"] < 0:
        return "Position error bounds must be nonnegative."
    return None


def estimate_motion(rows, max_gap_seconds=.05, minimum_window_seconds=.5):
    """Estimate window velocity, finite-difference acceleration and sampled distance.

    Bounds assume each supplied position error bound is valid. They cover coordinate
    error, not unobserved motion between samples. No smoothing, interpolation or
    footage-level validation is implied by passing these mathematical checks.
    """
    if max_gap_seconds <= 0 or minimum_window_seconds <= 0:
        raise ValueError("Use positive sampling-gap and window limits.")
    if len(rows) < 3:
        return {"available": False, "reason": "At least three observed positions are required."}
    reasons = sorted({reason for row in rows if (reason := readiness(row)) is not None})
    if reasons:
        return {"available": False, "reason": " ".join(reasons)}
    identity = {(row.get("track_id"), row.get("tracking_shot"), row["identity_validation_id"],
                 row["position_validation_id"]) for row in rows}
    if len(identity) != 1 or rows[0].get("track_id") is None:
        return {"available": False, "reason": "Identity, shot or position-validation scope changed."}
    for first, last in pairwise(rows):
        elapsed = last["timestamp"] - first["timestamp"]
        if not 0 < elapsed <= max_gap_seconds + 1e-9:
            return {"available": False, "reason": "Non-increasing timestamps or an observation gap."}
        if first.get("frame") is None or last.get("frame") != first["frame"] + 1:
            return {"available": False, "reason": "Source-frame continuity is missing."}
    start, middle, end = rows[0], rows[len(rows) // 2], rows[-1]
    duration = end["timestamp"] - start["timestamp"]
    if duration < minimum_window_seconds:
        return {"available": False, "reason": "Observation window is too short for this configuration."}

    def velocity(first, last):
        elapsed = last["timestamp"] - first["timestamp"]
        vector = ((last["pitch_x"] - first["pitch_x"]) / elapsed,
                  (last["pitch_y"] - first["pitch_y"]) / elapsed)
        error = (first["position_error_bound_metres"] + last["position_error_bound_metres"]) / elapsed
        return vector, error

    vector, velocity_error = velocity(start, end)
    speed = hypot(*vector)
    left, left_error = velocity(start, middle)
    right, right_error = velocity(middle, end)
    acceleration = hypot(right[0] - left[0], right[1] - left[1]) / (duration / 2)
    acceleration_error = (left_error + right_error) / (duration / 2)
    distance = lower = upper = 0.0
    for first, last in pairwise(rows):
        step = hypot(last["pitch_x"] - first["pitch_x"], last["pitch_y"] - first["pitch_y"])
        error = first["position_error_bound_metres"] + last["position_error_bound_metres"]
        distance += step
        lower += max(0, step - error)
        upper += step + error
    return {"available": True, "status": "conditional_on_supplied_validation_and_error_bounds",
            "duration_seconds": duration, "window_secant_speed_metres_per_second": speed,
            "speed_coordinate_error_bounds": [max(0, speed - velocity_error), speed + velocity_error],
            "finite_difference_acceleration_metres_per_second_squared": acceleration,
            "acceleration_coordinate_error_bounds": [max(0, acceleration - acceleration_error),
                                                      acceleration + acceleration_error],
            "observed_polyline_distance_metres": distance,
            "polyline_coordinate_error_bounds": [lower, upper],
            "distance_limitation": "Sampled polyline only; unseen motion between samples is not bounded."}
