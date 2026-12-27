"""Validate the presentation boundary, independent of detector implementations."""

from math import isfinite

VERSION = 1


def finite(value):
    return (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and isfinite(value)
    )


def point(value):
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(finite(v) for v in value)
    )


def validate_page(page):
    if (
        type(page.get("schema_version")) is not int
        or page.get("schema_version") != VERSION
        or not isinstance(page.get("analysis_id"), str)
    ):
        raise ValueError("Unsupported analysis page")
    previous = -1
    previous_time = -1.0
    for frame in page["frames"]:
        i = frame["frame"]
        if (
            type(i) is not int
            or i <= previous
            or i < 0
            or not finite(frame["timestamp"])
            or frame["timestamp"] < 0
            or frame["timestamp"] <= previous_time
        ):
            raise ValueError("Invalid source frame or timestamp")
        previous = i
        previous_time = frame["timestamp"]
        if type(frame["calibration"]["available"]) is not bool or not isinstance(
            frame["calibration"]["reason"], str
        ):
            raise ValueError("Calibration availability requires a reason")
        for p in frame["players"]:
            if (
                p["original_track_id"] is not None
                and type(p["original_track_id"]) is not int
            ):
                raise ValueError("Original identity must be traceable")
            if not all(isinstance(p[k], str) for k in ("team", "role")):
                raise ValueError("Missing class labels")
            box = p["box"]
            if box is not None and (
                len(box) != 4
                or not all(finite(v) for v in box)
                or box[2] <= box[0]
                or box[3] <= box[1]
            ):
                raise ValueError("Invalid observed box")
            for k in ("contact", "pitch"):
                loc = p[k]
                if loc is not None and (
                    not point([loc["x"], loc["y"]])
                    or loc["state"]
                    not in {
                        "observed",
                        "estimated",
                        "uncertain",
                        "predicted",
                        "interpolated",
                    }
                ):
                    raise ValueError("Position must carry an explicit state")
            if p["contact"] is not None and not isinstance(p["contact"]["source"], str):
                raise ValueError("Contact source missing")
            for value in (p["confidence"]["detection"], p["quality"]["overlap"]):
                if value is not None and (not finite(value) or not 0 <= value <= 1):
                    raise ValueError("Invalid score")
        ball = frame["ball"]
        if ball is not None and (
            not point(ball["point"])
            or ball["state"]
            not in {"observed", "estimated", "uncertain", "predicted", "interpolated"}
            or not isinstance(ball["provenance"], str)
        ):
            raise ValueError("Ball positions need state and provenance")
    return page
