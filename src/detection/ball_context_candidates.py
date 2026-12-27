"""Match output channels to source time before combining temporal hypotheses."""

from math import hypot, isfinite


def context_candidates(windows, target, limit=8, radius=11.25):
    """Return matched-target middle/control and additive context proposals.

    Each window starts at its key and supplies three chronological output lists.
    Peaks are [score,native_x,native_y]. Missing context causes abstention.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("Candidate budget must be a positive integer")
    try:
        valid_radius = isfinite(radius) and radius >= 0
    except TypeError:
        valid_radius = False
    if not valid_radius:
        raise ValueError("Invalid candidate budget or duplicate radius")
    keys = [target - 2, target - 1, target]
    if any(k not in windows or len(windows[k]) != 3 for k in keys):
        return None
    raw = []
    for start in keys:
        channel = target - start
        for peak in windows[start][channel]:
            try:
                valid = len(peak) == 3 and all(isfinite(v) for v in peak)
            except TypeError:
                valid = False
            if not valid:
                raise ValueError("Peaks must be finite score/x/y triplets")
        raw.extend(
            {
                "score": float(p[0]),
                "point": [float(p[1]), float(p[2])],
                "window_start": start,
                "output_channel": channel,
                "target_frame": target,
            }
            for p in windows[start][channel]
        )
    unique = []
    for p in sorted(raw, key=lambda p: -p["score"]):
        if all(
            hypot(p["point"][0] - q["point"][0], p["point"][1] - q["point"][1]) > radius
            for q in unique
        ):
            unique.append(p)
    middle = [p for p in raw if p["window_start"] == target - 1]
    return {
        "middle": middle[:limit],
        "raw_union": raw,
        "unique_union": unique,
        "budget_union": unique[:limit],
    }
