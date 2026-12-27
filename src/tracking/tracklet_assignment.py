"""Conservative offline flank matching, without rewriting local tracker identities."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def unit(vector):
    size = np.linalg.norm(vector)
    return vector / size if size > 1e-8 else np.zeros_like(vector)


def assign_flanks(
    entrants, exits, *, appearance=True, kit_veto=False, maximum=0.8, margin=0.08
):
    """Link compatible endpoints across one short interval, or abstain.

    Endpoints must share one shot and a coordinate system. The default is
    measured pitch positions. An explicit image comparison uses box heights
    instead of metres and needs both endpoints in the same reference image.
    """
    if not entrants or not exits:
        return []
    costs = np.full((len(entrants), len(exits)), np.inf)
    for i, a in enumerate(entrants):
        for j, b in enumerate(exits):
            dt = b["time"] - a["time"]
            if (
                not 0 < dt <= 2
                or a["shot"] != b["shot"]
                or a["xy"] is None
                or b["xy"] is None
            ):
                continue
            # Different reliable kits can exclude a pairing. Agreement earns no bonus.
            if (
                kit_veto
                and None not in (a.get("kit"), b.get("kit"))
                and a["kit"] != b["kit"]
            ):
                continue
            space = a.get("space", "pitch")
            if space != b.get("space", "pitch"):
                continue
            if space == "pitch":
                scale = 2 + 11 * dt
            elif (
                space == "image"
                and a.get("reference") is not None
                and a["reference"] == b.get("reference")
            ):
                heights = [p.get("height_px", 0) for p in (a, b)]
                if not np.isfinite(heights).all() or min(heights) <= 0:
                    continue
                scale = (0.5 + 5 * dt) * float(np.mean(heights))
            else:
                continue
            delta = np.asarray(b["xy"]) - np.asarray(a["xy"])
            if not np.isfinite(delta).all() or np.linalg.norm(delta) > scale:
                continue
            # Average forward and backward endpoint errors. Velocities are local
            # regression coefficients only, not validated running-speed estimates.
            motion = sum(
                np.linalg.norm(delta - np.asarray(p["velocity"]) * dt) for p in (a, b)
            ) / (2 * scale)
            if not np.isfinite(motion):
                continue
            if appearance:
                if a["feature"] is None or b["feature"] is None:
                    continue
                cosine = unit(np.asarray(a["feature"])) @ unit(np.asarray(b["feature"]))
                if not np.isfinite(cosine) or cosine <= 0:
                    continue
                costs[i, j] = 0.5 * motion + 0.5 * (1 - cosine)
            else:
                costs[i, j] = motion
    # Private dummy columns are an explicit alternative to unsafe assignment.
    dummy = np.full((len(entrants), len(entrants)), maximum)
    ii, jj = linear_sum_assignment(np.column_stack((costs, dummy)))
    results = []
    for i, j in zip(ii, jj, strict=True):
        if j >= len(exits):
            continue
        alternatives = np.r_[np.delete(costs[i], j), np.delete(costs[:, j], i), maximum]
        separation = float(alternatives.min() - costs[i, j])
        if separation < margin:
            continue
        results.append(
            {
                "entry": entrants[i]["id"],
                "exit": exits[j]["id"],
                "cost": float(costs[i, j]),
                "margin": separation,
            }
        )
    return results
