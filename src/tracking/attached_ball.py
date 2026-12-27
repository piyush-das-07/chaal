"""Optional offline evidence for football candidates. No new positions are generated."""

from math import dist, exp

import numpy as np


def project(matrix, point):
    if matrix is None:
        return None
    p = matrix @ [*point, 1.0]
    return p[:2] / p[2] if np.isfinite(p).all() and abs(p[2]) > 1e-8 else None


def spot_evidence(matrix, box, length=105.0, uncertainty=0.5):
    """Return a scale-relative risk and pitch proxy. Uncertainty is a sensitivity setting."""
    if matrix is None:
        return None
    a, b, c, d = box
    center = np.array([(a + c) / 2, (b + d) / 2])
    ground = project(matrix, center)
    if ground is None or not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 1e9:
        return None
    spot = min(
        (11 - length / 2, 0.0, length / 2 - 11), key=lambda x: abs(x - ground[0])
    )
    inverse = np.linalg.inv(matrix)
    pixel = project(inverse, (spot, 0))
    if pixel is None:
        return None
    # Quotient rule for a planar homography. Pixel scale depends on both axes.
    jac = (inverse[:2, :2] - np.outer(pixel, inverse[2, :2])) / (
        inverse[2] @ [spot, 0, 1]
    )
    covariance = uncertainty**2 * (jac @ jac.T) + np.diag(
        [max(1, (c - a) / 2) ** 2, max(1, (d - b) / 2) ** 2]
    )
    delta = center - pixel
    risk = exp(-0.5 * float(delta @ np.linalg.solve(covariance, delta)))
    return {
        "ground": ground.tolist(),
        "spot": spot,
        "projected": pixel.tolist(),
        "proximity": risk,
    }


def attachment(layers, i, j, shots, feet, radius=15):
    """Repeated evidence across nearby frames. A gap in geometry never votes for paint."""
    here = layers[i][j]
    if not here or here["proximity"] < 0.01:
        return {}
    point = here["ground"]
    support = []
    departure = False
    for sign in (-1, 1):
        current = point
        chain = True
        for k in range(1, radius + 1):
            t = i + sign * k
            if t < 0 or t >= len(layers) or shots[t] != shots[i]:
                break
            neighbours = [p["ground"] for p in layers[t] if p is not None]
            if not neighbours:
                chain = False
                continue
            # A connected incoming or departing measurement reduces risk at a restart.
            if chain and k <= 5:
                nxt = min(neighbours, key=lambda q: dist(q, current))
                chain = dist(nxt, current) < 0.85
                if chain and dist(nxt, point) > 0.65:
                    departure = True
                current = nxt
            delta = min(dist(point, q) for q in neighbours)
            if delta < 0.7:
                support.append(exp(-0.5 * (delta / 0.32) ** 2))
    if len(support) < 4:
        return {"support": len(support)}
    persistence = min(1.0, len(support) / 10) * float(np.median(support))
    interaction = any(dist(point, q) < 1.6 for q in feet)
    # Soft suppression only. The offline path itself rewards persistent detections.
    penalty = (
        1.05
        * here["proximity"]
        * persistence
        * (0.15 if departure else 1.0)
        * (0.25 if interaction else 1.0)
    )
    return {
        "support": len(support),
        "persistence": persistence,
        "interaction": interaction,
        "departure": departure,
        "penalty": penalty,
    }


def bridge_path(layers, shots, matrices, max_gap=3):
    """Viterbi over observations with a restart option and paid gaps, no imputation."""
    scores, links = [], []
    best = 0.0
    end = None
    path = [None] * len(layers)
    for i, layer in enumerate(layers):
        if i and shots[i] != shots[i - 1]:
            best = 0.0
            end = None
        values = []
        origins = []
        # Restart from the best completed trajectory. Isolated weak peaks pay both edges.
        for score, x, y in layer:
            value, origin = best - 0.70, end
            for t in range(i - 1, max(-1, i - max_gap - 2), -1):
                if shots[t] != shots[i]:
                    break
                for k, (_, u, v) in enumerate(layers[t]):
                    ref = (u, v)
                    if matrices[i] is not None and matrices[t] is not None:
                        pt = project(matrices[t], ref)
                        warped = (
                            project(np.linalg.inv(matrices[i]), pt)
                            if pt is not None
                            else None
                        )
                        if warped is not None and dist(ref, warped) < 90 * (i - t):
                            ref = warped
                    jump = dist((x, y), ref)
                    if jump > 55 * (i - t):
                        continue
                    trial = (
                        scores[t][k]
                        + 0.45
                        - jump / (32 * (i - t) ** 0.5)
                        - 0.22 * (i - t - 1)
                    )
                    if trial > value:
                        value, origin = trial, (t, k)
            values.append(value + score - 0.43)
            origins.append(origin)
        scores.append(values)
        links.append(origins)
        if values and max(values) > best:
            best = max(values)
            end = (i, values.index(best))
        if i == len(layers) - 1 or shots[i + 1] != shots[i]:
            while end is not None:
                t, k = end
                path[t] = k
                end = links[t][k]
    return path


def replay(layers, boxes, matrices, cuts, feet):
    """Compare attachment and gap-aware association on the same candidate indices."""
    shots = np.cumsum([i in cuts for i in range(len(layers))])
    details = [
        [spot_evidence(m, b) for b in row]
        for m, row in zip(matrices, boxes, strict=True)
    ]
    adjusted = []
    for i, layer in enumerate(layers):
        row = []
        for j, (score, x, y) in enumerate(layer):
            info = details[i][j]
            if info:
                info.update(attachment(details, i, j, shots, feet[i]))
            row.append([(score - (info or {}).get("penalty", 0)), x, y])
        adjusted.append(row)
    return adjusted, details, bridge_path(adjusted, shots, matrices)


def states(path, layers, cuts):
    """A measurement after a gap is a reacquisition hypothesis, never a hidden point."""
    last = None
    for i, j in enumerate(path):
        if i in cuts:
            last = None
        if j is not None:
            yield "reacquired" if last is not None and last < i - 1 else "observed"
            last = i
        else:
            yield "uncertain" if layers[i] else "lost"
