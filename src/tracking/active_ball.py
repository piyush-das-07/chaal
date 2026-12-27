"""Experimental soft evidence ranking and conservative active-ball continuity."""

from math import dist, isfinite


def rank_candidates(candidates, evidence=None, penalties=None):
    """Rank actual measurements; supplied risk values are hypotheses in [0,1].

    Missing evidence contributes zero, never an invalidity assumption. Spot and
    boundary penalties must include calibration uncertainty in the caller. A
    stationary real ball can share either cue, so scores never prove spare/paint.
    Confidence is model-specific, not a calibrated probability.
    """
    weights = {"spot_attachment": .2, "outside_pitch": .15,
               "size_mismatch": .1, "appearance_mismatch": .15}
    if penalties is not None:
        if set(penalties) - set(weights):
            raise ValueError("Unknown penalty name.")
        weights.update(penalties)
    if any(not isfinite(v) or v < 0 for v in weights.values()):
        raise ValueError("Penalties must be finite and nonnegative.")
    if evidence is None:
        evidence = [{} for _ in candidates]
    if len(evidence) != len(candidates):
        raise ValueError("Evidence must match actual candidate indices.")
    rows = []
    for index, (candidate, cues) in enumerate(zip(candidates, evidence, strict=True)):
        reasons, cost = {}, 0.
        for name, weight in weights.items():
            value = cues.get(name)
            if value is None:
                continue
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Evidence risks must be finite in [0,1].")
            reasons[name] = value * weight
            cost += value * weight
        rows.append({"candidate_index": index, "candidate": candidate,
                     "score": candidate.confidence-cost, "penalties": reasons,
                     "status": "unvalidated evidence ranking"})
    return sorted(rows, key=lambda row: row["score"], reverse=True)


class ActiveBallAssociation:
    """Require explicit seeding, preserve identity through gaps, never force replacement.

    A seed is an externally accepted real measurement, not automatic proof of the
    active ball. Camera motion must be supplied as a predicted image centre. No
    stale-anchor recovery is attempted after the configured missing-frame window.
    """

    def __init__(self, radius=50., max_gap_frames=3, ambiguity_margin=.1):
        if not all(isfinite(v) and v > 0 for v in (radius, ambiguity_margin)) or max_gap_frames < 0:
            raise ValueError("Use positive association settings and nonnegative gap.")
        self.radius, self.max_gap, self.margin = radius, max_gap_frames, ambiguity_margin
        self.reset()

    def reset(self):
        self.anchor = self.last_index = self.last_observed = None

    def seed(self, index, measurement):
        self.anchor, self.last_observed, self.last_index = measurement.center, index, index

    def update(self, index, ranked, predicted_center=None):
        if self.last_index is not None and index <= self.last_index:
            raise ValueError("Use increasing source frames.")
        self.last_index = index
        result = {"observation": None, "state": "uncertain", "prediction": None,
                  "reason": "Explicit active-ball initialization is required."}
        if self.anchor is None:
            return result
        gap = index-self.last_observed
        if gap > self.max_gap+1:
            return {**result, "state": "lost", "reason": "Identity expired; no automatic spare-ball replacement."}
        center = predicted_center if predicted_center is not None else self.anchor
        valid = [row for row in ranked if dist(row["candidate"].center, center) <= self.radius*gap]
        if valid and (len(valid) == 1 or valid[0]["score"]-valid[1]["score"] >= self.margin):
            selected = valid[0]["candidate"]
            self.anchor, self.last_observed = selected.center, index
            return {"observation": selected, "state": "observed" if gap == 1 else "reacquired",
                    "prediction": None, "reason": "Actual measurement associated with initialized identity."}
        return {**result, "reason": "No unique continuous candidate; replacement withheld."}
