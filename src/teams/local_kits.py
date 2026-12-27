"""Development only. Separate kit transitions from verified person identities."""

import itertools
from collections import Counter
from math import dist

import numpy as np
from sklearn.cluster import KMeans

TEAMS = ("TEAM_1", "TEAM_2")


def fit(people, *, minimum_score=0.75):
    """Clustering uses clean torsos. Saved names determine only cluster permutation."""
    clean = [
        p
        for p in people
        if p["kit"]
        and p["overlap"] < 0.10
        and p["score"] >= minimum_score
        and p["inside"] is True
        and p["role"] == "OUTFIELD_PLAYER"
        and p["kit"][3] >= 0.7
    ]
    if len(clean) < 20:
        return None
    features = np.array([p["kit"][:3] for p in clean])
    model = KMeans(n_clusters=2, random_state=42, n_init=4).fit(features)
    centers = [
        np.median(features[model.labels_ == i], axis=0).tolist() for i in range(2)
    ]
    votes = Counter(
        (p["team"], int(k)) for p, k in zip(clean, model.labels_, strict=True)
    )
    direct = sum(votes[t, i] for i, t in enumerate(TEAMS))
    reverse = sum(votes[t, 1 - i] for i, t in enumerate(TEAMS))
    if (
        min(np.bincount(model.labels_, minlength=2)) < 0.10 * len(clean)
        or abs(direct - reverse) < 0.1 * len(clean)
        or dist(*centers) < 35
    ):
        return None
    return centers if direct > reverse else centers[::-1]


def evidence(p, centers):
    """Signed colour margin, bounded by visibility. No probability interpretation."""
    if (
        centers is None
        or p["role"] != "OUTFIELD_PLAYER"
        or not p["kit"]
        or p["overlap"] >= 0.45
    ):
        return 0.0
    left, right = (dist(c, p["kit"][:3]) for c in centers)
    separation = dist(*centers)
    if min(left, right) > 0.55 * separation:
        return 0.0
    return (left - right) / separation * p["kit"][3] * p["score"] * (1 - p["overlap"])


def classify_track(rows, centers, radius=15):
    """Bidirectional local voting within a shot and ID. Return review flags only."""
    if not rows:
        return []
    if any(p["id"] != rows[0]["id"] or p["shot"] != rows[0]["shot"] for p in rows):
        raise ValueError("Mixed IDs or shots")
    times = np.array([p["frame"] for p in rows])
    if np.any(np.diff(times) <= 0):
        raise ValueError("A track must have unique, increasing frame times")
    values = np.asarray([evidence(p, centers) for p in rows])
    left = np.searchsorted(times, times - radius)
    right = np.searchsorted(times, times + radius, side="right")
    # Do not carry a kit vote over a long missing interval.
    for k in np.flatnonzero(np.diff(times) > radius):
        left[k + 1 :] = np.maximum(left[k + 1 :], k + 1)
        right[: k + 1] = np.minimum(right[: k + 1], k + 1)

    def window(x):
        sums = np.r_[0.0, np.cumsum(x)]
        return sums[right] - sums[left]

    total = window(np.abs(values))
    vote = window(values)
    agreement = np.abs(vote) / np.maximum(total, 1e-6)
    valid = (window(values != 0) >= 3) & (total >= 0.85) & (agreement >= 0.7)
    runs = []
    for i, p in enumerate(rows):
        team = (
            TEAMS[int(vote[i] > 0)]
            if valid[i] and p["role"] == "OUTFIELD_PLAYER"
            else "UNKNOWN"
        )
        p.update(
            local=team,
            agreement=round(float(agreement[i]), 3)
            if valid[i] and team in TEAMS
            else None,
        )
        if team == "UNKNOWN":
            continue
        if (
            not runs
            or runs[-1]["team"] != team
            or p["frame"] - runs[-1]["last"] > radius
        ):
            runs.append({"first": p["frame"], "last": p["frame"], "team": team, "n": 0})
        runs[-1]["last"] = p["frame"]
        runs[-1]["n"] += 1
    strong = [r for r in runs if r["n"] >= 15]
    return [
        {"id": rows[0]["id"], "shot": rows[0]["shot"], "before": a, "after": b}
        for a, b in itertools.pairwise(strong)
        if a["team"] != b["team"]
    ]


def duplicate_hypotheses(people, pairs, lengths):
    """Quarantine a short, overlapping second box only when a stable peer exists."""
    flags = set()
    for a, b, _, iou in pairs:
        p, q = sorted((people[a], people[b]), key=lambda v: lengths[v["id"]])
        if (
            iou >= 0.8
            and lengths[p["id"]] <= 10
            and lengths[q["id"]] >= 30
            and p["score"] < q["score"]
        ):
            flags.add(p["id"])
    return flags
