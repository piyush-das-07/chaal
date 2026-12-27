"""Offline, experimental vetting of saved team votes. Never reconcile IDs here."""

from collections import defaultdict
from itertools import pairwise
from math import dist

import numpy as np

from src.teams.local_kits import TEAMS, classify_track


def switch_control(rows, centers):
    """Use local votes only when two sustained, conflicting kit runs exist.

    Inside a flagged track, preserve unknowns near contact. Reverting to a
    track-wide prediction there could silently assign the wrong participant.
    """
    trial = [row.copy() for row in rows]
    changes = classify_track(trial, centers)
    return [
        r["local"] if changes and r["role"] == "OUTFIELD_PLAYER" else r["team"]
        for r in trial
    ], changes


def corroborate(
    rows, local, changes, references, *, chroma=False, preserve_agreement=False
):
    """Cross-check a sustained kit run against an unmasked per-track reference.

    A pink referee can form the second masked cluster when dark jerseys are
    undersampled. Require the proposed kit to also resemble its saved palette.
    Neither agreeing colours nor a role conflict identifies the person.
    """
    if len(rows) != len(local):
        raise ValueError("Missing local decision")
    if not changes:
        return local.copy()
    result = ["UNKNOWN"] * len(rows)
    if preserve_agreement:
        # Keep an existing outfield assignment only where the local evidence
        # independently agrees. Never fill missing votes or transfer a kit.
        result = [
            r["team"]
            if r["role"] == "OUTFIELD_PLAYER" and r["team"] == vote and vote in TEAMS
            else "UNKNOWN"
            for r, vote in zip(rows, local, strict=True)
        ]
    if references is None:
        return result
    for event in changes:
        for run in (event["before"], event["after"]):
            indices = [
                i
                for i, r in enumerate(rows)
                if run["first"] <= r["frame"] <= run["last"]
                and local[i] == run["team"]
                and r["role"] == "OUTFIELD_PLAYER"
            ]
            values = [rows[i]["raw"][3:] for i in indices if clean(rows[i])]
            if len(values) < 3:
                continue
            center = np.median(values, axis=0)
            k = TEAMS.index(run["team"])
            # Remove L only if the two teams still separate in a,b. A black
            # and white pairing may otherwise become indistinguishable.
            offset = int(chroma and dist(references[0][1:], references[1][1:]) >= 20)
            cost = dist(center[offset:], references[k][offset:])
            if cost <= 25 and cost + 10 < dist(
                center[offset:], references[1 - k][offset:]
            ):
                for i in indices:
                    result[i] = run["team"]
    return result


def clean(row):
    return (
        row["role"] == "OUTFIELD_PLAYER"
        and row["overlap"] < 0.10
        and row["score"] >= 0.45
        and row["raw"] is not None
        and row.get("id") is not None
    )


def gallery(rows):
    """One vote per short track or local ID per shot to limit temporal duplication."""
    refs = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if clean(row) and row["team"] in TEAMS and row["inside"] is True:
            refs[row["team"]][row["shot"], row["id"]].append(row["raw"][3:])
    centers = []
    for team in TEAMS:
        medians = [
            np.median(values, axis=0)
            for values in refs[team].values()
            if len(values) >= 2
        ]
        if len(medians) < 4:
            return None
        centers.append(np.median(medians, axis=0).tolist())
    if not np.isfinite(centers).all() or dist(*centers) < 35:
        return None
    return centers


def vet(rows, center, frame, radius=15):
    """Review one saved team using temporally local, isolated torsos within one ID."""
    active = next(r for r in rows if r["frame"] == frame)
    saved = active["team"]
    if active["role"] != "OUTFIELD_PLAYER":
        return "UNKNOWN", "role"
    if center is None:
        return saved, "no_gallery"
    near = []
    for row in rows:
        if (row["id"], row["shot"]) != (active["id"], active["shot"]):
            raise ValueError("Mixed tracks")
        if abs(row["frame"] - frame) <= radius:
            near.append(row)
    # Do not bridge a long absence between the current observation and votes.
    near.sort(key=lambda r: r["frame"])
    if any(b["frame"] - a["frame"] > 5 for a, b in pairwise(near)):
        return saved, "gap"
    values = [r["raw"][3:] for r in near if clean(r)]
    if len(values) < 3:
        return saved, "insufficient"
    sample = np.median(values, axis=0)
    dispersion = np.median([dist(v, sample) for v in values])
    if dispersion > 15:
        return saved, "mixed"
    distances = [dist(c, sample) for c in center]
    # Outliers may be referees or staff. A kit mismatch cannot determine their role.
    if min(distances) > 35:
        return "UNKNOWN", "outlier"
    winner = int(np.argmin(distances))
    if min(distances) > 25 or abs(distances[0] - distances[1]) < 10:
        return saved, "ambiguous"
    support = sum(
        dist(v, center[winner]) + 10 < dist(v, center[1 - winner]) for v in values
    )
    if support / len(values) < 0.8:
        return saved, "disagreement"
    return TEAMS[winner], "confirmed" if TEAMS[winner] == saved else "local_vote"
