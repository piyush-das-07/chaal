"""Observed tracklet boundaries; no identity correction or causal attribution."""

from collections import Counter
from math import isfinite


class TrackletBoundaryAudit:
    """Stream saved frames into contiguous, shot-scoped clean/risky segments."""

    def __init__(self, overlap_threshold=0.35):
        if not isfinite(overlap_threshold) or not 0 < overlap_threshold <= 1:
            raise ValueError("overlap_threshold must be in (0, 1]")
        self.threshold = overlap_threshold
        self.active = {}
        self.segments = []
        self.previous = None
        self.frames = 0
        self.cuts = []
        self.ids = set()
        self.observations = 0
        self.continuity = 0

    def _close(self, key, reason):
        record = self.active.pop(key)
        record["end_reason"] = reason
        record["teams"] = dict(record["teams"])
        record["roles"] = dict(record["roles"])
        self.segments.append(record)

    def update(self, frame):
        index = frame["frame"]
        if not isinstance(index, int) or index < 0 or (self.previous is not None and index <= self.previous):
            raise ValueError("source frames must be strictly increasing nonnegative integers")
        players = frame["players"]
        keys = [(p["shot"], p["id"]) for p in players]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate shot/local ID in source frame")
        discontinuity = "cut" if frame.get("cut") else (
            "source_gap" if self.previous is not None and index != self.previous + 1 else None)
        if frame.get("cut"):
            self.cuts.append(index)
        if discontinuity:
            self.continuity += 1
            for key in list(self.active):
                self._close(key, discontinuity)
        present = set(keys)
        for key in list(self.active):
            if key not in present:
                self._close(key, "observation_missing")
        for key, player in zip(keys, players, strict=True):
            overlap = player.get("overlap")
            if overlap is not None and (not isfinite(overlap) or not 0 <= overlap <= 1):
                raise ValueError("overlap must be null or finite fraction")
            quality = "unknown" if overlap is None else "risky" if overlap >= self.threshold else "clean_proxy"
            reason = discontinuity or ("source_start" if self.previous is None else "new_or_returning")
            if key in self.active and self.active[key]["quality"] != quality:
                self._close(key, "quality_change")
                reason = "quality_change"
            if key not in self.active:
                self.active[key] = {"continuity": self.continuity, "shot": key[0], "local_id": key[1], "start": index,
                    "end": index, "observations": 0, "quality": quality, "start_reason": reason,
                    "teams": Counter(), "roles": Counter(), "start_box": list(player["box"]),
                    "end_box": list(player["box"])}
            record = self.active[key]
            record["end"] = index
            record["end_box"] = list(player["box"])
            record["observations"] += 1
            record["teams"][player.get("team", "UNKNOWN")] += 1
            record["roles"][player.get("role", "UNKNOWN")] += 1
            self.ids.add(key[1])
            self.observations += 1
        self.frames += 1
        self.previous = index

    def finish(self):
        for key in list(self.active):
            self._close(key, "end_of_input")
        return {"frames": self.frames, "observations": self.observations,
                "distinct_local_ids": len(self.ids), "cuts": self.cuts,
                "segments": sorted(self.segments, key=lambda r: (r["start"], r["shot"], r["local_id"])),
                "status": "Experimental observation boundaries; not verified identity fragmentation"}


def safe_endpoint_pair(first, second):
    """Necessary endpoint constraints, never sufficient evidence of person identity."""
    if (first["continuity"] != second["continuity"] or first["shot"] != second["shot"]
            or first["end"] >= second["start"]):
        return False
    if any(p["quality"] != "clean_proxy" for p in (first, second)):
        return False
    # Known contradictory labels or internally mixed labels are not safe endpoints.
    for field, known in (("teams", {"TEAM_1", "TEAM_2"}),
                         ("roles", {"OUTFIELD_PLAYER", "GOALKEEPER", "REFEREE"})):
        a, b = (set(p[field]) & known for p in (first, second))
        if len(a) != 1 or len(b) != 1 or a != b:
            return False
    return second["start_reason"] not in {"cut", "source_gap"}


def safe_component_join(left, right):
    """Check every constituent interval, preventing unsafe transitive merges.

    These are necessary constraints only; a True result never verifies identity.
    """
    if not left or not right:
        return False
    combined = sorted([*left, *right], key=lambda p: p["start"])
    if not all(safe_endpoint_pair(a, b) for i, a in enumerate(combined) for b in combined[i+1:]):
        return False
    return max(p["end"] for p in left) < min(p["start"] for p in right)
