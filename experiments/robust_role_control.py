"""Reduce nearest-neighbour bias from an imbalanced, noisy role gallery."""

import json
import time
from collections import Counter
from math import dist

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from experiments.role_appearance import ROOT, read
from src.teams.local_kits import TEAMS


def build_palette(samples, exclude):
    """Robust class centres from different times. Two teams, no forced second keeper."""
    ref = {}
    for cls in (1, 2, 3):
        data = np.array(
            [p for t, k, p in samples if k == cls and abs(t - exclude) > 60]
        )
        if len(data) < 10:
            continue
        if cls == 2:
            model = KMeans(n_clusters=len(TEAMS), n_init=4, random_state=42).fit(data)
            groups = [data[model.labels_ == i] for i in range(len(TEAMS))]
            if min(map(len, groups)) < 0.1 * len(data):
                continue
        else:
            groups = [data]
        ref[cls] = [np.median(g, axis=0).tolist() for g in groups]
    return ref


def decide(ref, crop, allowed):
    if crop is None or any(k not in ref for k in allowed):
        return None
    (first, winner), (second, _) = sorted(
        (min(dist(crop, v) for v in ref[k]), k) for k in allowed
    )
    if first > 32 or second - first < 10:
        return None
    return winner


def main():
    start = time.perf_counter()
    data = read(ROOT / "lab.json")
    pairs = read(ROOT / "pairs.json")
    inputs = {}
    # Fit once per 10-second block, excluding the entire block and two seconds either side.
    with threadpool_limits(2):
        for block in sorted({i // 300 for i, _, _ in data["targets"]}):
            samples = [
                row
                for row in data["samples"]
                if row[0] < block * 300 - 60 or row[0] >= (block + 1) * 300 + 60
            ]
            inputs[block] = build_palette(samples, block * 300 + 150)
    decisions = {}
    for entry, (i, j, value) in zip(pairs, data["targets"], strict=True):
        assert (i, j) == (entry["frame"], entry["winner"])
        decision = decide(
            inputs[i // 300], value, [entry["a"]["class_id"], entry["b"]["class_id"]]
        )
        decisions[f"{i}_{j}_{entry['secondary']}"] = decision
    assert len(decisions) == len(pairs)
    results = Counter()
    for p, r in zip(
        read(ROOT / "sample.json"), read(ROOT / "diagnosis.json")["rows"], strict=True
    ):
        truth = r["reviewed_class"]
        value = decisions[f"{p['frame']}_{p['winner']}_{p['secondary']}"]
        results["correct"] += value == truth
        results["withheld"] += value is None
        results["incorrect"] += value is not None and value != truth
        results["fallback_correct"] += (value or p["a"]["class_id"]) == truth
    report = {
        "gallery": inputs,
        "decisions": decisions,
        "developer_sample": results,
        "seconds": time.perf_counter() - start,
    }
    (ROOT / "robust_roles.json").write_text(json.dumps(report))
    print(
        results,
        "assigned",
        sum(v is not None for v in decisions.values()),
        report["seconds"],
    )


if __name__ == "__main__":
    main()
