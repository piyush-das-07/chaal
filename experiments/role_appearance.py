"""Resolve role conflicts by independent-in-time reference crop distances."""

import hashlib
import json
import time
from collections import Counter
from math import dist
from pathlib import Path

import cv2
import numpy as np

from experiments.broadcast_evidence import CACHE, torso
from experiments.role_conflict_replay import DEST, SOURCE, read

ROOT = DEST / "broadcast"
ROLES = {"GOALKEEPER": 1, "OUTFIELD_PLAYER": 2, "REFEREE": 3}


def extract():
    # Every half-second plus all conflicts. Only clean high-score reference samples.
    pairs = read(ROOT / "pairs.json")
    by_frame = {}
    for p in pairs:
        by_frame.setdefault(p["frame"], []).append(p)
    video = Path(read(SOURCE / "summary.json")["source_video"])
    with video.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    assert digest == read(next(CACHE.glob("extraction_*.json")))["sha256"]
    cap = cv2.VideoCapture(str(video))
    samples = []
    targets = []
    for path in sorted((CACHE / "blocks").glob("*.json")):
        for f in read(path):
            i = f["frame"]
            if not cap.grab():
                raise OSError(i)
            if i % 15 and i not in by_frame:
                continue
            ok, im = cap.retrieve()
            if not ok:
                raise OSError(i)
            if i % 15 == 0:
                for p in f["players"]:
                    if (
                        p["score"] < 0.75
                        or p["overlap"] >= 0.1
                        or p["role"] not in ROLES
                    ):
                        continue
                    value = torso(im, p["box"], [])
                    if value and value[3] >= 0.7:
                        samples.append([i, ROLES[p["role"]], value[:3]])
            for p in by_frame.get(i, []):
                value = torso(im, p["a"]["xyxy"], [])
                targets.append([i, p["winner"], value[:3] if value else None])
    cap.release()
    return {"sha": digest, "samples": samples, "targets": targets}


def classify(value, i, reference, allowed):
    """Three nearest frames per class. Exclude two seconds either side of the target."""
    if value is None:
        return None
    ranking = []
    for k in allowed:
        costs = {}
        for t, q in reference[k]:
            if abs(t - i) > 60:
                costs[t] = min(costs.get(t, 1e8), dist(q, value))
        if len(costs) < 3:
            return None
        ranking.append((float(np.median(sorted(costs.values())[:3])), k))
    (first, best), (second, _) = sorted(ranking)
    if first > 32 or second - first < 10:
        return None
    return best


def main():
    path = ROOT / "lab.json"
    start = time.perf_counter()
    if not path.exists():
        d = extract()
        with path.open("x") as fp:
            json.dump(d, fp)
    data = read(path)
    reference = {
        k: [(i, p) for i, c, p in data["samples"] if c == k] for k in (1, 2, 3)
    }
    all_pairs = read(ROOT / "pairs.json")
    scores = {}
    for p, (i, j, value) in zip(all_pairs, data["targets"], strict=True):
        assert p["frame"] == i and p["winner"] == j
        result = classify(value, i, reference, (p["a"]["class_id"], p["b"]["class_id"]))
        scores[f"{i}_{j}_{p['secondary']}"] = result
    # Unblind only after computing all proposed decisions.
    counts = Counter()
    inspection = []
    for p, r in zip(
        read(ROOT / "sample.json"), read(ROOT / "diagnosis.json")["rows"], strict=True
    ):
        assert p["frame"] == r["frame"]
        value = scores[f"{p['frame']}_{p['winner']}_{p['secondary']}"]
        top = p["a"]["class_id"]
        truth = r["reviewed_class"]
        counts["unknown"] += value is None
        counts["correct_explicit"] += value == truth
        counts["top_correct"] += top == truth
        counts["fallback_correct"] += (value or top) == truth
        inspection.append([r["frame"], truth, top, value])
    report = {
        "references": {k: len(v) for k, v in reference.items()},
        "sample": counts,
        "review": inspection,
        "seconds": time.perf_counter() - start,
        "decisions": scores,
    }
    (ROOT / "appearance_keyed.json").write_text(json.dumps(report))
    print(report["references"], counts, report["seconds"])


if __name__ == "__main__":
    main()
