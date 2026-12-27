"""Paired BoT-SORT experiment using identical saved pre-tracker predictions."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import psutil
import torch
import yaml
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT

from experiments.broadcast_evidence import SOURCE
from experiments.evaluate_player_identity import score
from experiments.score_crossings import EVENTS, PARTIAL, POINTS, match
from src.tracking.role_conflicts import resolve_role_conflicts

DEST = Path("exports/role_conflicts_v1")
METHODS = ("original", "demote", "suppress")
WEIGHT = "a35ca40ea9e728288b86b37f728afbe601dfd7ec58f30d4661900c2d9b308932"


def read(path):
    return json.loads(path.read_bytes())


def row(i, box):
    return {
        "track_id": i,
        **dict(zip(("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"), box, strict=True)),
    }


def partial(frames):
    results = {}
    for gate in (8, 12, 16):
        counts = Counter()
        history = {}
        for i, pts in POINTS.items():
            if i not in frames:
                continue
            event, _, x, y = next(e for e in EVENTS if e[0] <= i < e[1])
            items = frames[i]
            current, near = match(
                [(x + u, y + v) for u, v in pts], [r[2:] for r in items], gate
            )
            found = sum(j is not None for j in current)
            counts["partial" if i in PARTIAL else "clear"] += found
            counts["nearby_extras"] += near - found
            for tag, j in enumerate(current):
                if j is None:
                    continue
                key = event, tag
                identity = items[j][0]
                counts["sampled_switches"] += (
                    key in history and history[key] != identity
                )
                history[key] = identity
        results[gate] = counts
    return results


def run(name, source, n, labels=None, smoke=False):
    settings = yaml.safe_load(Path("experiments/botsort_custom.yaml").read_text())
    # Native feature tensors were not cached. Keep the same association control in all arms.
    settings.update(with_reid=False, gmc_method="none", model="auto")
    target = DEST / name
    if not smoke:
        target.mkdir(parents=True, exist_ok=True)
        if (target / "report.json").exists():
            print(name, "previous report preserved")
            return
    inputs = []
    for i in range(n):
        data = read(source / f"{i:06}.json")
        if data["weights_sha256"] != WEIGHT or data["frame"] != i:
            raise ValueError((source, i))
        inputs.append(data["predictions"])
    report = {}
    for method in METHODS:
        tracker = BOTSORT(SimpleNamespace(**settings))
        start = time.perf_counter()
        ids = Counter()
        count = 0
        paired = 0
        flagged = []
        observations = {}
        lookup = []
        records = []
        for i, predictions in enumerate(inputs):
            values, indices, conflicts = resolve_role_conflicts(predictions, method)
            result = tracker.update(Boxes(values, orig_shape=(1080, 1920)), None)
            tracked = []
            active = set()
            for t in result:
                pid = int(t[4])
                k = int(indices[int(t[-1])])
                active.add(k)
                ids[pid] += 1
                tracked.append([pid, k, *t[:4].tolist()])
            if method == "original":
                _, _, conflicts = resolve_role_conflicts(predictions, "suppress")
            for p in conflicts:
                a, b = p["winner"], p["secondary"]
                paired += a in active and b in active
                if method == "original":
                    flagged.append(
                        {
                            "frame": i,
                            **p,
                            "both_tracked": a in active and b in active,
                            "a": predictions[a],
                            "b": predictions[b],
                        }
                    )
            count += len(conflicts)
            if i in POINTS:
                observations[i] = tracked
            if labels:
                lookup.append(
                    {"frame": i, "players": [row(r[0], r[2:]) for r in tracked]}
                )
            if not smoke:
                records.append(json.dumps(tracked, separators=(",", ":")))
        result = {
            "observations": sum(ids.values()),
            "local_ids": len(ids),
            "short_ids_under_10": sum(v < 10 for v in ids.values()),
            "cross_role_pairs": count,
            "both_tracked": paired,
            "seconds": time.perf_counter() - start,
        }
        if labels:
            result["review"] = score(labels, lookup, 40)["counts"]
        if observations:
            result["crossings"] = partial(observations)
        report[method] = result
        print(
            name,
            method,
            result.get("review") or result.get("crossings", {}).get(12),
            len(ids),
            paired,
            flush=True,
        )
        if not smoke:
            (target / f"{method}.jsonl").write_text("\n".join(records) + "\n")
            if flagged:
                (target / "pairs.json").write_text(json.dumps(flagged))
    if not smoke:
        (target / "report.json").write_text(
            json.dumps(
                {
                    "frames": n,
                    "source": str(source),
                    "settings": settings,
                    "methods": report,
                    "end_rss": psutil.Process().memory_info().rss,
                },
                indent=2,
            )
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.probe:
        run("probe", SOURCE / "person_predictions", 90, smoke=True)
        return
    run(
        "project5",
        Path("exports/project5_roles_hybrid_v1/predictions"),
        21,
        read(Path("exports/player_identity_evaluation_v1/annotations_received.json"))[
            "frames"
        ],
    )
    run(
        "crossing",
        Path("exports/role_multiclip_v1/psg_inter/predictions"),
        169,
        read(Path("exports/crossing_review_v2/crossing_identity_annotations.json"))[
            "frames"
        ],
    )
    run("broadcast", SOURCE / "person_predictions", 8932)


if __name__ == "__main__":
    main()
