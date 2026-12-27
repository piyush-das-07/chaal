"""Posthoc development failure decomposition of frozen WASB maps, no tuning."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from experiments.wasb_trial import peaks as capped_peaks
from src.detection.ball_context_candidates import context_candidates


def read(path):
    return json.loads(path.read_bytes())


def map_diagnostic(h, point, scale=3.75, kernel=7):
    ys, xs = np.where(
        (h == cv2.dilate(h, np.ones((kernel, kernel), np.uint8))) & (h >= 0.05)
    )
    peaks = sorted(
        [
            [float(h[y, x]), float(x * scale), float(y * scale)]
            for y, x in zip(ys, xs, strict=True)
        ],
        reverse=True,
    )
    distances = [float(np.linalg.norm(np.array(p[1:]) - point)) for p in peaks]
    matching = [i + 1 for i, d in enumerate(distances) if d <= 20]
    yy, xx = np.mgrid[: h.shape[0], : h.shape[1]]
    near = np.hypot(xx * scale - point[0], yy * scale - point[1]) <= 20
    response = float(h[near].max())
    category = (
        "matching_peak_before_cap"
        if matching
        else "below_floor_neighbourhood"
        if response < 0.05
        else "above_floor_but_no_matching_local_maximum"
    )
    return {
        "above_floor_maxima": len(peaks),
        "neighbourhood_max": response,
        "nearest_above_floor_peak_px": min(distances) if distances else None,
        "matching_peak_best_rank": min(matching) if matching else None,
        "matching_peak_survives_top8": any(i <= 8 for i in matching),
        "category": category,
    }


def diagnose(root, output):
    output.mkdir(parents=True, exist_ok=False)
    source = root / "exports/technical_ball_wasb_context_v1"
    frozen = source / "predictions_frozen.json"
    records = read(frozen)["predictions"]
    expected_sha = read(source / "report.json")["predictions_sha256"]
    if hashlib.sha256(frozen.read_bytes()).hexdigest() != expected_sha:
        raise ValueError("Frozen prediction checksum differs from original run")
    windows = {}
    digests = {}
    for clip in sorted({r["clip"] for r in records}):
        windows[clip] = {}
        for start in range(20):
            path = source / f"{clip}_{start:02}.npz"
            digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as data:
                windows[clip][start] = [capped_peaks(h) for h in data["heatmaps"]]
    for record in records:
        reconstructed = context_candidates(windows[record["clip"]], record["frame"])
        if reconstructed != record["methods"]:
            raise ValueError("Saved heatmaps do not reproduce frozen predictions")

    points = {
        (r["clip"], r["frame"]): r["point"]
        for r in read(root / "exports/stationary_background_v1/report.json")
    }
    rows = []
    for record in records:
        key = record["clip"], record["frame"]
        if key not in points:
            continue
        target = record["frame"]
        point = np.array(points[key])
        maps = []
        for start in (target - 2, target - 1, target):
            with np.load(
                source / f"{record['clip']}_{start:02}.npz", allow_pickle=False
            ) as cache:
                h = cache["heatmaps"][target - start]
                assert (
                    str(cache["source_hashes"][target - start])
                    == record["source_sha256"]
                )
            maps.append(
                {
                    "window_start": start,
                    "output_channel": target - start,
                    **map_diagnostic(h, point),
                }
            )
        folder = (
            "role_multiclip_v1/project2/predictions"
            if record["clip"] == "free_kick"
            else "integrated_broadcast_full_v1/person_predictions"
        )
        raw = read(root / "exports" / folder / f"{target:06}.json")
        assert raw["image_sha256"] == record["source_sha256"]
        role = [p for p in raw["predictions"] if p["class_id"] == 0]
        role_errors = [
            float(
                np.linalg.norm(
                    np.array(
                        [
                            (p["xyxy"][0] + p["xyxy"][2]) / 2,
                            (p["xyxy"][1] + p["xyxy"][3]) / 2,
                        ]
                    )
                    - point
                )
            )
            for p in role
        ]
        rows.append(
            {
                "clip": record["clip"],
                "frame": target,
                "role_candidates": len(role),
                "role_hit": min(role_errors, default=float("inf")) <= 20,
                "maps": maps,
            }
        )
    result = {
        "samples": len(rows),
        "reproduced_target_predictions": len(records),
        "npz_posthoc_sha256": digests,
        "checksum_scope": "NPZ digests recorded during posthoc audit, not before references; all frozen method lists reconstructed exactly",
        "role_hits": sum(r["role_hit"] for r in rows),
        "role_candidates": sum(r["role_candidates"] for r in rows),
        "map_categories": dict(Counter(m["category"] for r in rows for m in r["maps"])),
        "targets_with_matching_uncapped_peak": sum(
            any(m["matching_peak_best_rank"] is not None for m in r["maps"])
            for r in rows
        ),
        "frozen_predictions_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
        "scope": "Posthoc approximate development restart readings; distinct from old independent9labels. No floor/kernel/budget changes.",
        "rows": rows,
    }
    (output / "report.json").write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k != "rows"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    diagnose(a.root, a.output)
