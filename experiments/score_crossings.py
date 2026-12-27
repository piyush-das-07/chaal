"""Exploratory manual crop readings for two-player crossing diagnostics."""

import json
from math import dist

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.broadcast_evidence import CACHE, SOURCE
from experiments.broadcast_people import OUT as REPORT
from experiments.crossing_probe import EVENTS, OUT
from src.tracking.crossing_review import local_hypothesis, reciprocal_crossings

# Approximate centre-of-body readings from unannotated event strips. Yellow, dark.
# Crops use the native origin in EVENTS. Unclear, cut-off or merged bodies are omitted.
# This is author inspection on development material, not independent ground truth.
POINTS = {
    2490: ((46, 61), (92, 74)),
    2494: ((52, 59), (90, 72)),
    2498: ((58, 57), (90, 69)),
    2502: ((62, 56), (88, 66)),
    2506: ((68, 55), (86, 64)),
    2510: ((74, 55), (87, 62)),
    2514: ((78, 54), (86, 60)),
    2522: ((91, 51), (82, 56)),
    2526: ((94, 49), (80, 54)),
    2530: ((98, 47), (78, 49)),
    2534: ((100, 47), (75, 48)),
    2538: ((101, 45), (72, 46)),
    2539: ((101, 45), (72, 46)),
    3184: ((111, 55), (91, 65)),
    3188: ((107, 55), (90, 66)),
    3192: ((101, 56), (89, 67)),
    3196: ((101, 60), (92, 67)),
    3208: ((110, 62), (118, 68)),
    3212: ((113, 64), (124, 69)),
    3216: ((115, 65), (129, 70)),
    3220: ((114, 65), (132, 70)),
    3224: ((110, 64), (131, 68)),
    3228: ((102, 64), (126, 68)),
    3232: ((96, 64), (122, 64)),
    3233: ((93, 63), (120, 64)),
    3568: ((96, 62), (165, 64)),
    3572: ((104, 67), (151, 67)),
    3576: ((108, 71), (132, 71)),
    3580: ((101, 70), (110, 81)),
    3584: ((100, 72), (88, 85)),
    3588: ((93, 74), (72, 89)),
}
PARTIAL = {2510, 2514, 2522, 3192, 3196, 3208, 3212, 3576, 3580, 3584, 3588}


def read(p):
    return json.loads(p.read_bytes())


def match(points, boxes, radius):
    centers = [((a + c) / 2, (b + d) / 2) for a, b, c, d in boxes]
    d = np.array([[dist(v, p) for v in centers] for p in points])
    # Dummy nodes cost more than all feasible distances combined.
    cost = np.column_stack((np.where(d <= radius, d, 1e5), np.full((2, 2), 4 * radius)))
    _, ids = linear_sum_assignment(cost)
    return [int(j) if j < len(centers) else None for j in ids], int(
        (d.min(axis=0) <= radius).sum()
    )


def main():
    events = reciprocal_crossings(
        read(REPORT / "kit_changes.json"), read(REPORT / "overlaps.json")
    )
    records = []
    for i, pair in POINTS.items():
        a, _b, x, y = next(e for e in EVENTS if e[0] <= i < e[1])
        points = [(x + u, y + v) for u, v in pair]
        rows = read(CACHE / "blocks" / f"{i // 300:04}.json")[i % 300]["players"]
        raw = read(SOURCE / "person_predictions" / f"{i:06}.json")
        sources = {
            "saved_tracks": [p["box"] for p in rows],
            "saved_raw": [p["xyxy"] for p in raw["predictions"] if p["class_id"] != 0],
        }
        for variant in ("loose", "detail", "instance"):
            d = read(OUT / f"{variant}_{i}.json")
            assert d["source"] == raw["image_sha256"]
            sources[variant] = [
                r[:4] for r in d["boxes"] if variant == "instance" or r[5] != 0
            ]
        for name, boxes in sources.items():
            for radius in (8, 12, 16):
                indices, near = match(points, boxes, radius)
                record = {
                    "event": a,
                    "frame": i,
                    "points": points,
                    "method": name,
                    "radius": radius,
                    "partial": i in PARTIAL,
                    "matched": sum(j is not None for j in indices),
                    "nearby": near,
                }
                if name == "saved_tracks":
                    record["ids"] = [
                        rows[j]["id"] if j is not None else None for j in indices
                    ]
                if name == "instance" and None not in indices and d["masks"]:
                    masks = []
                    for j in indices:
                        mask = np.zeros((120, 200), np.uint8)
                        polygon = np.int32(d["masks"][j])
                        if polygon.size:
                            cv2.fillPoly(
                                mask,
                                [polygon - np.int32([x, y])],
                                1,
                            )
                        masks.append(mask)
                    if all(m.any() for m in masks):
                        record["mask_ios"] = float(
                            (masks[0] & masks[1]).sum() / min(m.sum() for m in masks)
                        )
                records.append(record)
    scores = {}
    for radius in (8, 12, 16):
        for partial in (False, True):
            for method in sources:
                sample = [
                    r
                    for r in records
                    if r["method"] == method
                    and r["radius"] == radius
                    and r["partial"] == partial
                ]
                masks = [r["mask_ios"] for r in sample if "mask_ios" in r]
                scores[f"{method}_{radius}_{'partial' if partial else 'clear'}"] = {
                    "matched": sum(r["matched"] for r in sample),
                    "total": 2 * len(sample),
                    "extra_nearby": sum(r["nearby"] - r["matched"] for r in sample),
                    "masks": len(masks),
                    "mean_mask_ios": float(np.mean(masks)) if masks else None,
                }
    # Score only the two visible flanks, never impute ambiguous interior points.
    endpoints = []
    for e in events:
        sample = [
            r
            for r in records
            if r["method"] == "saved_tracks"
            and r["radius"] == 12
            and e["first"] <= r["frame"] <= e["last"]
        ]
        if len(sample) < 2:
            continue
        start, end = sample[0], sample[-1]
        if set(start["ids"]) != set(e["ids"]) or set(end["ids"]) != set(e["ids"]):
            continue
        proposal = [local_hypothesis(e, end["frame"], k) for k in end["ids"]]
        endpoints.append(
            {
                "first": start["frame"],
                "last": end["frame"],
                "before": start["ids"],
                "after": end["ids"],
                "proposed": proposal,
            }
        )
    costs = {}
    for v in ("loose", "detail", "instance"):
        data = [read(p) for p in OUT.glob(v + "_*.json")]
        assert len(data) == 150
        costs[v] = {
            "n": len(data),
            "seconds": sum(r["seconds"] for r in data),
            "torch_peak": max(r["torch_peak"] for r in data),
        }
    result = {
        "scores": scores,
        "proposals": events,
        "endpoints": endpoints,
        "costs": costs,
        "omitted_ambiguous": [2518, 3200, 3204],
    }
    (OUT / "matches.json").write_text(json.dumps(records))
    (REPORT / "crossings.json").write_text(json.dumps(result, indent=2))
    print({k: v for k, v in scores.items() if "_12_" in k}, events, endpoints, costs)


if __name__ == "__main__":
    main()
