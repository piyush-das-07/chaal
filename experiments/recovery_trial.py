"""Development-only recovery with two-sided measurement support and shot resets."""

import json
from math import dist
from pathlib import Path

import cv2
import numpy as np

from experiments.score_match_ball_trial import evaluate

ROOT = Path("exports")
CLIPS = {
    "psg_inter": "psg_inter",
    "project3": "lazio_roma",
    "project2": "manchester_city_chelsea",
}


def measurements(frame):
    unique = []
    for row in frame["active_ball_diagnostics"]["candidates"]:
        box = row["candidate"]["xyxy"]
        center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        if any(dist(center, r[1:]) < 12 for r in unique):
            continue
        unique.append([row["score"], *center])
    return unique


def ground_map(frame):
    pairs = [
        p
        for p in frame["players"]
        if p.get("calibration_reliable")
        and all(
            p.get(k) is not None for k in ("foot_x", "foot_y", "pitch_x", "pitch_y")
        )
    ]
    if len(pairs) < 5:
        return None
    img = np.float64([[p["foot_x"], p["foot_y"]] for p in pairs])
    world = np.float64([[p["pitch_x"], p["pitch_y"]] for p in pairs])
    matrix, _ = cv2.findHomography(img, world, 0)
    if matrix is None or np.linalg.cond(matrix) > 1e9:
        return None
    residual = cv2.perspectiveTransform(img[:, None, :], matrix)[:, 0] - world
    return matrix if np.max(np.linalg.norm(residual, axis=1)) < 0.02 else None


def select(frames, compensate):
    layers = [measurements(f) for f in frames]
    maps = [ground_map(f) if compensate else None for f in frames]
    results = []
    for i, layer in enumerate(layers):
        choices = []
        for score, x, y in layer:
            support = []
            for j in (i - 1, i + 1):
                if not 0 <= j < len(layers) or frames[max(i, j)].get(
                    "shot_boundary_suspected"
                ):
                    continue
                center = (x, y)
                if maps[i] is not None and maps[j] is not None:
                    q = np.linalg.solve(maps[j], maps[i] @ [x, y, 1])
                    if abs(q[2]) > 1e-8 and dist(q[:2] / q[2], center) < 100:
                        center = q[:2] / q[2]
                support.append(
                    max(
                        (
                            p * (1 - min(1, dist(center, (a, b)) / 50))
                            for p, a, b in layers[j]
                        ),
                        default=0,
                    )
                )
            # Local evidence permits fresh initialization after any expired track.
            if score >= 0.35 and max(support, default=0) >= 0.2:
                choices.append([score + 0.35 * sum(support), x, y])
        choices.sort(reverse=True)
        results.append(
            choices[:1]
            if len(choices) == 1 or (choices and choices[0][0] - choices[1][0] >= 0.1)
            else []
        )
    return results


def main():
    dest = ROOT / "recovery_trial_v1"
    dest.mkdir(exist_ok=True)
    reviews = json.loads(
        (ROOT / "match_ball_frames_v1/ball_annotations.json").read_bytes()
    )["items"]
    rows = []
    for clip, group in CLIPS.items():
        frames = json.loads(
            (
                ROOT / "active_ball_integrated_v1" / clip / "observations.json"
            ).read_bytes()
        )["frames"]
        paths = {
            name: select(frames, enabled)
            for name, enabled in (("image", False), ("compensated", True))
        }
        (dest / f"{clip}.json").write_text(json.dumps(paths))
        for r in reviews:
            if r["match"] == group:
                rows.append(
                    {
                        **r,
                        "candidates": {
                            name: {"peaks": path[r["frame"]]}
                            for name, path in paths.items()
                        },
                    }
                )
    scores = evaluate(rows, rows)
    (dest / "scores.json").write_text(json.dumps(scores, indent=2))
    print(scores)


if __name__ == "__main__":
    main()
