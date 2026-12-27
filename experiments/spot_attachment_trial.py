"""Development candidate audit. Landmark attachment is a review hypothesis."""

import json
from math import dist, exp
from pathlib import Path

import cv2
import numpy as np

from experiments.recovery_trial import CLIPS, ground_map
from experiments.score_match_ball_trial import evaluate
from src.tracking.offline_heatmap import solve


def project(matrix, point):
    value = matrix @ [*point, 1]
    return value[:2] / value[2] if abs(value[2]) > 1e-9 else None


def risk(matrix, box, uncertainty_metres=0.5):
    """Use the local projection Jacobian to normalize distance in each direction."""
    if matrix is None:
        return 0, None
    inverse = np.linalg.inv(matrix)
    center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    best = (0, None)
    for spot in ((-41.5, 0), (0, 0), (41.5, 0)):
        pixel = project(inverse, spot)
        if pixel is None:
            continue
        jac = np.column_stack(
            [
                (project(inverse, (spot[0] + 0.05, spot[1])) - pixel) / 0.05,
                (project(inverse, (spot[0], spot[1] + 0.05)) - pixel) / 0.05,
            ]
        )
        # Image footprint and unknown absolute calibration error both widen the ellipse.
        footprint = np.diag(
            [max(1, (box[2] - box[0]) / 2) ** 2, max(1, (box[3] - box[1]) / 2) ** 2]
        )
        covariance = jac @ jac.T * uncertainty_metres**2 + footprint
        delta = center - pixel
        proximity = exp(-0.5 * float(delta @ np.linalg.solve(covariance, delta)))
        if proximity > best[0]:
            best = (
                proximity,
                {
                    "spot_metres": spot,
                    "projected_pixels": pixel.tolist(),
                    "ground_metres": project(matrix, center).tolist(),
                },
            )
    return best


def main():
    root = Path("exports")
    dest = root / "spot_attachment_trial_v1"
    dest.mkdir(exist_ok=True)
    reviewed = json.loads(
        (root / "match_ball_frames_v1/ball_annotations.json").read_bytes()
    )["items"]
    all_rows = []
    report = {}
    diagnostics = []
    for clip, group in CLIPS.items():
        frames = json.loads(
            (
                root / "active_ball_integrated_v1" / clip / "observations.json"
            ).read_bytes()
        )["frames"]
        matrices = [ground_map(f) for f in frames]
        layers = []
        records = []
        for i, f in enumerate(frames):
            layer = []
            rows = []
            for r in f["active_ball_diagnostics"]["candidates"]:
                candidate = r["candidate"]
                box = candidate["xyxy"]
                center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                if any(dist(center, p[1:]) < 12 for p in layer):
                    continue
                proximity, detail = risk(matrices[i], box)
                layer.append([candidate["confidence"], *center])
                rows.append(
                    {
                        "frame": i,
                        "xyxy": box,
                        "source": candidate["detector_source"],
                        "score": candidate["confidence"],
                        "proximity": proximity,
                        "detail": detail,
                    }
                )
            layers.append(layer)
            records.append(rows)
        adjusted = []
        for i, rows in enumerate(records):
            layer = []
            for j, row in enumerate(rows):
                p = layers[i][j]
                attachment = []
                movement = []
                if row["detail"]:
                    world = row["detail"]["ground_metres"]
                    for t in (i - 3, i + 3):
                        if not 0 <= t < len(records) or any(
                            f.get("shot_boundary_suspected")
                            for f in frames[min(i, t) + 1 : max(i, t) + 1]
                        ):
                            continue
                        neighbours = [
                            q
                            for q in records[t]
                            if q["detail"]
                            and dist(q["detail"]["ground_metres"], world) < 2
                        ]
                        if neighbours:
                            nearest = min(
                                neighbours,
                                key=lambda q: dist(q["detail"]["ground_metres"], world),
                            )
                            displacement = dist(
                                nearest["detail"]["ground_metres"], world
                            )
                            attachment.append(exp(-(displacement**2) / (2 * 0.2**2)))
                            movement.append(displacement)
                # Moderate cap reflects unavailable independent calibration covariance.
                penalty = 0.3 * row["proximity"] * min(attachment, default=0)
                row.update(
                    attachment=min(attachment, default=0),
                    ground_displacements=movement,
                    penalty=penalty,
                )
                layer.append([p[0] - penalty, *p[1:]])
                if row["proximity"] > 0.5:
                    diagnostics.append({"clip": clip, **row})
            adjusted.append(layer)
        cuts = {i for i, f in enumerate(frames) if f.get("shot_boundary_suspected")}
        original = solve(layers, cuts)
        changed = solve(adjusted, cuts)
        stats = {
            "frames": len(frames),
            "geometry_frames": sum(m is not None for m in matrices),
            "near_spot_frames": sum(
                any(r["proximity"] > 0.5 for r in rows) for rows in records
            ),
        }
        for name, selected in (("offline_raw", original), ("offline_spot", changed)):
            stats[name + "_near_spot"] = sum(
                j is not None and records[i][j]["proximity"] > 0.5
                for i, j in enumerate(selected)
            )
        for field in ("baseline_ball", "ball"):
            stats[field + "_near_spot"] = sum(
                bool(f.get(field)) and risk(m, f[field]["xyxy"])[0] > 0.5
                for f, m in zip(frames, matrices, strict=True)
            )
        report[clip] = stats
        for r in reviewed:
            if r["match"] != group:
                continue
            i = r["frame"]
            all_rows.append(
                {
                    **r,
                    "candidates": {
                        name: {"peaks": [] if ids[i] is None else [layers[i][ids[i]]]}
                        for name, ids in (
                            ("offline_raw", original),
                            ("offline_spot", changed),
                        )
                    },
                }
            )
        (dest / f"{clip}_records.json").write_text(json.dumps(records))
    (dest / "report.json").write_text(
        json.dumps(
            {
                "counts": report,
                "reviewed_scores": evaluate(all_rows, all_rows),
                "diagnostics": diagnostics,
            },
            indent=2,
        )
    )
    print(report)
    print(evaluate(all_rows, all_rows))
    # Representative hard-negative review hypotheses, never automatic class labels.
    crops = []
    for clip in CLIPS:
        chosen = sorted(
            [r for r in diagnostics if r["clip"] == clip], key=lambda r: -r["penalty"]
        )
        used = []
        cap = cv2.VideoCapture(
            f"src/video/validation/{'psginterclip1.mp4' if clip == 'psg_inter' else 'Video Project ' + clip[-1] + '.mp4'}"
        )
        for row in chosen:
            if any(abs(row["frame"] - i) < 30 for i in used):
                continue
            used.append(row["frame"])
            cap.set(1, row["frame"])
            ok, img = cap.read()
            if not ok:
                raise OSError(clip)
            a, b, c, d = map(round, row["xyxy"])
            x = (a + c) // 2
            y = (b + d) // 2
            patch = img[max(0, y - 45) : y + 46, max(0, x - 45) : x + 46]
            thumb = cv2.resize(patch, (180, 180))
            cv2.putText(
                thumb, f"{clip} {row['frame']}", (2, 175), 0, 0.45, (0, 0, 255), 1
            )
            crops.append(thumb)
            if len(used) == 4:
                break
        cap.release()
    if crops:
        cv2.imwrite(str(dest / "review_crops.jpg"), np.hstack(crops))


if __name__ == "__main__":
    main()
