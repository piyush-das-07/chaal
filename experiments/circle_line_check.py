"""Independent photometric circle-line consistency, not point-position accuracy."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def circle_radial_errors(pixels, matrix, radius=9.15):
    """Compare raw-paint points to the known circle without assuming their angles."""
    points = np.asarray(pixels, dtype=float).reshape(-1, 2)
    mapped = cv2.perspectiveTransform(points[None], np.asarray(matrix, dtype=float))[0]
    return np.abs(np.linalg.norm(mapped, axis=1) - radius)


def evaluate(run_dir, regions, schedules, output):
    """Regions are manually read from raw imagery, not projected calibration lines."""
    output.mkdir(parents=True, exist_ok=False)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    frames = {frame["frame"]: frame for frame in
              json.loads((run_dir / "observations.json").read_text(encoding="utf-8"))["frames"]}
    policies = {name: {row["source_frame"]: row for row in
                      json.loads((schedules / f"{name}_frames.json").read_text(encoding="utf-8"))}
                for name in ("fixed", "adaptive", "event")}
    config = json.loads(regions.read_text(encoding="utf-8"))
    report = {"status": "Independent raw-paint diagnostic; not full-field positional accuracy",
              "provenance": config, "limitations": [
                  "Assistant-reviewed approximate ROIs, not blinded external labels.",
                  "Automatic white-paint extraction can include noise and miss faded paint.",
                  "Radial line error does not equal player position error or establish global orientation.",
                  "Pitch dimensions and circle identity/radius assumptions remain prerequisites."],
              "frames": {}}
    capture = cv2.VideoCapture(summary["source_video"])
    try:
        for item in config["frames"]:
            index, roi = item["frame"], item["roi_native_xyxy"]
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"Cannot read frame {index}.")
            # Neutral bright paint against coloured turf; no model projections enter this mask.
            image_int = image.astype(np.int16)
            neutral = (image_int.max(axis=2) - image_int.min(axis=2) < 65)
            mask = (neutral & (image_int.min(axis=2) > 140)).astype(np.uint8)
            region = np.zeros(mask.shape, np.uint8)
            x1, y1, x2, y2 = roi
            region[y1:y2, x1:x2] = 1
            half = item["halfway_native_x"]
            region[:, max(0, half-15):half+16] = 0
            for row in frames[index]["players"]:
                if row.get("bbox_x1") is not None:
                    a, b, c, d = [int(row["bbox_"+key]) for key in ("x1", "y1", "x2", "y2")]
                    region[max(0,b-3):d+4, max(0,a-3):c+4] = 0
            mask &= region
            count, components, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            keep = [key for key in range(1, count) if stats[key, cv2.CC_STAT_AREA] >= 20]
            mask = np.isin(components, keep)
            y, x = np.nonzero(mask)
            pixels = np.column_stack((x, y)).astype(float)
            if len(pixels) < 50:
                raise ValueError(f"Insufficient paint at {index}; inspect ROI/thresholds independently.")
            overlay = image.copy()
            overlay[mask] = (255, 255, 0)
            cv2.rectangle(overlay, (x1,y1), (x2,y2), (0,255,255), 2)
            cv2.imwrite(str(output / f"paint_mask_{index}.jpg"), overlay)
            result = {"paint_pixels": len(pixels), "connected_components": len(keep), "policies": {}}
            for policy, results in policies.items():
                row = results[index]
                if not row["reliable"]:
                    result["policies"][policy] = {"status": "withheld"}
                    continue
                errors = circle_radial_errors(pixels, row["image_to_pitch"])
                result["policies"][policy] = {"mean_radial_metres": float(errors.mean()),
                    "median_radial_metres": float(np.median(errors)),
                    "p90_radial_metres": float(np.quantile(errors, .9))}
            report["frames"][str(index)] = result
            print(index, json.dumps(result), flush=True)
    finally:
        capture.release()
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run_dir", "regions", "schedules", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    evaluate(args.run_dir, args.regions, args.schedules, args.output)
