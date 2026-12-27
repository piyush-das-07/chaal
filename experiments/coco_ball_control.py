"""Frozen nine-frame general-purpose COCO ball control; no downloads or fitting."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
import ultralytics
from ultralytics import YOLO


def read(path):
    return json.loads(path.read_bytes())


def resolve_ball_class(names):
    entries = names.items() if isinstance(names, dict) else enumerate(names)
    matches = [int(i) for i, n in entries if str(n).strip().lower() == "sports ball"]
    if len(matches) != 1:
        raise ValueError("Expected exactly one sports ball class")
    return matches[0]


def run(root, output):
    weights = root / "models/yolo11n.pt"
    if not weights.is_file():
        raise FileNotFoundError("Existing COCO weights absent; no download")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    free, total = torch.cuda.mem_get_info()
    if free < 2_000_000_000:
        raise RuntimeError("Insufficient freeGPUmemory")
    torch.cuda.set_per_process_memory_fraction(min(1.0, 2_000_000_000 / total))
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    began = time.perf_counter()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    model = YOLO(str(weights))
    class_id = resolve_ball_class(model.names)
    torch.cuda.reset_peak_memory_stats()
    process = psutil.Process()
    rss = process.memory_info().rss
    rows = []
    for clip, folder, targets in [
        ("free_kick", "role_multiclip_v1/project2", [4, 8, 12]),
        ("kickoff", "integrated_broadcast_full_v1", [2, 4, 6, 8, 10, 12]),
    ]:
        source = root / "exports" / folder
        video = Path(read(source / "summary.json")["source_video"])
        if not video.is_absolute():
            video = root / video
        cap = cv2.VideoCapture(str(video))
        for frame in range(13):
            ok, image = cap.read()
            assert ok
            if frame not in targets:
                continue
            if time.perf_counter() - began > 120:
                raise RuntimeError("Time limit exceeded")
            raw = read(
                source
                / ("predictions" if clip == "free_kick" else "person_predictions")
                / f"{frame:06}.json"
            )
            image_sha = hashlib.sha256(image.tobytes()).hexdigest()
            assert image_sha == raw["image_sha256"]
            result = model.predict(
                image,
                imgsz=1280,
                conf=0.05,
                iou=0.5,
                classes=[class_id],
                max_det=300,
                device=0,
                verbose=False,
            )[0]
            data = result.boxes.data.cpu().numpy()
            assert np.isfinite(data).all()
            candidates = []
            for x1, y1, x2, y2, score, identity in data:
                assert int(identity) == class_id and x2 > x1 and y2 > y1
                candidates.append(
                    {
                        "xyxy": list(map(float, [x1, y1, x2, y2])),
                        "confidence": float(score),
                        "class_id": int(identity),
                    }
                )
            peak = torch.cuda.max_memory_allocated()
            if peak >= 2_000_000_000:
                raise RuntimeError("Torch memory guard exceeded")
            rows.append(
                {
                    "clip": clip,
                    "frame": frame,
                    "image_sha256": image_sha,
                    "candidates": candidates,
                    "top8": sorted(candidates, key=lambda p: -p["confidence"])[:8],
                    "role_candidates": [
                        p for p in raw["predictions"] if p["class_id"] == 0
                    ],
                }
            )
            rss = max(rss, process.memory_info().rss)
            if len(rows) == 1:
                print(f"COCO smoke passed class{class_id},peakTorch{peak}", flush=True)
        cap.release()
    frozen = output / "predictions_frozen.json"
    frozen.write_text(
        json.dumps(
            {
                "weight_sha256": sha,
                "class_mapping": model.names,
                "ball_class_id": class_id,
                "ultralytics_version": ultralytics.__version__,
                "configuration": {
                    "imgsz": 1280,
                    "confidence": 0.05,
                    "iou": 0.5,
                    "max_det": 300,
                },
                "rows": rows,
            },
            indent=2,
        )
    )
    points = {
        (r["clip"], r["frame"]): r["point"]
        for r in read(root / "exports/stationary_background_v1/report.json")
    }
    scored = []
    for row in rows:
        point = np.asarray(points[row["clip"], row["frame"]])
        scores = {}
        for method, values in [
            ("coco_all", row["candidates"]),
            ("coco_top8", row["top8"]),
            ("role", row["role_candidates"]),
        ]:
            errors = [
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
                for p in values
            ]
            scores[method] = {
                "hit": min(errors, default=float("inf")) <= 20,
                "candidates": len(values),
                "nearest_error_px": min(errors) if errors else None,
            }
        scored.append(
            {
                "clip": row["clip"],
                "frame": row["frame"],
                "scores": scores,
                "role_union_hit": scores["role"]["hit"] or scores["coco_all"]["hit"],
            }
        )
    report = {
        "samples": len(scored),
        "source_image_predictions": len(rows),
        "automatic_warmup_forward_count": None,
        "warmup_scope": "Ultralytics internal zero-input warmup not instrumented; no repeated real frame warmup",
        "seconds": time.perf_counter() - began,
        "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
        "sampled_peak_process_rss_bytes": rss,
        "predictions_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
        "summary": {
            name: {
                "hits": sum(r["scores"][name]["hit"] for r in scored),
                "candidates": sum(r["scores"][name]["candidates"] for r in scored),
            }
            for name in ("coco_all", "coco_top8", "role")
        },
        "role_union_hits": sum(r["role_union_hit"] for r in scored),
        "results": scored,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "results"}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run(a.root, a.output)
