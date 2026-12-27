"""Frozen nine-target high-detail HRNet ablation; exclusive GPU lease required."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

from experiments import wasb_trial


def read(path):
    return json.loads(path.read_bytes())


def peaks(h, scale, kernel):
    ys, xs = np.where(
        (h == cv2.dilate(h, np.ones((kernel, kernel), np.uint8))) & (h >= 0.05)
    )
    return sorted(
        [
            [float(h[y, x]), float(x * scale), float(y * scale)]
            for y, x in zip(ys, xs, strict=True)
        ],
        reverse=True,
    )[:8]


def run(root, output):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    free, total = torch.cuda.mem_get_info()
    if free < 2_000_000_000:
        raise RuntimeError("Less than2GB free GPU memory: abort")
    torch.cuda.set_per_process_memory_fraction(min(1.0, 2_000_000_000 / total))
    output.mkdir(parents=True, exist_ok=False)
    began = time.perf_counter()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    wasb_trial.ROOT = root / "exports"
    torch.cuda.reset_peak_memory_stats()
    model = wasb_trial.load()
    process = psutil.Process()
    rss = process.memory_info().rss
    predictions = []
    for clip, folder, targets in [
        ("free_kick", "role_multiclip_v1/project2", [4, 8, 12]),
        ("kickoff", "integrated_broadcast_full_v1", [2, 4, 6, 8, 10, 12]),
    ]:
        source = root / "exports" / folder
        summary = read(source / "summary.json")
        video = Path(summary["source_video"])
        if not video.is_absolute():
            video = root / video
        cap = cv2.VideoCapture(str(video))
        images = {}
        hashes = {}
        raws = {}
        for i in range(14):
            ok, image = cap.read()
            assert ok and image.shape[:2] == (1080, 1920)
            raw = read(
                source
                / ("predictions" if clip == "free_kick" else "person_predictions")
                / f"{i:06}.json"
            )
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            assert digest == raw["image_sha256"]
            images[i] = image
            hashes[i] = digest
            raws[i] = raw
        cap.release()
        for target in targets:
            if time.perf_counter() - began > 120:
                raise RuntimeError("Time budget exceeded")
            small = [
                cv2.cvtColor(
                    cv2.warpAffine(
                        images[i],
                        np.float32([[1 / 1.875, 0, 0], [0, 1 / 1.875, 0]]),
                        (1024, 576),
                    ),
                    cv2.COLOR_BGR2RGB,
                )
                for i in range(target - 1, target + 2)
            ]
            tensor = torch.from_numpy(np.stack(small)).cuda().float() / 255
            tensor = (
                (
                    (tensor - tensor.new_tensor([0.485, 0.456, 0.406]))
                    / tensor.new_tensor([0.229, 0.224, 0.225])
                )
                .permute(0, 3, 1, 2)
                .reshape(1, 9, 576, 1024)
            )
            with torch.inference_mode():
                logits = model(tensor)[0]
                assert (
                    tuple(logits.shape) == (1, 3, 576, 1024)
                    and torch.isfinite(logits).all()
                )
                maps = logits[0].sigmoid().cpu().numpy()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            if peak >= 2_000_000_000:
                raise RuntimeError("Torch2GB limit exceeded; stop after smoke")
            np.savez_compressed(
                output / f"{clip}_{target:02}.npz",
                heatmaps=maps,
                source_hashes=[hashes[i] for i in range(target - 1, target + 2)],
            )
            baselinepath = (
                root
                / "exports/technical_ball_wasb_context_v1"
                / f"{clip}_{target - 1:02}.npz"
            )
            with np.load(baselinepath, allow_pickle=False) as baseline:
                assert str(baseline["source_hashes"][1]) == hashes[target]
                control = peaks(baseline["heatmaps"][1], 3.75, 7)
            row = {
                "clip": clip,
                "frame": target,
                "source_sha256": hashes[target],
                "baseline": control,
                "highdetail": peaks(maps[1], 1.875, 13),
                "original_role": [
                    p for p in raws[target]["predictions"] if p["class_id"] == 0
                ],
                "baseline_npz_sha256": hashlib.sha256(
                    baselinepath.read_bytes()
                ).hexdigest(),
                "highdetail_npz_sha256": hashlib.sha256(
                    (output / f"{clip}_{target:02}.npz").read_bytes()
                ).hexdigest(),
            }
            predictions.append(row)
            rss = max(rss, process.memory_info().rss)
            if len(predictions) == 1:
                print(f"Smoke passed; Torch allocated peak{peak}B", flush=True)
    frozen = output / "predictions_frozen.json"
    frozen.write_text(
        json.dumps(
            {
                "pins": wasb_trial.PINS,
                "input_wh": [1024, 576],
                "kernel": 13,
                "native_suppression_halfwidth": 11.25,
                "predictions": predictions,
            },
            indent=2,
        )
    )
    points = {
        (r["clip"], r["frame"]): r["point"]
        for r in read(root / "exports/stationary_background_v1/report.json")
    }
    results = []
    for r in predictions:
        point = np.asarray(points[r["clip"], r["frame"]])
        methods = {}
        for name in ("baseline", "highdetail"):
            errors = [float(np.linalg.norm(np.asarray(p[1:]) - point)) for p in r[name]]
            methods[name] = {
                "hit": min(errors, default=float("inf")) <= 20,
                "candidates": len(errors),
                "nearest_error_px": min(errors) if errors else None,
            }
        rolecenters = [
            [(p["xyxy"][0] + p["xyxy"][2]) / 2, (p["xyxy"][1] + p["xyxy"][3]) / 2]
            for p in r["original_role"]
        ]
        methods["role"] = {
            "hit": any(
                np.linalg.norm(np.asarray(p) - point) <= 20 for p in rolecenters
            ),
            "candidates": len(rolecenters),
        }
        with np.load(
            output / f"{r['clip']}_{r['frame']:02}.npz", allow_pickle=False
        ) as data:
            h = data["heatmaps"][1]
            yy, xx = np.mgrid[: h.shape[0], : h.shape[1]]
            near = np.hypot(xx * 1.875 - point[0], yy * 1.875 - point[1]) <= 20
            response = float(h[near].max())
        results.append(
            {
                "clip": r["clip"],
                "frame": r["frame"],
                "metrics": methods,
                "highdetail_neighbourhood_max": response,
            }
        )
    report = {
        "samples": len(results),
        "forward_calls": 9,
        "seconds": time.perf_counter() - began,
        "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
        "sampled_peak_process_rss_bytes": rss,
        "initial_free_gpu_bytes": free,
        "allocator_cap_bytes": 2_000_000_000,
        "predictions_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
        "summary": {
            name: {
                "hits": sum(r["metrics"][name]["hit"] for r in results),
                "candidates": sum(r["metrics"][name]["candidates"] for r in results),
            }
            for name in ("baseline", "highdetail", "role")
        },
        "results": results,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "results"}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(args.root, args.output)
