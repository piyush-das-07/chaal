"""Small, event-triggered detector controls on three broadcast crossings only."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from experiments.broadcast_evidence import SOURCE

OUT = Path("exports/crossing_probe_v1")
# Native crop corners and frame ranges for human review only. Inference sees full frames.
EVENTS = [(2490, 2540, 1000, 232), (3184, 3234, 1260, 307), (3560, 3610, 1050, 650)]
SETTINGS = {
    "loose": ("football_roles_yolov8x.pt", 640, 0.8),
    "detail": ("football_roles_yolov8x.pt", 960, 0.5),
    "instance": ("yolo11n-seg.pt", 960, 0.5),
}


def images(n):
    cap = cv2.VideoCapture(
        str(json.loads((SOURCE / "summary.json").read_bytes())["source_video"])
    )
    try:
        for a, b, x, y in EVENTS:
            if not cap.set(1, a):
                raise OSError(a)
            for i in range(a, min(b, a + n)):
                ok, image = cap.read()
                saved = json.loads(
                    (SOURCE / "person_predictions" / f"{i:06}.json").read_bytes()
                )
                if (
                    not ok
                    or saved["image_sha256"]
                    != hashlib.sha256(image.tobytes()).hexdigest()
                ):
                    raise OSError(i)
                yield i, image, saved, x, y
    finally:
        cap.release()


def strips():
    sheets = {}
    for i, im, _, x, y in images(50):
        first = next(a for a, b, _, _ in EVENTS if a <= i < b)
        if (i - first) % 4 != 0 and i != first + 49:
            continue
        crop = cv2.resize(
            im[y : y + 120, x : x + 200], (400, 240), interpolation=cv2.INTER_CUBIC
        )
        for xx in range(0, 400, 40):
            cv2.putText(
                crop, str(xx // 2), (xx, 237), 0, 0.38, (255, 255, 255), 1, cv2.LINE_AA
            )
            cv2.line(crop, (xx, 220), (xx, 225), (255, 255, 255))
        for yy in range(40, 220, 40):
            cv2.putText(
                crop, str(yy // 2), (0, yy), 0, 0.36, (255, 255, 255), 1, cv2.LINE_AA
            )
        cv2.putText(crop, str(i), (0, 16), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        sheets.setdefault(first, []).append(crop)
    for k, v in sheets.items():
        cv2.imwrite(
            str(OUT / f"event_{k}.png"),
            np.vstack([np.hstack(v[i : i + 2]) for i in range(0, len(v), 2)]),
        )


def infer(n):
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable, preserve bounded experiment.")
    for key, (file, size, iou) in SETTINGS.items():
        weights = Path("models") / file
        if not weights.is_file():
            raise FileNotFoundError(weights)
        with weights.open("rb") as fp:
            sha = hashlib.file_digest(fp, "sha256").hexdigest()
        torch.cuda.reset_peak_memory_stats()
        model = YOLO(str(weights))
        times = []
        for i, image, saved, _, _ in images(n):
            p = OUT / f"{key}_{i}.json"
            if key != "instance" and sha != saved["weights_sha256"]:
                raise ValueError("Weights changed")
            header = {
                "frame": i,
                "source": saved["image_sha256"],
                "weights": sha,
                "model": file,
                "size": size,
                "iou": iou,
                "confidence": 0.1,
            }
            if p.exists():
                data = json.loads(p.read_bytes())
                if any(data[k] != v for k, v in header.items()):
                    raise ValueError(p)
                continue
            start = time.perf_counter()
            result = model.predict(
                image,
                device=0,
                conf=0.1,
                imgsz=size,
                iou=iou,
                verbose=False,
                classes=[0] if key == "instance" else None,
            )[0]
            boxes = result.boxes.data.cpu().tolist()
            masks = (
                [np.rint(v).astype(int).tolist() for v in result.masks.xy]
                if result.masks
                else []
            )
            times.append(time.perf_counter() - start)
            with p.open("x") as file_out:
                json.dump(
                    dict(
                        **header,
                        boxes=boxes,
                        masks=masks,
                        seconds=times[-1],
                        torch_peak=torch.cuda.max_memory_allocated(),
                    ),
                    file_out,
                )
        print(
            key,
            len(times),
            round(sum(times), 3),
            torch.cuda.max_memory_allocated(),
            flush=True,
        )
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["strips", "probe", "run"])
    args = parser.parse_args()
    if args.mode == "strips":
        strips()
    else:
        infer(1 if args.mode == "probe" else 50)
