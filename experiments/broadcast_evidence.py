"""Bounded source replay, no detector calls. Cache one independently usable block at a time."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

from experiments.recovery_trial import ground_map
from src.teams.jersey_features import JerseyFeatureExtractor

SOURCE = Path("exports/integrated_broadcast_full_v1")
CACHE = Path("exports/broadcast_evidence_v1")
STRIDE = 3
BLOCK = 300


def frames(path):
    """Incrementally parse the saved top-level frames array, independent of indentation."""
    with path.open(encoding="utf8") as stream:
        decoder = json.JSONDecoder()
        buf = stream.read(65536)
        if '"frames"' not in buf:
            raise ValueError("Missing frames array")
        buf = buf.split('"frames"', 1)[1].lstrip()
        if not buf.startswith(":"):
            raise ValueError("Unexpected header")
        buf = buf[1:].lstrip()
        if not buf.startswith("["):
            raise ValueError("Expected array")
        buf = buf[1:]
        while True:
            buf = buf.lstrip()
            if buf.startswith("]"):
                return
            if buf.startswith(","):
                buf = buf[1:].lstrip()
            try:
                obj, end = decoder.raw_decode(buf)
            except json.JSONDecodeError as error:
                chunk = stream.read(65536)
                if not chunk or len(buf) > 8_000_000:
                    raise ValueError("Invalid or truncated frame") from error
                buf += chunk
                continue
            yield obj
            buf = buf[end:]


def intersections(boxes):
    """Pairwise intersection over smaller area and IoU, self-overlap excluded."""
    xy = np.asarray(boxes, dtype=float).reshape(-1, 4)
    area = np.maximum(0, xy[:, 2:] - xy[:, :2]).prod(1)
    overlap = np.maximum(
        0,
        np.minimum(xy[:, None, 2:], xy[None, :, 2:])
        - np.maximum(xy[:, None, :2], xy[None, :, :2]),
    ).prod(2)
    np.fill_diagonal(overlap, 0)
    return (
        overlap / np.maximum(1, np.minimum(area[:, None], area)),
        overlap / np.maximum(1, area[:, None] + area - overlap),
    )


def torso(frame, box, others):
    """Sample central jersey, excluding occluder rectangles and green turf-like pixels."""
    x, y, r, b = map(int, box)
    w, h = r - x, b - y
    if w < 10 or h < 20:
        return None
    x, r = max(0, x + int(w * 0.22)), x + int(w * 0.78)
    y, b = max(0, y + int(h * 0.18)), y + int(h * 0.50)
    roi = frame[y:b, x:r]
    if not roi.size:
        return None
    visible = np.ones(roi.shape[:2], np.uint8)
    for a, c, d, e in others:
        visible[max(0, c - y) : max(0, e - y), max(0, a - x) : max(0, d - x)] = 0
    # Experimental green-field prior. Green kits require a separate control.
    hue, sat, val = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV))
    visible[(hue >= 35) & (hue <= 85) & (sat > 45) & (val > 45)] = 0
    count = cv2.countNonZero(visible)
    if count < 20 or count < visible.size * 0.4:
        return None
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    return [round(v, 2) for v in cv2.mean(lab, mask=visible)[:3]] + [
        round(count / visible.size, 3)
    ]


def extract(f, im, extractor):
    players = f["players"]
    boxes = [[p["bbox_" + k] for k in ("x1", "y1", "x2", "y2")] for p in players]
    ios, iou = intersections(boxes)
    compact = []
    for i, p in enumerate(players):
        old = kit = None
        if im is not None and p["role"] == "OUTFIELD_PLAYER":
            raw = extractor.extract(im, boxes[i])
            old = raw.tolist() if raw is not None else None
            kit = torso(
                im,
                boxes[i],
                [list(map(int, boxes[j])) for j in np.flatnonzero(ios[i] > 0)],
            )
        compact.append(
            {
                "id": p["track_id"],
                "box": boxes[i],
                "score": p["confidence"],
                "role": p["role"],
                "team": p["team"],
                "shot": p["tracking_shot"],
                "xy": [p["pitch_x"], p["pitch_y"]]
                if p["calibration_reliable"] and p["pitch_x"] is not None
                else None,
                "inside": p["inside_pitch"],
                "overlap": round(float(max(ios[i])), 4),
                "raw": old,
                "kit": kit,
            }
        )
    pairs = [
        [int(i), int(j), round(float(ios[i, j]), 4), round(float(iou[i, j]), 4)]
        for i, j in zip(*np.where(np.triu(ios) >= 0.2), strict=True)
    ]
    h = ground_map(f)
    return {
        "frame": f["frame"],
        "cut": f["shot_boundary_suspected"],
        "players": compact,
        "pairs": pairs,
        "matrix": h.tolist() if h is not None else None,
        "candidates": f["candidates"],
        "ball": f["ball"],
        "status": f["ball_status"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    root = CACHE / "blocks"
    root.mkdir(parents=True, exist_ok=True)
    source = json.loads((SOURCE / "summary.json").read_bytes())
    video = Path(source["source_video"])
    with video.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != "14d0a81b9e70efb039c329b445bd53f1957da60e5dc753eb7e2ffeede4dfbdb8":
        raise ValueError("Broadcast hash mismatch")
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    extractor = JerseyFeatureExtractor()
    n = source["video_metadata"]["frame_count"]
    start = time.perf_counter()
    process = psutil.Process()
    peak = 0
    rows = []
    count = 0
    for i, f in enumerate(frames(SOURCE / "observations.json")):
        if f["frame"] != i:
            raise ValueError(i)
        path = root / f"{i // BLOCK:04}.json"
        if i % BLOCK == 0:
            skip = path.exists() and not args.probe
            if skip:
                saved = json.loads(path.read_bytes())
                if [r["frame"] for r in saved] != list(range(i, min(i + BLOCK, n))):
                    raise ValueError(path)
            elif i and round(cap.get(1)) != i and not cap.set(1, i):
                raise OSError(i)
        count += 1
        if skip:
            continue
        if not cap.grab():
            raise OSError(i)
        im = cap.retrieve()[1] if i % STRIDE == 0 else None
        if i % STRIDE == 0 and im is None:
            raise OSError(i)
        if i % BLOCK == 0:
            expected = json.loads(
                (SOURCE / "person_predictions" / f"{i:06}.json").read_bytes()
            )
            if hashlib.sha256(im.tobytes()).hexdigest() != expected["image_sha256"]:
                raise ValueError(f"Source mismatch at {i}")
        rows.append(extract(f, im, extractor))
        if args.probe and i == 14:
            print(
                "15 frames",
                sum(len(r["players"]) for r in rows),
                "people",
                sum(len(r["pairs"]) for r in rows),
                "overlaps",
            )
            cap.release()
            return
        if (i + 1) % BLOCK == 0 or i == n - 1:
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(rows, allow_nan=False, separators=(",", ":")))
            tmp.rename(path)
            peak = max(peak, process.memory_info().rss)
            print(i + 1, round(time.perf_counter() - start, 2), peak, flush=True)
            rows = []
    cap.release()
    if count != n:
        raise ValueError(count)
    if peak:
        (CACHE / f"extraction_{time.time_ns()}.json").write_text(
            json.dumps(
                {
                    "frames": count,
                    "sha256": digest,
                    "stride": STRIDE,
                    "seconds": time.perf_counter() - start,
                    "peak_block_rss": peak,
                    "inference": False,
                }
            )
        )


if __name__ == "__main__":
    main()
