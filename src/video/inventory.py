"""Inventory original match clips and generate reviewable scene samples."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from src.video.shot_cut_detector import ShotCutDetector

EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def fingerprint(image):
    """Return a compact horizontal luminance fingerprint for overlap triage."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    reduced = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(reduced[:, 1:] > reduced[:, :-1]).tobytes(), "big")


def overlap_candidates(left, right):
    """Find times with several similar sampled frames at a consistent offset."""
    buckets = {}
    for a in left:
        for b in right:
            if (a["hash"] ^ b["hash"]).bit_count() <= 6:
                offset = round((b["seconds"] - a["seconds"]) * 2) / 2
                buckets.setdefault(offset, []).append((a["frame"], b["frame"]))
    return sorted(
        ({"offset_seconds": offset, "support": len({a for a, _ in pairs}),
          "example_frames": pairs[:6]}
         for offset, pairs in buckets.items()
         if len({a for a, _ in pairs}) >= 3 and len({b for _, b in pairs}) >= 3),
        key=lambda row: -row["support"],
    )[:3]


def turf_fraction(thumb):
    hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
    return float(cv2.inRange(hsv, (28, 45, 35), (95, 255, 255)).mean() / 255)


def add_change(changes, index, score, gap):
    """Keep the strongest transition among adjacent candidates."""
    if not changes or index - changes[-1]["last_above_threshold"] > gap:
        changes.append({"frame": index, "score": score, "last_above_threshold": index})
    else:
        candidate = changes[-1]
        candidate["last_above_threshold"] = index
        if score > candidate["score"]:
            candidate.update(frame=index, score=score)


def inspect_video(path, thumbs):
    """Decode every frame once. Sample compact thumbnails about twice a second."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    cap = cv2.VideoCapture(str(path))
    cut = ShotCutDetector()
    metadata = {"filename": path.name, "sha256": digest, "bytes": path.stat().st_size}
    samples, changes = [], []
    count = 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        declared = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
            return {**metadata, "status": "cannot_open", "samples": [], "cuts": []}
        step = max(1, round(fps / 2))
        gap = max(1, round(fps * 0.12))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if count == 0:
                metadata.update(width=frame.shape[1], height=frame.shape[0])
            score = cut.update(frame)
            if score >= cut.threshold:
                add_change(changes, count, score, gap)
            if count % step == 0:
                thumb = cv2.resize(frame, (256, 144), interpolation=cv2.INTER_AREA)
                samples.append({
                    "frame": count, "seconds": round(count / fps, 4), "hash": fingerprint(thumb),
                    "turf_fraction": round(turf_fraction(thumb), 3),
                })
                thumbs.append(thumb)
            count += 1
    finally:
        cap.release()
    return {
        **metadata, "fps": fps, "declared_frames": declared, "decoded_frames": count,
        "duration_seconds": round(count / fps, 3),
        "status": "decoded" if count and (declared <= 0 or count == declared) else "decode_mismatch",
        "cuts": changes, "samples": samples,
    }


def write_contact_sheet(path, thumbs, samples):
    """Save time-labelled samples for provenance and tactical-view review."""
    if not thumbs:
        return
    chosen = np.unique(np.linspace(0, len(thumbs) - 1, min(16, len(thumbs)), dtype=int))
    canvas = np.zeros((((len(chosen) + 3) // 4) * 144, 1024, 3), np.uint8)
    for slot, choice in enumerate(chosen):
        y, x = (slot // 4) * 144, (slot % 4) * 256
        canvas[y:y+144, x:x+256] = thumbs[choice]
        cv2.putText(canvas, str(samples[choice]["frame"]), (x+7, y+22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 4, cv2.LINE_AA)
        cv2.putText(canvas, str(samples[choice]["frame"]), (x+7, y+22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Cannot write {path}.")


def inventory(source, output, previous=()):
    """Separate exact matches from perceptual overlap hints."""
    videos = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not videos:
        raise ValueError(f"No supported videos in {source}.")
    output.mkdir(parents=True)
    historical = {}
    for path in previous:
        with path.open("rb") as stream:
            historical[hashlib.file_digest(stream, "sha256").hexdigest()] = path.name
    entries = []
    for path in videos:
        thumbs = []
        entry = inspect_video(path, thumbs)
        entry["historical_exact_match"] = historical.get(entry["sha256"])
        if thumbs:
            entry["contact_sheet"] = path.stem + "_contacts.jpg"
            write_contact_sheet(output / entry["contact_sheet"], thumbs, entry["samples"])
        entries.append(entry)
        print(f"{path.name}  {entry.get('decoded_frames', 0)} frames  {len(entry['cuts'])} cut candidates",
              flush=True)

    pairs = []
    for a, b in combinations(entries, 2):
        exact = a["sha256"] == b["sha256"]
        overlap = overlap_candidates(a["samples"], b["samples"])
        if exact or overlap:
            pairs.append({"left": a["filename"], "right": b["filename"],
                          "exact": exact, "possible_overlap": overlap})
    manifest = {
        "schema_version": 1, "source": str(source), "cut_threshold": ShotCutDetector().threshold,
        "entries": entries, "overlap_review": pairs,
    }
    with (output / "manifest.json").open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    inventory(args.source, args.output, args.previous)


if __name__ == "__main__":
    main()
