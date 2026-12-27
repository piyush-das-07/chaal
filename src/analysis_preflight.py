"""Bounded local media inspection for the future upload workflow. No inference."""

import math
from pathlib import Path

import cv2

from src.video.metadata import video_metadata


def inspect_video(path):
    source = Path(path).resolve(strict=True)
    if not source.is_file():
        raise ValueError("Select a video file")
    meta = video_metadata(source)
    if meta["frame_count"] <= 0:
        raise ValueError("Frame count unavailable")
    capture = cv2.VideoCapture(str(source))
    samples = []
    try:
        for index in sorted({0, meta["frame_count"] // 2, meta["frame_count"] - 1}):
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                samples.append({"frame": index, "decoded": False})
                continue
            ok, image = capture.read()
            if not ok:
                samples.append({"frame": index, "decoded": False})
                continue
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
            samples.append(
                {
                    "frame": index,
                    "decoded": True,
                    "brightness": float(small.mean()),
                    "laplacian_variance": float(cv2.Laplacian(small, cv2.CV_64F).var()),
                }
            )
    finally:
        capture.release()
    reasons = []
    if any(not s["decoded"] for s in samples):
        reasons.append("A sampled frame failed to decode")
    if min(meta["width"], meta["height"]) < 360:
        reasons.append("Small source dimensions may limit ball visibility")
    if not math.isfinite(meta["fps"]):
        raise ValueError("Invalid frame rate")
    return {
        "source": str(source),
        "bytes": source.stat().st_size,
        "metadata": meta,
        "duration_nominal_seconds": meta["frame_count"] / meta["fps"],
        "sampled_frames": samples,
        "warnings": reasons,
        "can_attempt": all(s["decoded"] for s in samples),
        "limits": [
            "Sampled decode only",
            "Football suitability unknown",
            "Frame-rate constancy unverified",
            "Camera calibration and identity accuracy not assessed",
        ],
    }
