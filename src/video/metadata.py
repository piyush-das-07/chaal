"""Lightweight native video metadata, shared by ingestion and analysis."""

import cv2


def video_metadata(path):
    """Read first-frame dimensions and nominal timing without performing inference."""
    capture = cv2.VideoCapture(str(path))
    try:
        ok, frame = capture.read()
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not ok or not (0 < fps < float("inf")):
            raise ValueError(f"Cannot decode video or determine its frame rate: {path}")
        height, width = frame.shape[:2]
        return {
            "fps": fps,
            "width": width,
            "height": height,
            "frame_count": round(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
    finally:
        capture.release()
