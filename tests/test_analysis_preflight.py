import cv2
import numpy as np
import pytest

from src.analysis_preflight import inspect_video


def test_readable_upload_yields_bounded_evidence(tmp_path):
    p = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 25, (80, 60))
    assert writer.isOpened()
    for i in range(5):
        writer.write(np.full((60, 80, 3), i * 20, np.uint8))
    writer.release()
    report = inspect_video(p)
    assert report["can_attempt"] and len(report["sampled_frames"]) == 3
    assert [r["frame"] for r in report["sampled_frames"]] == [0, 2, 4]
    assert report["warnings"] and report["metadata"]["frame_count"] == 5
    assert report["bytes"] == p.stat().st_size
    with pytest.raises(FileNotFoundError):
        inspect_video(tmp_path / "missing.avi")
