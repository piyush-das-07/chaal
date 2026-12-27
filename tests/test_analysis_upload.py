from io import BytesIO

import cv2
import numpy as np
import pytest

from src.analysis_upload import UploadError, UploadStore


def video_bytes(tmp_path):
    p = tmp_path / "input.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 25, (80, 60))
    assert w.isOpened()
    for i in range(4):
        w.write(np.full((60, 80, 3), i * 30, np.uint8))
    w.release()
    return p.read_bytes()


def test_uploaded_bytes_are_preserved_and_inspected_without_analysis(tmp_path):
    data = video_bytes(tmp_path)
    store = UploadStore(tmp_path / "uploads")
    result = store.receive(BytesIO(data), len(data), "../../match.avi", "futsal")
    assert result["filename"] == "match.avi" and result["sport"] == "futsal"
    assert result["status"] == "ready_for_configuration"
    assert result["preflight"]["metadata"]["frame_count"] == 4
    folder = store.root / result["upload_id"]
    assert (folder / "source.avi").read_bytes() == data
    assert (folder / "manifest.json").exists()
    assert not list(folder.glob("*.tmp"))


def test_limits_and_incomplete_stream_do_not_claim_success(tmp_path):
    store = UploadStore(tmp_path / "uploads", max_bytes=10)
    with pytest.raises(UploadError) as e:
        store.receive(BytesIO(b"x"), 20, "x.mp4", "football")
    assert e.value.status == 413 and not store.root.exists()
    with pytest.raises(UploadError):
        store.receive(BytesIO(b"x"), 2, "x.mp4", "basketball")
    with pytest.raises(UploadError):
        store.receive(BytesIO(b"x"), 3, "x.mp4", "football")
    manifests = list(store.root.glob("*/manifest.json"))
    assert len(manifests) == 1 and '"status": "failed"' in manifests[0].read_text()
    assert manifests[0].with_name("source.partial").read_bytes() == b"x"
