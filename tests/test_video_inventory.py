"""Verify metadata failures and perceptual-cut primitives without match footage."""

import cv2
import numpy as np
import pytest

from src.pipeline import video_metadata
from src.video.inventory import fingerprint, overlap_candidates
from src.video.shot_cut_detector import ShotCutDetector


def test_inventory_groups_perceptual_matches_with_consistent_offsets():
    features = [0, (1 << 64) - 1, 0xF0F0F0F0F0F0F0F0]
    first = [{"frame": i*15, "seconds": i/2, "hash": value}
             for i, value in enumerate(features)]
    second = [{"frame": row["frame"] + 90, "seconds": row["seconds"] + 3,
               "hash": row["hash"] ^ 1} for row in first]
    matches = overlap_candidates(first, second)
    assert matches[0]["support"] == 3 and matches[0]["offset_seconds"] == 3


def test_histogram_guard_can_reject_spatial_displacement():
    first = np.zeros((54, 96, 3), np.uint8)
    first[:, :48] = (0, 230, 0)
    shifted = np.roll(first, 48, axis=1)
    plain = ShotCutDetector()
    guard = ShotCutDetector(histogram_threshold=0.18)
    for policy in (plain, guard):
        policy.update(first)
        assert policy.update(shifted) > policy.threshold
    assert plain.is_boundary and not guard.is_boundary
    novel = np.full_like(first, (90, 140, 225))
    guard.update(novel)
    assert guard.is_boundary


def test_metadata_rejects_corrupt_video(tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not an mp4 file")
    with pytest.raises(ValueError, match="Cannot decode"):
        video_metadata(broken)


def test_fingerprint_tolerates_small_jpeg_changes():
    frame = np.random.default_rng(19).integers(0, 256, size=(144, 256, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    assert (fingerprint(frame) ^ fingerprint(cv2.imdecode(buffer, cv2.IMREAD_COLOR))).bit_count() <= 6
