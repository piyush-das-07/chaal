"""Check that synchronized frames preserve missing ball and player observations."""

import pytest

from src.pipeline import fuse_observations


def test_fusion_keeps_no_detection_and_empty_player_frames():
    player = {"frame": 10, "timestamp": 1.0, "track_id": 1, "pitch_x": None}
    frames = [
        {"frame": 10, "timestamp": 1.0, "ball": None},
        {"frame": 11, "timestamp": 1.1, "ball": {"center_pixels": [20, 40]}},
    ]
    result = fuse_observations([player], frames)
    assert result[0]["players"] == [player]
    assert result[0]["ball"] is None
    assert result[1]["players"] == []
    assert result[1]["ball"]["center_pixels"] == [20, 40]


def test_fusion_rejects_mismatched_clocks_and_frames():
    player = {"frame": 10, "timestamp": 1.0}
    with pytest.raises(ValueError, match="clocks differ"):
        fuse_observations([player], [{"frame": 10, "timestamp": 1.2}])
    with pytest.raises(ValueError, match="beyond the ball timeline"):
        fuse_observations([player], [{"frame": 20, "timestamp": 1.2}])
