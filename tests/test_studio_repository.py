import json

import pytest

from src.studio.server import Repository


def fixture(tmp_path):
    run = tmp_path / "exports/role_multiclip_v1/demo"
    run.mkdir(parents=True)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"media")
    summary = {
        "source_video": str(video),
        "video_metadata": {"fps": 30, "width": 100, "height": 80, "frame_count": 1},
    }
    (run / "summary.json").write_text(json.dumps(summary))
    p = {
        "track_id": 8,
        "bbox_x1": 1,
        "bbox_y1": 2,
        "bbox_x2": 10,
        "bbox_y2": 20,
        "foot_x": 5,
        "foot_y": 19,
        "team": "UNKNOWN",
        "role": "UNKNOWN",
        "confidence": 0.3,
        "calibration_reliable": False,
        "pitch_x": None,
    }
    (run / "observations.json").write_text(
        json.dumps({"frames": [{"frame": 0, "players": [p], "ball": None}]})
    )
    return Repository(tmp_path)


def test_contract_keeps_unknowns_and_original_ids(tmp_path):
    repo = fixture(tmp_path)
    d = repo.frames("demo", 0)
    assert (
        d["schema_version"] == 1
        and d["frames"][0]["players"][0]["original_track_id"] == 8
    )
    assert d["frames"][0]["players"][0]["pitch"] is None
    assert d["frames"][0]["ball"] is None
    assert not d["frames"][0]["calibration"]["available"]
    assert repo.frames("demo", 0) is d
    with pytest.raises(KeyError):
        repo.frames("../demo", 0)
    with pytest.raises(KeyError):
        repo.frames("demo", 1)
