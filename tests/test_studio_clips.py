import json

import pytest

from src.analysis_upload import UploadError
from src.studio.jobs import configuration
from src.studio.server import Repository


def test_profiles():
    football = configuration("sample.mp4", "football", 20)
    assert football["shared_role_ball"] and football["automatic_calibration"]
    assert football["last_frame"] == 19
    assert not configuration("sample.mp4", "futsal", 2)["automatic_calibration"]


def test_clips(tmp_path):
    uid = "a" * 32
    source = tmp_path / "data/uploads" / uid / "source.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"test")
    store = Repository(tmp_path).jobs
    with pytest.raises(UploadError):
        store.start("../bad")
    manifest = {
        "status": "ready_for_configuration",
        "upload_id": uid,
        "sport": "football",
        "bytes_received": 4,
        "preflight": {"metadata": {"frame_count": 9001}},
    }
    source.with_name("manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(UploadError):
        store.start(uid)
    key = "clip_" + uid
    dest = tmp_path / "exports/studio_clips" / key
    dest.mkdir(parents=True)
    (dest / "summary.json").write_text(
        json.dumps({"source_video": str(source), "video_metadata": {"fps": 30}})
    )
    (dest / "observations.json").write_text(
        json.dumps(
            {"frames": [{"players": [], "frame": 0, "ball": {"xyxy": [1, 2, 3, 4]}}]}
        )
    )
    assert key not in Repository(tmp_path).matches
    (dest / "complete.json").write_text(json.dumps({"title": "example"}))
    repo = Repository(tmp_path)
    assert repo.jobs.status(uid)["status"] == "complete"
    assert repo.frames(key, 0)["frames"][0]["ball"]["reviewed_paint"] is False
