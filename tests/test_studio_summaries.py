"""Dashboard aggregates retain scope, missingness and original observations."""

from copy import deepcopy

import pytest

from src.studio.summaries import summarize


class SavedRepository:
    def __init__(self, tmp_path):
        self.matches = {"demo": {"summary": {
            "video_metadata": {"frame_count": 2, "fps": 25},
            "geometry": {"sport": "futsal", "length_metres": 40, "width_metres": 20},
        }, "folder": tmp_path}}
        player = {
            "original_track_id": 8, "team": "TEAM_1", "role": "OUTFIELD_PLAYER",
            "pitch": {"x": -5., "y": 2.}, "quality": {"overlap": None},
            "confidence": {"detection": None},
        }
        official = player | {"original_track_id": 9, "role": "REFEREE"}
        self.saved = [{"frame": 0, "players": [player, official], "ball": None,
                       "calibration": {"available": True}, "cut": False},
                      {"frame": 1, "players": [player | {"pitch": None}],
                       "ball": {"point": [1, 2]}, "calibration": {"available": False}}]

    def frames(self, key, page):
        assert key == "demo" and page == 0
        return {"frames": self.saved}


def test_summary_counts_missing_data_and_excludes_official_density(tmp_path):
    repo = SavedRepository(tmp_path)
    original = deepcopy(repo.saved)
    result = summarize(repo, "demo")
    assert result["totals"]["frames"] == 2
    assert result["totals"]["player_observations"] == 3
    assert result["totals"]["frames_with_ball"] == 1
    assert result["spatial"]["teams"]["TEAM_1"]["observations"] == 1
    assert sum(result["spatial"]["teams"]["TEAM_1"]["bins"]) == 1
    assert result["metadata"]["dimensions_metres"] == {"length": 40, "width": 20}
    track = next(t for t in result["tracks"] if t["id"] == 8)
    assert track["average_pitch"] == [-5, 2]
    assert track["mean_detection_confidence"] is None
    assert track["visible_seconds"] == 2 / 25
    assert repo.saved == original


def test_interval_and_selection_are_applied_before_aggregation(tmp_path):
    repo = SavedRepository(tmp_path)
    result = summarize(repo, "demo", 1, 99, ids=(8,), team="TEAM_1")
    assert result["scope"]["end_frame"] == 1
    assert result["totals"]["frames"] == 1
    assert result["totals"]["mapped_observations"] == 0
    assert result["tracks"][0]["average_pitch"] is None
    assert result["spatial"]["teams"] == {}
    assert summarize(repo, "demo", ids=(999,))["totals"]["player_observations"] == 0
    assert summarize(repo, "demo", ids=(8,))["tracks"][0]["points"] == [
        {"x": -5., "y": 2., "frame": 0}]
    with pytest.raises(ValueError, match="interval"):
        summarize(repo, "demo", 2)


def test_outside_pitch_points_do_not_create_heatmap_cells(tmp_path):
    repo = SavedRepository(tmp_path)
    repo.saved[0]["players"][0]["pitch"] = {"x": 100., "y": 0.}
    result = summarize(repo, "demo", ids=(8,))
    assert result["spatial"]["teams"] == {}
    assert result["tracks"][0]["average_pitch"] is None
    assert result["tracks"][0]["points"] == []
