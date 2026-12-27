"""Reviewed labels must match the exact parent cache and explicit observation."""

import hashlib
import json

import pytest

from src.calibration.playing_area import layout, make_playing_area
from src.teams.role_corrections import apply_corrections


def fixture(tmp_path):
    run = tmp_path / "source"
    run.mkdir()
    raw = json.dumps({"frames": [{"frame": 1, "timestamp": 1/30,
           "ball": None, "ball_status": "no_detection", "players": [{"frame": 1,
           "timestamp": 1/30, "track_id": 4, "team": "TEAM_2", "pitch_x": None,
           "pitch_y": None, "foot_x": 5, "foot_y": 10, "calibration_reliable": False}]}]}).encode()
    (run / "observations.json").write_bytes(raw)
    (run / "summary.json").write_text(json.dumps({"source_video": str(tmp_path / "fixture.mp4"),
         "geometry": layout(make_playing_area()), "on_pitch_player_observations": 0}))
    manifest = {"schema_version": 1, "source_observations_sha256": hashlib.sha256(raw).hexdigest(),
                "corrections": [{"frame": 1, "track_id": 4, "role": "REFEREE"}]}
    return run, raw, manifest


def test_review_preserves_source_coordinates_and_does_not_propagate(tmp_path):
    run, raw, manifest = fixture(tmp_path)
    path = tmp_path / "roles.json"
    path.write_text(json.dumps(manifest))
    output = tmp_path / "corrected"
    assert apply_corrections(run, path, output) == 1
    assert (run / "observations.json").read_bytes() == raw
    row = json.loads((output / "observations.json").read_text())["frames"][0]["players"][0]
    assert row["role"] == "REFEREE" and row["team"] == "UNKNOWN"
    assert row["foot_x"] == 5 and row["pitch_x"] is None and row["track_id"] == 4


@pytest.mark.parametrize("change", ["wrong_parent", "duplicate", "unknown_track", "invalid_role"])
def test_invalid_review_writes_nothing(tmp_path, change):
    run, _, manifest = fixture(tmp_path)
    if change == "wrong_parent":
        manifest["source_observations_sha256"] = "wrong"
    elif change == "duplicate":
        manifest["corrections"] *= 2
    elif change == "unknown_track":
        manifest["corrections"][0]["track_id"] = 999
    else:
        manifest["corrections"][0]["role"] = "unsupported"
    path = tmp_path / "roles.json"
    path.write_text(json.dumps(manifest))
    output = tmp_path / "corrected"
    with pytest.raises(ValueError):
        apply_corrections(run, path, output)
    assert not output.exists()


def test_csv_preserves_additional_review_provenance(tmp_path):
    import csv

    from src.tracking.map_player_clip import write_positions

    target = tmp_path / "positions.csv"
    write_positions(target, [{"frame": 1, "track_id": 4, "role_validation_id": "review-hash"}])
    with target.open(newline="") as file:
        row = next(csv.DictReader(file))
    assert row["role_validation_id"] == "review-hash"


def test_changed_analysis_gets_new_review_path_and_preserves_old_html(tmp_path):
    from src.visualization.review_dashboard import review_output_path

    run, _, _ = fixture(tmp_path)
    first = review_output_path(run)
    first.write_text("preserved old review")
    (run / "summary.json").write_text((run / "summary.json").read_text() + "\n")
    second = review_output_path(run)
    assert second != first and first.read_text() == "preserved old review"
