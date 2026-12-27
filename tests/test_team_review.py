"""Corrections are bounded to exact source bytes, analysis, frame, ID and shot."""

import hashlib
import json

from src.teams.team_review import TeamReview


def test_scoped_correction_and_source_preservation(tmp_path):
    source = tmp_path / "observations.json"
    source.write_text("original")
    folder = tmp_path / "data/tactical"
    folder.mkdir(parents=True)
    entry = {
        "analysis_id": "broadcast",
        "frame": 43,
        "track_id": 3,
        "shot": 0,
        "before": "TEAM_2",
        "team": "TEAM_1",
        "source_file": "observations.json",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "evidence": {"method": "local_palette_vote", "status": "experimental"},
    }
    (folder / "team_corrections.json").write_text(
        json.dumps({"schema_version": 1, "entries": [entry]})
    )
    review = TeamReview(tmp_path)
    row = {"id": 3, "shot": 0, "team": "TEAM_2", "role": "OUTFIELD_PLAYER"}
    assert review.apply("broadcast", 43, row)["team"] == "TEAM_1"
    assert row["team"] == "TEAM_2"
    for clip, frame, record in [
        ("different", 43, row),
        ("broadcast", 44, row),
        ("broadcast", 43, {**row, "shot": 1}),
        ("broadcast", 43, {**row, "role": "REFEREE"}),
    ]:
        assert review.apply(clip, frame, record)["team"] == "TEAM_2"
    source.write_text("changed")
    assert TeamReview(tmp_path).apply("broadcast", 43, row)["team"] == "TEAM_2"
