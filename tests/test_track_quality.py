"""Camera translation and missing observations must not become claimed switches."""

import pytest

from src.evaluation.track_quality import audit


def frame(index, offset=0, jump=None):
    return {"frame": index, "players": [
        {"track_id": key, "foot_x": key * 20 + offset + (100 if key == jump else 0),
         "foot_y": 100, "bbox_y1": 70, "bbox_y2": 100,
         "pitch_x": None, "pitch_y": None, "tracking_shot": 0, "team": "UNASSIGNED"}
        for key in range(5)]}


def test_camera_translation_is_not_identity_evidence():
    assert audit([frame(0), frame(1, 100)])["jump_review_candidates"] == []


def test_residual_jump_is_flagged_but_not_reassigned():
    result = audit([frame(0), frame(1, 100, jump=2)])
    assert [row["track_id"] for row in result["jump_review_candidates"]] == [2]
    assert result["local_track_count"] == 5


def test_gaps_and_shots_do_not_create_motion_comparisons():
    assert audit([frame(0), frame(2, jump=2)])["jump_review_candidates"] == []
    later = frame(1, jump=2)
    for row in later["players"]:
        row["tracking_shot"] = 1
    assert audit([frame(0), later])["jump_review_candidates"] == []
    with pytest.raises(ValueError, match="increasing"):
        audit([frame(1), frame(0)])
