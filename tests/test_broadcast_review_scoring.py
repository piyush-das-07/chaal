import pytest

from experiments.score_broadcast_review import score, validate


def test_review_rejects_reordering_or_partial_export():
    rows = [{"frame": i, "choices": ["Paint", "Unsure"]} for i in (2, 5)]
    items = [item | {"answer": "Unsure"} for item in rows]
    assert validate(rows, {"version": 1, "items": items}) == ["Unsure"] * 2
    for bad in (
        items[::-1],
        items[:1],
        items + [items[1]],
        [items[0], items[1] | {"answer": "Unknown"}],
    ):
        with pytest.raises(ValueError):
            validate(rows, {"version": 1, "items": bad})


def test_candidate_score_only_applies_to_box_and_unsure_is_excluded():
    row = {"clip": "broadcast", "task": "ball"}
    pred = {"saved": 1, "persistent": 0, "index": 0}
    summary = score([row, row], ["Paint", "Unsure"], [pred, pred], {})
    assert summary["candidate_persistent"] == {"Paint selected": 1}
    assert summary["candidate_saved"] == {"Paint not selected": 1}


def test_unassigned_is_withheld_and_role_kept_separate():
    row = {"clip": "broadcast", "task": "shirt"}
    pred = {
        "role": "OUTFIELD_PLAYER",
        "overlap": 0.3,
        "local": "UNKNOWN",
        "team": "TEAM_1",
    }
    report = score([row, row], ["Dark", "Keeper"], [pred, pred], {})
    assert report["kit_saved"] == {"agree": 1}
    assert report["overlap_local"] == {"withheld": 1}
    assert report["other_role"] == {"Keeper predicted OUTFIELD_PLAYER": 1}
