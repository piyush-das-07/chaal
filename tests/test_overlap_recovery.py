"""Synthetic controls for unbiased cache sampling and window-scoped ID support."""

from copy import deepcopy

import pytest

from src.evaluation.overlap_recovery import audit_overlap_recovery


def frames(first=0, last=15):
    return [{"frame": i, "candidates": [
        {"index": 0, "class_id": 2, "confidence": .8, "box": [0, 0, 10, 10]},
        {"index": 1, "class_id": 1, "confidence": .3, "box": [0, 0, 10, 10]},
    ], "arms": {"a": [{"index": 0, "id": 7}], "b": [{"index": 0, "id": 99}]}}
        for i in range(first, last)]


def test_fixed_anchors_include_nonemitted_and_do_not_mutate():
    source = frames()
    original = deepcopy(source)
    report = audit_overlap_recovery(source, [(0, 15)])
    assert source == original
    assert len(report["events"]) == 2
    emitted, missing = report["events"]
    assert emitted["frame"] == 5 and emitted["risk"] == "severe"
    assert emitted["cross_role_conflict"]
    assert emitted["arms"]["a"]["phase_support"] == {"before": 5, "during": 5, "after": 5}
    assert emitted["arms"]["b"]["anchor_id"] == 99
    assert missing["arms"]["a"]["phase_support"] is None
    assert report["proposal_retention"][0]["proposals"] == 15


def test_missing_id_and_reappearance_count_without_interpolation():
    source = frames()
    for i in (8, 9, 10, 12):
        source[i]["arms"]["a"] = []
    event = audit_overlap_recovery(source, [(0, 15)])["events"][0]
    assert event["arms"]["a"]["phase_support"] == {"before": 5, "during": 3, "after": 3}
    assert event["arms"]["b"]["phase_support"]["after"] == 5


def test_id_namespace_never_bridges_source_windows():
    source = frames() + frames(100, 115)
    for frame in source[15:20]:
        frame["arms"]["a"] = []
    report = audit_overlap_recovery(source, [(0, 15), (100, 115)])
    event = report["events"][2]
    assert event["frame"] == 105
    assert event["arms"]["a"]["phase_support"]["before"] == 0


def test_missing_cache_or_invalid_link_raises():
    with pytest.raises(ValueError, match="Complete ordered"):
        audit_overlap_recovery(frames()[:-1], [(0, 15)])
    source = frames()
    source[0]["arms"]["a"].append({"index": 0, "id": 8})
    with pytest.raises(ValueError, match="tracker link"):
        audit_overlap_recovery(source, [(0, 15)])


def test_same_role_overlap_and_separated_boxes():
    source = frames()
    for frame in source:
        frame["candidates"][1]["class_id"] = 2
        frame["candidates"][1]["box"] = [8, 0, 18, 10]
    report = audit_overlap_recovery(source, [(0, 15)])
    assert all(e["risk"] == "below_severe" and not e["cross_role_conflict"]
               for e in report["events"])
