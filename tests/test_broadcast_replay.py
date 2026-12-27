"""Safety boundaries for experimental broadcast evidence."""

import json

import numpy as np
import pytest

from experiments.broadcast_evidence import frames, intersections, torso
from src.teams.local_kits import classify_track, duplicate_hypotheses, fit
from src.tracking.attached_ball import (
    attachment,
    bridge_path,
    replay,
    spot_evidence,
    states,
)
from src.tracking.crossing_review import local_hypothesis, reciprocal_crossings


def test_bounded_json(tmp_path):
    p = tmp_path / "frames.json"
    values = [{"frame": 0, "value": "x" * 90000}, {"frame": 1}]
    p.write_text(json.dumps({"frames": values}))
    assert list(frames(p)) == values
    p.write_text(p.read_text()[:-5])
    with pytest.raises(ValueError):
        list(frames(p))


def test_overlap_and_mask():
    ios, iou = intersections([[0, 0, 10, 20], [0, 0, 10, 10]])
    assert ios[1, 0] == 1 and iou[1, 0] == 0.5 and ios[0, 0] == 0
    im = np.zeros((100, 100, 3), np.uint8)
    assert torso(im, [0, 0, 40, 80], [[0, 0, 40, 80]]) is None
    people = [{"score": 0.5, "id": 1}, {"score": 0.8, "id": 2}]
    assert duplicate_hypotheses(people, [(0, 1, 1, 0.9)], {1: 5, 2: 100}) == {1}
    assert not duplicate_hypotheses(people, [(0, 1, 1, 0.9)], {1: 100, 2: 100})


def test_track_break_and_no_borrowing():
    centers = [[70, 120, 130], [190, 120, 180]]
    rows = [
        {
            "id": 4,
            "shot": 0,
            "frame": i,
            "kit": [*centers[int(i > 45)], 1],
            "score": 0.9,
            "overlap": 0,
            "role": "OUTFIELD_PLAYER",
        }
        for i in range(95)
    ]
    rows[45]["role"] = "REFEREE"
    assert len(classify_track(rows, centers)) == 1
    assert rows[0]["local"] == "TEAM_1" and rows[-1]["local"] == "TEAM_2"
    assert rows[45]["local"] == "UNKNOWN"
    assert fit([]) is None
    rows[-1]["shot"] = 1
    with pytest.raises(ValueError):
        classify_track(rows, centers)


def test_no_geometry_no_paint_and_no_estimates():
    l = [[[0.9, 50, 50]], [], [[0.9, 51, 51]]]
    scores, details, path = replay(l, [[None], [], [None]], [None] * 3, set(), [[]] * 3)
    assert l == scores and details[0] == [None] and path[1] is None
    assert list(states([0, None, 0], l, set())) == ["observed", "lost", "reacquired"]
    assert list(states([0, None, 0], l, {2}))[-1] == "observed"
    assert bridge_path([[[0.5, 3, 3]], [[0.5, 3, 3]]], [0, 1], [None, None]) == [
        None,
        None,
    ]


def test_attachment_guardrails():
    assert spot_evidence(np.zeros((3, 3)), [1, 2, 3, 4]) is None
    layers = [[{"proximity": 1, "ground": [0, 0]}] for _ in range(21)]
    bare = attachment(layers, 10, 0, [0] * 21, [])["penalty"]
    assert attachment(layers, 10, 0, [0] * 21, [[1, 0]])["penalty"] < bare
    assert "penalty" not in attachment(layers, 10, 0, list(range(21)), [])
    for i in range(1, 5):
        layers[10 + i][0]["ground"] = [0.3 * i, 0]
    assert attachment(layers, 10, 0, [0] * 21, [])["penalty"] < bare


def test_two_sided_review_is_local():
    events = [
        {"ids": [12, 18], "peak": 21, "first": 19, "last": 23, "ios": 0.7, "iou": 0.5}
    ]
    changes = [
        {
            "id": k,
            "shot": 0,
            "before": {"first": 0, "last": 18, "team": a},
            "after": {"first": 25, "last": 80, "team": b},
        }
        for k, a, b in [(12, 1, 2), (18, 2, 1)]
    ]
    assert reciprocal_crossings(changes, []) == []
    e = reciprocal_crossings(changes, events)[0]
    assert [local_hypothesis(e, i, 12) for i in (10, 21, 27, 90)] == [
        12,
        None,
        18,
        None,
    ]
    assert local_hypothesis(e, 27, 18) == 12
