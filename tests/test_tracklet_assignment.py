"""Conservative local proposals must never become forced identity assignments."""

import numpy as np

from src.tracking.tracklet_assignment import assign_flanks


def endpoint(key, t, x, **kw):
    return {
        "id": key,
        "time": t,
        "xy": [x, 0],
        "shot": 1,
        "velocity": [1, 0],
        "feature": [1, 0],
        "kit": 2,
    } | kw


def test_missing_bad_or_discontinuous_geometry():
    a = endpoint(1, 0, 1)
    for args in [
        {"shot": 2},
        {"xy": None},
        {"xy": [np.inf, 1]},
        {"time": 3},
        {"time": 0},
        {"velocity": [np.nan, 0]},
        {"xy": [30, 2]},
    ]:
        assert not assign_flanks([a], [endpoint(3, 1, 2) | args])
    assert not assign_flanks([], [a])


def test_dual_margin_and_dummy():
    a = endpoint(1, 0, 1)
    b = endpoint(3, 1, 2)
    assert not assign_flanks([a, a | {"id": 2}], [b])
    assert not assign_flanks([a], [b, b | {"id": 4}])
    links = assign_flanks([a, endpoint(2, 0, 22)], [endpoint(4, 1, 23), b])
    assert [(p["entry"], p["exit"]) for p in links] == [(1, 3), (2, 4)]


def test_veto_cannot_supply_missing_appearance():
    a = endpoint(1, 0, 1)
    b = endpoint(3, 1, 2)
    assert not assign_flanks([a], [b | {"kit": 0}], kit_veto=True)
    assert assign_flanks([a], [b | {"kit": None}], kit_veto=True)
    assert not assign_flanks([a], [b | {"feature": None}], kit_veto=True)
    assert not assign_flanks([a], [b | {"feature": [0, 0]}])
    assert assign_flanks([a], [b | {"feature": None}], appearance=False)


def test_image_assignment_requires_height_and_a_shared_reference():
    extra = {"space": "image", "reference": 105, "height_px": 60, "velocity": [40, 0]}
    a = endpoint(17, 0, 500) | extra
    b = endpoint(11, 1, 540) | extra
    assert assign_flanks([a], [b])[0]["exit"] == 11
    for delta in (
        {"space": "pitch"},
        {"reference": 102},
        {"height_px": 0},
        {"reference": None},
    ):
        assert not assign_flanks([a], [b | delta])
