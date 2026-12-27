"""Boundaries must withhold unsupported bridges and keep source observations unchanged."""

from copy import deepcopy

import pytest

from src.tracking.player_boundaries import (
    TrackletBoundaryAudit,
    safe_component_join,
    safe_endpoint_pair,
)


def frame(i, overlap=0., shot=0, cut=False):
    return {"frame": i, "cut": cut, "players": [{"id": 1, "shot": shot,
        "box": [0, 0, 10, 20], "overlap": overlap, "team": "TEAM_1", "role": "OUTFIELD_PLAYER"}]}


def test_quality_segments_preserve_original_id_and_source():
    frames = [frame(0), frame(1, .5), frame(2)]
    original = deepcopy(frames)
    audit = TrackletBoundaryAudit()
    for f in frames:
        audit.update(f)
    result = audit.finish()
    assert [s["quality"] for s in result["segments"]] == ["clean_proxy", "risky", "clean_proxy"]
    assert result["distinct_local_ids"] == 1
    assert frames == original
    assert sum(s["observations"] for s in result["segments"]) == 3


@pytest.mark.parametrize("last", [frame(1, cut=True), frame(2), frame(1, shot=1)])
def test_no_cut_gap_or_shot_bridge(last):
    audit = TrackletBoundaryAudit()
    audit.update(frame(0))
    audit.update(last)
    a, b = audit.finish()["segments"]
    assert not safe_endpoint_pair(a, b)


def test_exclusivity_contradictions_and_unknown_evidence_abstain():
    audit = TrackletBoundaryAudit()
    audit.update(frame(0))
    audit.update(frame(1, .5))
    audit.update(frame(2))
    a, risky, b = audit.finish()["segments"]
    assert safe_endpoint_pair(a, b)
    assert not safe_endpoint_pair(a, risky)
    assert not safe_endpoint_pair(a, a)
    assert not safe_endpoint_pair(a, b | {"teams": {"TEAM_2": 1}})
    assert not safe_endpoint_pair(a, b | {"roles": {"UNKNOWN": 1}})
    assert not safe_endpoint_pair(a, b | {"teams": {"TEAM_1": 1, "TEAM_2": 1}})


def test_input_validation():
    audit = TrackletBoundaryAudit()
    audit.update(frame(0))
    with pytest.raises(ValueError):
        audit.update(frame(0))
    with pytest.raises(ValueError):
        TrackletBoundaryAudit(float("nan"))
    with pytest.raises(ValueError):
        TrackletBoundaryAudit().update(frame(0, float("nan")))
    f = frame(0)
    f["players"] *= 2
    with pytest.raises(ValueError):
        TrackletBoundaryAudit().update(f)


def test_indirect_bridge_cannot_skip_gap_boundary():
    audit = TrackletBoundaryAudit()
    for f in [frame(0), frame(2, .5), frame(3)]:
        audit.update(f)
    a, _, b = audit.finish()["segments"]
    assert not safe_endpoint_pair(a, b)


def test_component_guard_checks_all_intervals_not_just_endpoints():
    audit = TrackletBoundaryAudit()
    for f in [frame(0), frame(1, .5), frame(2)]:
        audit.update(f)
    a, _, b = audit.finish()["segments"]
    assert safe_component_join([a], [b])
    assert not safe_component_join([a, b], [b])
    assert not safe_component_join([a, b | {"end": 9}], [b | {"start": 4, "end": 5}])
    assert not safe_component_join([], [b])


def test_existing_component_internal_conflict_is_rejected():
    audit = TrackletBoundaryAudit()
    audit.update(frame(0))
    a = audit.finish()["segments"][0]
    assert not safe_component_join([a, a | {"local_id": 2}], [a | {"start": 5, "end": 5}])
