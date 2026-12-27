import numpy as np
import pytest

from src.teams.kit_consensus import corroborate
from src.tracking.association_ambiguity import ambiguous_columns


def test_only_competing_motion_matches_use_appearance():
    cost = [[0.1, 0.1, 0.7], [0.15, 0.8, 0.72]]
    assert ambiguous_columns(cost).tolist() == [True, False, False]
    assert not ambiguous_columns(np.empty((0, 3))).any()
    assert not ambiguous_columns([[0.1, 0.2]]).any()
    with pytest.raises(ValueError):
        ambiguous_columns([0.1, 0.2])


def test_preserved_agreement_does_not_fill_or_transfer():
    rows = [
        {"frame": i, "id": 1, "shot": 0, "role": "OUTFIELD_PLAYER", "team": "TEAM_1"}
        for i in range(4)
    ]
    rows[-1]["role"] = "UNKNOWN"
    local = ["TEAM_1", "UNKNOWN", "TEAM_2", "TEAM_1"]
    # No corroborating palette. Only a pre-existing matching outfield vote survives.
    assert corroborate(rows, local, [{}], None, preserve_agreement=True) == [
        "TEAM_1",
        "UNKNOWN",
        "UNKNOWN",
        "UNKNOWN",
    ]
    assert corroborate(rows, local, [{}], None) == ["UNKNOWN"] * 4
