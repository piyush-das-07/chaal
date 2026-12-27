"""Data contracts for same-frame, side-by-side review."""

import json

import pytest

from experiments.trial_studio import ball_arm, encode


def test_measured_samples_and_gaps_in_review():
    layers = [[[0.5, 20, 30]], [], [[0.6, 21, 31]], [], [[0.6, 24, 28]]]
    p = ball_arm(layers, [0, None, 0, None, 0], {4})
    assert p["states"] == ["observed", "lost", "reacquired", "lost", "observed"]
    assert p["path"][1] is None
    assert p["layers"] == layers


def test_absent_data_invalidates_comparison():
    with pytest.raises(ValueError):
        ball_arm([[]], [0], set())
    with pytest.raises(ValueError):
        ball_arm([[]], [], set())
    with pytest.raises(ValueError):
        ball_arm([[[0.3, 0, 0]]], [None], set(), [[]])


def test_embedded_paths_cannot_terminate_data_element():
    s = {"file": "</script>"}
    assert "<" not in encode(s)
    assert json.loads(encode(s)) == s
