"""Check causal scheduling and safe handling of competing person-role boxes."""

import copy

from experiments.robust_role_control import decide
from src.tracking.role_conflicts import resolve_role_conflicts
from src.tracking.selective_refresh import schedule


def test_prior_only_burst_and_cut():
    weak = [[0.9, 100, 100]]
    info = [{"proximity": 0.95}]
    layers = [weak] * 9
    evidence = [info] * 9
    assert schedule(layers, evidence, set()) == [
        640,
        640,
        960,
        960,
        960,
        960,
        640,
        640,
        960,
    ]
    assert schedule(layers, evidence, {3})[:5] == [640, 640, 960, 640, 640]
    # A strong alternative at a future index cannot alter the current decision.
    assert schedule(layers, [info] * 2 + [[None]] * 7, set())[:6] == [
        640,
        640,
        960,
        960,
        960,
        960,
    ]


def test_missing_geometry_and_consistent_detection():
    assert schedule([[[0.8, 300, 400]]] * 10, [[None]] * 10, set()) == [640] * 10
    assert schedule([[], [], []], [[], [], []], set()) == [640, 640, 960]


def test_demote_only_conflicting_person_roles():
    predictions = [
        {"xyxy": [0, 0, 20, 40], "class_id": i, "confidence": score}
        for i, score in [(0, 0.98), (2, 0.71), (3, 0.44), (2, 0.65)]
    ]
    predictions.append({"xyxy": [5, 0, 25, 40], "class_id": 1, "confidence": 0.8})
    original = copy.deepcopy(predictions)
    rows, idx, flags = resolve_role_conflicts(predictions, "demote")
    assert idx.tolist() == [1, 2, 3, 4] and len(flags) == 1
    assert 0.1 <= float(rows[1, 4]) < 0.25 and float(rows[2, 4]) > 0.6
    _, kept, _ = resolve_role_conflicts(predictions, "suppress")
    assert kept.tolist() == [1, 3, 4] and predictions == original


def test_empty_person_set():
    boxes, indices, _ = resolve_role_conflicts([], "demote")
    assert boxes.shape == (0, 6) and indices.size == 0


def test_palette_abstains_instead_of_assigning_unsupported_roles():
    palette = {1: [[100, 140, 180]], 2: [[80, 110, 105], [160, 110, 182]]}
    assert decide(palette, [101, 140, 180], [1, 2]) == 1
    assert decide(palette, [130, 125, 181], [1, 2]) is None
    assert decide(palette, [80, 110, 105], [2, 3]) is None
    assert decide(palette, None, [1, 2]) is None
