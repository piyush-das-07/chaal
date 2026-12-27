"""Control input-footprint bias and prevent review-label or source-group fitting."""

import numpy as np
import pytest

from src.evaluation.paint_context import context_features, grouped_paint_predictions


def test_fixed_context_is_independent_of_annotation_box_extent():
    image = np.random.default_rng(7).integers(0, 256, (80, 90, 3), dtype=np.uint8)
    small, large = [38, 38, 42, 42], [31, 31, 49, 49]
    np.testing.assert_array_equal(context_features(image, (40, 40), small),
                                  context_features(image, (40, 40), large))
    assert not np.allclose(context_features(image, (40, 40), small, fixed=False),
                           context_features(image, (40, 40), large, fixed=False))
    with pytest.raises(ValueError):
        context_features(image, (-1, 40))


def test_whole_match_is_excluded_and_ball_features_never_fit():
    examples = [{"id": str(i), "group": g, "kind": k} for i, (g, k) in enumerate([
        ("a", "paint"), ("a", "paint"), ("b", "paint"), ("b", "paint"),
        ("c", "human_ball"), ("c", "restart_ball")])]
    x = np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5]], dtype=float)
    result = grouped_paint_predictions(examples, x)
    for fold in result["folds"]:
        assert fold["held_out_group"] not in fold["training_groups"]
        assert set(fold["training_ids"]) <= {"0", "1", "2", "3"}
    changed = x.copy()
    changed[4:] *= 1000
    control = grouped_paint_predictions(examples, changed)
    assert control["predictions"][:4] == result["predictions"][:4]


def test_insufficient_training_withholds_and_duplicate_inputs_reject():
    rows = [{"id": "one", "group": "a", "kind": "paint"}]
    assert grouped_paint_predictions(rows, [[1, 2]])["predictions"][0]["paint_like"] is None
    with pytest.raises(ValueError):
        grouped_paint_predictions(rows * 2, [[1, 2], [2, 3]])
    with pytest.raises(ValueError):
        grouped_paint_predictions(rows, [[np.nan, 2]])
