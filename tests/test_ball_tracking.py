"""Validate ball candidate association and independent point scoring."""

import pytest

from src.detection.ball_detector import BallCandidate
from src.evaluation.ball_metrics import score_ball_positions
from src.tracking.ball_tracker import BallTracker


def ball(x, y, score):
    return BallCandidate((x - 2, y - 2, x + 2, y + 2), score)


def test_temporal_gate_rejects_a_distant_high_confidence_candidate():
    tracker = BallTracker(max_jump_per_frame=15)
    tracker.update(10, [ball(30, 30, 0.8)])
    assert tracker.update(11, [ball(200, 200, 0.9), ball(42, 30, 0.4)]).center == (42, 30)
    assert tracker.update(12, []) is None
    assert tracker.update(13, [ball(63, 30, 0.4)]).center == (63, 30)


def test_temporal_gate_restarts_after_gap_and_can_be_reset_at_a_cut():
    tracker = BallTracker(max_jump_per_frame=15, max_gap_frames=1)
    tracker.update(10, [ball(30, 30, 0.8)])
    assert tracker.update(11, [ball(200, 200, 0.9)]) is None
    assert tracker.update(13, [ball(200, 200, 0.9)]).center == (200, 200)
    with pytest.raises(ValueError):
        tracker.update(13, [])
    tracker.reset()
    assert tracker.update(14, [ball(30, 30, 0.8)]).center == (30, 30)


def test_metrics_count_duplicate_and_absent_false_positives_and_skip_unlabelled_frames():
    stats = score_ball_positions(
        {5: (10, 10), 6: None, 7: (10, 10)},
        {5: [ball(10, 10, 0.9), ball(12, 12, 0.7)], 6: [ball(40, 40, 0.8)],
         8: [ball(60, 60, 0.9)]},
        radius_pixels=4,
    )
    assert (stats["true_positives"], stats["false_positives"], stats["false_negatives"]) == (1, 2, 1)
    assert stats["precision"] == pytest.approx(1 / 3)
    assert stats["recall"] == pytest.approx(1 / 2)
