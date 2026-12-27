"""A fresh segment requires detector support and never asserts physical identity."""

from src.tracking.ball_segments import BallSegmentTracker
from tests.test_persistent_ball import ball


def test_expiry_requires_confirmation_and_new_segment():
    tracker = BallSegmentTracker()
    for i in range(3):
        result = tracker.update(i, i / 30, [ball(100 + i)], (1920, 1080))
    assert result["segment_id"] == 1
    result = tracker.update(40, 40 / 30, [], (1920, 1080))
    assert result["observation"] is None
    for i in range(41, 44):
        result = tracker.update(i, i / 30, [ball(800 + i)], (1920, 1080))
        if i < 43:
            assert result["observation"] is None
    assert result["segment_id"] == 2
    assert result["ball_id"] is None and not result["identity_verified"]


def test_cut_and_distractors_do_not_inherit_a_confirmed_segment():
    tracker = BallSegmentTracker()
    for i in range(3):
        tracker.update(i, i / 30, [ball(100)], (1920, 1080))
    for i in range(3, 8):
        result = tracker.update(
            i, i / 30, [ball(800 if i % 2 else 100)],
            (1920, 1080), cut=i == 3,
        )
        assert result["observation"] is None
        assert result["segment_id"] is None


def test_duplicate_sources_can_confirm_but_distinct_balls_remain_ambiguous():
    tracker = BallSegmentTracker(suppress_duplicates=True)
    for i in range(3):
        result = tracker.update(
            i, i / 30, [ball(100), ball(100, score=.79)], (1920, 1080),
        )
    assert result["segment_id"] == 1
    assert result["observation"]["center_pixels"] == [100, 100]
    tracker = BallSegmentTracker(suppress_duplicates=True)
    for i in range(4):
        result = tracker.update(
            i, i / 30, [ball(100), ball(800)], (1920, 1080),
        )
        assert result["observation"] is None
