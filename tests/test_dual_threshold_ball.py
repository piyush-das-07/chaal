"""Check threshold continuity, ambiguity and recovery after expiration."""

from src.detection.ball_detector import BallCandidate
from src.tracking.dual_threshold_ball import DualThresholdBall


def ball(x=0,score=.2):
    return BallCandidate((x,0,x+10,10),score)


def test_initialize_then_low_threshold_continuation_and_recovery():
    tracker = DualThresholdBall()
    assert tracker.update(0,[ball()])[0] is None
    assert tracker.update(1,[ball()])[0] is not None
    assert tracker.update(2,[ball(score=.06)])[0] is not None
    assert tracker.update(10,[ball(500)])[0] is None
    selected,state = tracker.update(11,[ball(500)])
    assert selected is not None and state == "reacquired"


def test_ambiguity_and_low_confidence_cannot_force_initialization():
    tracker = DualThresholdBall()
    assert tracker.update(0,[ball(score=.06)])[0] is None
    assert tracker.update(1,[ball(),ball(100,.9)])[0] is None
    assert tracker.update(2,[ball()])[0] is None
