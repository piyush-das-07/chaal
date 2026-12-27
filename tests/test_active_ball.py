"""Preserve measurements, uncertainty and active identity through missing detections."""

from src.detection.ball_detector import BallCandidate
from src.tracking.active_ball import ActiveBallAssociation, rank_candidates


def test_soft_penalty_preserves_stationary_ball_and_missing_geometry():
    ball = BallCandidate((0, 0, 10, 10), .8)
    assert rank_candidates([ball])[0]["score"] == .8
    ranked = rank_candidates([ball], [{"spot_attachment": 1, "outside_pitch": 1}])
    assert ranked[0]["candidate"] is ball
    tracker = ActiveBallAssociation()
    tracker.seed(0, ball)
    assert tracker.update(1, ranked)["observation"] is ball


def test_no_forced_initialization_or_spare_replacement_after_loss():
    ball = BallCandidate((0, 0, 10, 10), .8)
    spare = BallCandidate((500, 0, 510, 10), .99)
    tracker = ActiveBallAssociation()
    assert tracker.update(0, rank_candidates([spare]))["observation"] is None
    tracker.seed(0, ball)
    assert tracker.update(1, rank_candidates([spare]))["observation"] is None
    assert tracker.update(8, rank_candidates([spare]))["state"] == "lost"
