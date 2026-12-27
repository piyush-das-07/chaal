"""Fallback must preserve real candidates and avoid repeated secondary inference."""

from src.detection.ball_detector import BallCandidate
from src.detection.hybrid_ball import HybridBallDetector


class Detector:
    def __init__(self, candidates):
        self.candidates, self.calls = candidates, 0

    def detect(self, frame):
        self.calls += 1
        return self.candidates


def test_primary_prevents_unnecessary_secondary_inference():
    candidate = BallCandidate((1, 2, 3, 4), .5)
    primary, secondary = Detector([candidate]), Detector([candidate])
    assert HybridBallDetector(primary, secondary).detect(None) == [candidate]
    assert secondary.calls == 0


def test_fallback_retains_coordinates_score_and_source():
    candidate = BallCandidate((1, 2, 3, 4), .2)
    result = HybridBallDetector(Detector([]), Detector([candidate])).detect(None)[0]
    assert result.xyxy == candidate.xyxy and result.confidence == .2
    assert result.detector_source == "role_model_640_fallback"
