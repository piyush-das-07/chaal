"""Complementary measurements survive specialist false-positive candidates."""

from src.detection.ball_detector import BallCandidate
from src.detection.hybrid_ball import ParallelBallDetector


class Detector:
    def __init__(self, rows):
        self.rows = rows
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return self.rows


def test_parallel_preserves_boxes_scores_and_both_sources():
    first = BallCandidate((1, 2, 3, 4), .8)
    second = BallCandidate((100, 200, 110, 210), .3, "role_model")
    a, b = Detector([first]), Detector([second])
    rows = ParallelBallDetector(a, b).detect(None)
    assert rows[0] is first
    assert rows[1].xyxy == second.xyxy and rows[1].confidence == second.confidence
    assert rows[1].detector_source == "complementary/role_model"
    assert a.calls == b.calls == 1
    assert b.rows == [second]


def test_parallel_preserves_overlapping_measurements_without_fabricated_fusion():
    candidate = BallCandidate((1, 2, 3, 4), .5)
    assert len(ParallelBallDetector(Detector([candidate]), Detector([candidate])).detect(None)) == 2
