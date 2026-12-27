"""Verify border coverage, native coordinate rebasing and duplicate preservation."""

import numpy as np

from src.detection.ball_detector import BallCandidate
from src.detection.tiled_ball import TiledBallDetector, origins


def test_origins_cover_edges_and_small_images():
    assert origins(1920,960,.2) == [0,768,960]
    assert origins(100,960,.2) == [0]


def test_tile_coordinates_remain_native():
    class Detector:
        def detect(self,image):
            return [BallCandidate((1,2,5,6),.5)]
    detector = TiledBallDetector(Detector(),tile_size=10,overlap=0)
    rows = detector.detect(np.zeros((10,20,3),dtype=np.uint8))
    assert [c.xyxy for c in rows] == [(1,2,5,6),(11,2,15,6)]
    assert len(detector.raw_candidates) == 2
