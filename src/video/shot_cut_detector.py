"""Online hard-cut signal for chronological, fixed-resolution video."""

import cv2
import numpy as np


class ShotCutDetector:
    """Compare adjacent thumbnails using mean channel change on a 0–1 scale."""

    def __init__(self, threshold: float = 0.06, histogram_threshold: float = 0):
        if not 0 < threshold <= 1 or not 0 <= histogram_threshold <= 1:
            raise ValueError("Use a cut threshold in (0, 1] and histogram threshold in [0, 1].")
        self.threshold = threshold
        self.histogram_threshold = histogram_threshold
        self.previous: np.ndarray | None = None
        self.is_boundary = False

    def reset(self):
        self.previous = None
        self.is_boundary = False

    @staticmethod
    def color_histogram(thumbnail):
        hsv = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
        return hist / hist.sum()

    def update(self, frame: np.ndarray) -> float:
        """Return adjacent-frame appearance change and remember the current image."""
        thumbnail = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
        score = 0.0
        self.is_boundary = False
        if self.previous is not None:
            score = float(cv2.absdiff(thumbnail, self.previous).mean() / 255.0)
            self.is_boundary = score >= self.threshold
            if self.is_boundary and self.histogram_threshold:
                change = cv2.compareHist(
                    self.color_histogram(self.previous), self.color_histogram(thumbnail),
                    cv2.HISTCMP_BHATTACHARYYA,
                )
                self.is_boundary = change >= self.histogram_threshold
        self.previous = thumbnail
        return score
