"""Experimental specialist-first fallback retaining measurement provenance."""

from dataclasses import replace


class ParallelBallDetector:
    """Retain both detectors' real measurements for experimental association.

    Scores across models are not calibrated probabilities. No averaging, score
    boosting or duplicate suppression is performed; consumers must handle ambiguity.
    This deliberately costs two detector calls and is not the default fallback.
    """

    def __init__(self, primary, complementary):
        self.primary, self.complementary = primary, complementary

    def detect(self, frame):
        primary = list(self.primary.detect(frame))
        secondary = [replace(candidate, detector_source="complementary/" + candidate.detector_source)
                     for candidate in self.complementary.detect(frame)]
        return primary + secondary


class HybridBallDetector:
    """Avoid secondary inference when the specialist supplies any candidate.

    A specialist false positive can suppress fallback. Temporal support is a
    separate batch stage and does not guarantee semantic correctness.
    """

    def __init__(self, primary, fallback):
        self.primary, self.fallback = primary, fallback

    def detect(self, frame):
        primary = self.primary.detect(frame)
        if primary:
            return primary
        return [replace(candidate, detector_source="role_model_640_fallback")
                for candidate in self.fallback.detect(frame)]
