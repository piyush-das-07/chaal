"""Experimental fresh initialization after loss, with explicit segment boundaries."""

from src.tracking.ball_duplicates import deduplicate_candidates
from src.tracking.persistent_ball import PersistentBallTracker


class BallSegmentTracker:
    """Require the persistent tracker's confirmation again after expiry.

    A segment identifies one continuous hypothesis. It never verifies that the
    new hypothesis belongs to the same physical ball as the previous segment.
    """

    def __init__(self, config=None, *, suppress_duplicates=False):
        self.tracker = PersistentBallTracker(config)
        self.suppress_duplicates = suppress_duplicates
        self.segment = 0
        self.active = False

    def update(self, index, timestamp, candidates, image_size, **kwargs):
        if self.tracker.expired or kwargs.get("cut", False):
            self.tracker.reset()
            self.active = False
        if self.suppress_duplicates:
            candidates = deduplicate_candidates(candidates)
        result = self.tracker.update(index, timestamp, candidates, image_size, **kwargs)
        if result["observation"] is not None and not self.active:
            self.segment += 1
            self.active = True
        return {
            **result,
            "ball_id": None,
            "segment_id": self.segment if self.active else None,
            "identity_verified": False,
        }
