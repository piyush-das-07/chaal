"""Experimental high-threshold initialization and low-threshold continuity."""

from math import dist


class DualThresholdBall:
    """Require two unique consecutive high candidates; recover with the same rule.

    Full-frame search is supplied by the caller. This image-space hypothesis is
    neither possession evidence nor verified active-ball identity. No interpolation.
    """

    def __init__(self, high=.1, low=.05, radius=50., max_gap=3):
        if not 0 < low <= high <= 1 or radius <= 0 or max_gap < 0:
            raise ValueError("Invalid thresholds or association settings")
        self.high,self.low,self.radius,self.max_gap = high,low,radius,max_gap
        self.reset()

    def reset(self):
        self.last = self.pending = self.index = None
        self.ever = False

    def update(self,index,candidates):
        if self.index is not None and index <= self.index:
            raise ValueError("Use increasing frames")
        self.index = index
        if self.last is not None and index-self.last[0] > self.max_gap+1:
            self.last = None
        if self.last is not None:
            nearby = [c for c in candidates if c.confidence >= self.low and
                      dist(c.center,self.last[1].center) <= self.radius*(index-self.last[0])]
            if len(nearby) == 1:
                state = "observed" if index-self.last[0] == 1 else "reacquired"
                self.last = (index,nearby[0])
                return nearby[0],state
            return None,"uncertain" if nearby else "lost"
        high = [c for c in candidates if c.confidence >= self.high]
        if len(high) == 1:
            if (self.pending is not None and index-self.pending[0] == 1 and
                    dist(high[0].center,self.pending[1].center) <= self.radius):
                state = "reacquired" if self.ever else "observed"
                self.last, self.pending, self.ever = (index,high[0]),None,True
                return high[0],state
            self.pending = (index,high[0])
        else:
            self.pending = None
        return None,"uncertain" if candidates else "lost"
