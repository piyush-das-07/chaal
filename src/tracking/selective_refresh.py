"""Causal, experimental detector scheduling. No prediction peeking or label feedback."""

from collections import deque


class ResolutionSchedule:
    """Request a four-frame burst after two weak 640 observations in three probes."""

    def __init__(self):
        self.history = deque(maxlen=3)
        self.remaining = 0

    def request(self, cut=False):
        if cut:
            self.history.clear()
            self.remaining = 0
        if self.remaining:
            self.remaining -= 1
            return 960
        return 640

    def observe_640(self, layer, proximity):
        """Use only instantaneous evidence, never a future-aware path or penalty."""
        scores = sorted(
            (
                p[0]
                for p, risk in zip(layer, proximity, strict=True)
                if risk is None or risk <= 0.5
            ),
            reverse=True,
        )
        weak = not scores or scores[0] < 0.45
        ambiguous = (
            len(scores) > 1 and scores[1] >= 0.25 and scores[0] - scores[1] < 0.15
        )
        self.history.append(weak or ambiguous)
        if sum(self.history) >= 2:
            self.remaining = 4
            self.history.clear()


def schedule(layers, details, cuts):
    policy = ResolutionSchedule()
    choices = []
    for i, (layer, info) in enumerate(zip(layers, details, strict=True)):
        size = policy.request(i in cuts)
        choices.append(size)
        if size == 640:
            policy.observe_640(layer, [d["proximity"] if d else None for d in info])
    return choices
