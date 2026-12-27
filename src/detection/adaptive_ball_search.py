"""Experimental ROI search with mandatory global recovery and raw measurements."""

from copy import deepcopy
from dataclasses import asdict, replace
from math import ceil, isfinite, sqrt

import numpy as np

from src.tracking.ball_motion import ImageBallMotion


class AdaptiveBallSearch:
    """Use an unvalidated search hypothesis only to allocate detector work.

    Internal motion seeds are not accepted ball observations. Returned candidates
    always originate from actual detector calls; confirmation is still separate.
    A lost/ambiguous search, failed ROI, cut or periodic deadline forces full view.
    """

    def __init__(self, detector, fps, full_interval=15, minimum_radius=96):
        if not isfinite(fps) or fps <= 0 or full_interval < 1 or minimum_radius < 1:
            raise ValueError("Use positive timing and search parameters.")
        self.detector, self.fps = detector, fps
        self.full_interval, self.minimum_radius = full_interval, minimum_radius
        self.reset()

    def reset(self):
        self.motion = ImageBallMotion()
        self.index, self.last_full = -1, None
        self.force_full = True
        self.last_search = {}

    def detect(self, image):
        self.index += 1
        timestamp = self.index / self.fps
        height,width = image.shape[:2]
        # Peek by copying four means and a 4x4 covariance, without advancing live state twice.
        proposal = deepcopy(self.motion).update(timestamp,[],(width,height))["prediction"]
        periodic = self.last_full is None or self.index-self.last_full >= self.full_interval
        full = self.force_full or periodic or proposal is None
        roi = None
        roi_candidates = []
        roi_attempted = False
        if not full:
            x,y = proposal["center_pixels"]
            variance = max(np.linalg.eigvalsh(proposal["covariance_pixels_squared"]))
            radius = max(self.minimum_radius, ceil(3*sqrt(max(0,variance))))
            roi = [max(0,int(x-radius)), max(0,int(y-radius)),
                   min(width,int(x+radius)), min(height,int(y+radius))]
            a,b,c,d = roi
            if c <= a or d <= b or (c-a)*(d-b) > .6*width*height:
                full = True
            else:
                roi_attempted = True
                roi_candidates = [replace(candidate,
                    xyxy=(candidate.xyxy[0]+a,candidate.xyxy[1]+b,
                          candidate.xyxy[2]+a,candidate.xyxy[3]+b),
                    detector_source=candidate.detector_source+"/ROI")
                    for candidate in self.detector.detect(image[b:d,a:c])]
                trial = deepcopy(self.motion).update(timestamp,roi_candidates,(width,height))
                full = trial["observation"] is None
        if full:
            candidates = self.detector.detect(image)
            self.last_full = self.index
        else:
            candidates = roi_candidates
        search_state = self.motion.update(timestamp,candidates,(width,height))
        self.force_full = search_state["observation"] is None
        self.last_search = {"mode": "full_frame" if full else "ROI", "periodic_full_due": periodic,
                            "roi_attempted": roi_attempted,
                            "roi_native_xyxy": roi, "roi_candidates": [asdict(row) for row in roi_candidates],
                            "search_state": search_state["state"],
                            "status": "Unvalidated search allocation, not accepted ball truth."}
        return candidates
