"""Native-image overlapping tile inference with traceable measurements."""

from dataclasses import replace
from math import isfinite


def origins(length, size, overlap):
    if size < 1 or not 0 <= overlap < 1 or not isfinite(overlap):
        raise ValueError("Use positive tile size and overlap in [0,1).")
    last = max(0, length-size)
    return sorted({*range(0,last+1,max(1,int(size*(1-overlap)))),last})


class TiledBallDetector:
    """Preserve raw tile detections; suppress duplicate boxes only by IoU.

    Returned boxes are actual translated measurements, never averaged positions.
    Both suppressed measurements and crop origins remain available for auditing.
    """

    def __init__(self, detector, tile_size=960, overlap=.2, duplicate_iou=.5):
        origins(1,tile_size,overlap)
        if not 0 < duplicate_iou <= 1:
            raise ValueError("Duplicate IoU must be in (0,1].")
        self.detector, self.tile_size, self.overlap = detector,tile_size,overlap
        self.duplicate_iou = duplicate_iou

    def detect(self, image):
        height,width = image.shape[:2]
        raw, crops = [], []
        for y in origins(height,self.tile_size,self.overlap):
            for x in origins(width,self.tile_size,self.overlap):
                crops.append([x,y,min(width,x+self.tile_size),min(height,y+self.tile_size)])
                for candidate in self.detector.detect(image[y:y+self.tile_size,x:x+self.tile_size]):
                    a,b,c,d = candidate.xyxy
                    raw.append(replace(candidate,xyxy=(a+x,b+y,c+x,d+y),
                                       detector_source=f"{candidate.detector_source}/tile:{x},{y}"))
        selected = []
        for candidate in sorted(raw,key=lambda c:c.confidence,reverse=True):
            a,b,c,d = candidate.xyxy
            duplicate = False
            for other in selected:
                x,y,z,w = other.xyxy
                intersection = max(0,min(c,z)-max(a,x))*max(0,min(d,w)-max(b,y))
                union = (c-a)*(d-b)+(z-x)*(w-y)-intersection
                if union > 0 and intersection/union >= self.duplicate_iou:
                    duplicate = True
                    break
            if not duplicate:
                selected.append(candidate)
        self.raw_candidates, self.crop_bounds = raw,crops
        return selected
