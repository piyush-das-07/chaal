"""Experimental new-track birth deferral only; raw detections stay untouched."""

import numpy as np
from ultralytics.trackers.bot_sort import BOTSORT


def overlap(a, b, smaller=False):
    area_a = max(0,a[2]-a[0])*max(0,a[3]-a[1])
    area_b = max(0,b[2]-b[0])*max(0,b[3]-b[1])
    shared = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    denominator=min(area_a,area_b) if smaller else area_a+area_b-shared
    return shared/denominator if denominator>0 else 0.


class ConflictBirthBOTSORT(BOTSORT):
    """Defer conflicted new births, never change established-track assignment stages."""

    def __init__(self, args, conflict=.8, support=.5):
        if not 0<conflict<=1 or not 0<support<=1:
            raise ValueError('Overlap thresholds must be in (0,1]')
        self.conflict=conflict;self.support=support
        self.pending=[];self.decisions=[];self.birth_inputs=None
        super().__init__(args)

    def update(self, results, img=None, feats=None):
        self.birth_inputs=np.asarray(results.data.cpu() if hasattr(results.data,'cpu') else results.data).copy()
        return super().update(results,img,feats)

    def _init_new_tracks(self, u_detection, detections, activated, refind=None):
        allowed=[];pending=[]
        for index in u_detection:
            track=detections[index]
            if track.score<self.args.new_track_thresh:
                continue
            source=int(track.idx);row=self.birth_inputs[source]
            conflict=any(j!=source and other[5]!=row[5] and overlap(row,other,True)>=self.conflict
                         for j,other in enumerate(self.birth_inputs))
            matches=[p for p in self.pending if p['frame']==self.frame_id-1 and p['class']==int(row[5])
                     and overlap(p['box'],row)>=self.support]
            # Unique support prevents multiple pending alternatives being called confirmation.
            supported=bool(len(matches)==1 and sum(other.cls==track.cls and overlap(matches[0]['box'],other.xyxy)>=self.support
                for j,other in enumerate(detections) if j in u_detection)==1)
            permit=not conflict or supported
            self.decisions.append({'tracker_frame':self.frame_id,'input_index':source,
                'class':int(row[5]),'box':row[:4].tolist(),'cross_class_conflict':conflict,
                'state':'birth_allowed' if permit else 'tentative_unobserved_track','supported':supported})
            if permit:
                allowed.append(index)
            else:
                pending.append({'frame':self.frame_id,'class':int(row[5]),'box':row[:4].copy()})
        self.pending=pending
        super()._init_new_tracks(allowed,detections,activated,refind)

    def reset(self):
        super().reset()
        self.pending=[]
        self.decisions=[]
