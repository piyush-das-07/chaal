"""ROI measurements must rebase correctly and global recovery must remain possible."""

import numpy as np

from src.detection.adaptive_ball_search import AdaptiveBallSearch
from src.detection.ball_detector import BallCandidate


class Detector:
    def __init__(self, empty_roi=False):
        self.shapes=[]
        self.empty_roi=empty_roi

    def detect(self,image):
        height,width=image.shape[:2]
        self.shapes.append((width,height))
        if self.empty_roi and width<1000:
            return []
        x,y=width/2,height/2
        return [BallCandidate((x-2,y-2,x+2,y+2),.8)]


def test_roi_rebases_real_candidate_and_periodically_returns_to_full_frame():
    detector=Detector()
    search=AdaptiveBallSearch(detector,30,full_interval=2)
    image=np.zeros((500,1000,3),np.uint8)
    assert search.detect(image)[0].center==(500,250)
    result=search.detect(image)[0]
    assert result.center==(500,250) and result.detector_source.endswith('/ROI')
    assert search.last_search['mode']=='ROI'
    search.detect(image)
    assert detector.shapes[0]==detector.shapes[-1]==(1000,500)


def test_failed_roi_searches_full_view_in_same_frame_and_cut_resets():
    detector=Detector(empty_roi=True)
    search=AdaptiveBallSearch(detector,30)
    image=np.zeros((500,1000,3),np.uint8)
    search.detect(image)
    search.detect(image)
    assert len(detector.shapes)==3 and detector.shapes[-1]==(1000,500)
    search.reset()
    search.detect(image)
    assert search.last_search['mode']=='full_frame'
