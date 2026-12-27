"""Lifecycle experiment must preserve established associations and native inputs."""

from types import SimpleNamespace

import numpy as np
from ultralytics.engine.results import Boxes

from src.tracking.conflict_birth import ConflictBirthBOTSORT


def tracker():
    return ConflictBirthBOTSORT(SimpleNamespace(track_high_thresh=.25,track_low_thresh=.1,
        new_track_thresh=.25,track_buffer=120,match_thresh=.8,fuse_score=True,
        gmc_method=None,with_reid=False,proximity_thresh=.5,appearance_thresh=.8))


def update(t,rows):
    values=np.array(rows,dtype=np.float32).reshape(-1,6)
    original=values.copy()
    result=t.update(Boxes(values,(100,100)),None)
    np.testing.assert_array_equal(values,original)
    return result


def test_new_conflict_deferred_but_established_measurement_retained():
    t=tracker()
    established=[10,10,20,30,.9,2]
    assert len(update(t,[established]))==1
    active=update(t,[established,[10,10,20,30,.7,3]])
    assert len(active)==1 and int(active[0][4])==1
    assert t.decisions[-1]['state']=='tentative_unobserved_track'
    update(t,[established,[10,10,20,30,.7,3]])
    assert t.decisions[-1]['supported']


def test_reset_and_missing_frame_cannot_reuse_support():
    t=tracker();pair=[[10,10,20,30,.9,2],[10,10,20,30,.7,3]]
    update(t,pair)
    update(t,[])
    update(t,pair)
    assert not any(d['supported'] for d in t.decisions if d['tracker_frame']==3)
    t.reset();update(t,pair)
    assert not any(d['supported'] for d in t.decisions)


def test_ambiguous_previous_candidates_do_not_confirm_new_birth():
    t=tracker()
    pair=[[10,10,20,30,.9,2],[11,10,21,30,.8,2],[10,10,20,30,.7,3]]
    update(t,pair);update(t,pair)
    assert not any(d['supported'] for d in t.decisions if d['class']==2)


def test_clear_new_detection_keeps_normal_tracker_confirmation():
    t=tracker()
    values=[[10,10,20,30,.9,2]]
    assert len(update(t,values))==1
    assert t.decisions[0]['state']=='birth_allowed'
