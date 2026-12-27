"""Shot scope, missing confidence, span and competing boxes have distinct meanings."""

import pytest

from src.evaluation.player_observability import aggregate_track_observability


def row(shot=0,score=None,role='OUTFIELD_PLAYER',identity=1):
    return {'shot':shot,'id':identity,'score':score,'role':role,'box':[20,20,30,40],'overlap':0.}


def test_sample_count_is_not_continuous_duration_and_shots_are_separate():
    frames=[{'frame':0,'players':[row()]},{'frame':9,'players':[row()]},{'frame':10,'players':[row(shot=1,score=.8)]}]
    a,b=aggregate_track_observability(frames,10,100,100)
    assert a['n']==2 and a['span_frames']==10 and a['sample_seconds']==.2 and a['span_seconds']==1
    assert a['mean_score'] is None and a['score_missing']==2
    assert b['n']==1 and b['mean_score']==.8


def test_cross_role_overlap_is_only_a_proxy():
    rows=aggregate_track_observability([{'frame':0,'players':[row(),row(role='REFEREE',identity=2)]}],30,100,100)
    assert all(t['cross_role_overlap_n']==1 for t in rows)
    with pytest.raises(ValueError):
        aggregate_track_observability([{'frame':0,'players':[row(),row()]}],30,100,100)


def test_unknown_score_is_not_zero_and_empty_intermediate_frame_retains_span():
    f=[{'frame':0,'players':[row(score=float('nan'))]}, {'frame':1,'players':[]},
       {'frame':2,'players':[row(score=.4)]}]
    result=aggregate_track_observability(f,30,100,100)[0]
    assert result['mean_score']==.4 and result['score_missing']==1
    assert result['n']==2 and result['span_frames']==3
    assert result['observed_span_fraction']==pytest.approx(2/3)


def test_same_integer_id_is_separate_when_shot_differs_and_bad_timebase_rejects():
    result=aggregate_track_observability([{'frame':0,'players':[row(),row(shot=1)]}],30,100,100)
    assert len(result)==2
    with pytest.raises(ValueError):
        aggregate_track_observability([],0,100,100)
    with pytest.raises(ValueError):
        aggregate_track_observability([{'frame':1,'players':[]},{'frame':0,'players':[]}],30,100,100)


@pytest.mark.parametrize('box', [[0,0,0,2],[0,2,3,1],[0,0,float('nan'),2],[0,0,float('inf'),2],[0,0,3]])
def test_invalid_box_geometry_rejected(box):
    p=row();p['box']=box
    with pytest.raises(ValueError):
        aggregate_track_observability([{'frame':0,'players':[p]}],30,100,100)


@pytest.mark.parametrize('index', [-1,1.2,True])
def test_invalid_frame_indices_rejected(index):
    with pytest.raises(ValueError):
        aggregate_track_observability([{'frame':index,'players':[]}],30,100,100)


@pytest.mark.parametrize('width', [float('nan'),float('inf'),0,-2])
def test_invalid_dimensions_rejected(width):
    with pytest.raises(ValueError):
        aggregate_track_observability([],30,width,100)
