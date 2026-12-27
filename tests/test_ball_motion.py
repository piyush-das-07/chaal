"""Ball predictions must not masquerade as observations or cross camera cuts."""

import numpy as np
import pytest

from src.detection.ball_detector import BallCandidate
from src.tracking.ball_motion import ImageBallMotion, annotate_motion_states


def ball(x, y=100, score=.5):
    return BallCandidate((x-2, y-2, x+2, y+2), score)


def test_gap_prediction_and_reacquisition_keep_measurement_coordinates():
    motion = ImageBallMotion()
    assert motion.update(0, [ball(100)], (1000, 500))["state"] == "observed"
    motion.update(1/30, [ball(104)], (1000, 500))
    gap = motion.update(2/30, [], (1000, 500))
    assert gap["observation"] is None and gap["prediction"]["source"] == "constant_velocity_prediction"
    result = motion.update(3/30, [ball(112)], (1000, 500))
    assert result["state"] == "reacquired" and result["observation"]["center_pixels"] == (112, 100)
    assert result["ground_position"] is None


def test_multiple_candidates_do_not_seed_by_highest_confidence():
    result = ImageBallMotion().update(0, [ball(100, score=.99), ball(200)], (1000, 500))
    assert result["state"] == "uncertain_candidate" and result["observation"] is None


def test_near_equal_motion_candidates_are_withheld():
    motion = ImageBallMotion()
    motion.update(0, [ball(100)], (1000, 500))
    result = motion.update(1/30, [ball(99), ball(101, score=.99)], (1000, 500))
    assert result["state"] == "uncertain_candidate" and result["observation"] is None


def test_occlusion_is_only_a_hypothesis_and_lost_state_expires():
    motion = ImageBallMotion(max_gap_seconds=.1)
    motion.update(0, [ball(100)], (1000, 500))
    person = {"bbox_x1": 90, "bbox_y1": 90, "bbox_x2": 120, "bbox_y2": 150}
    result = motion.update(.05, [], (1000, 500), people=[person])
    assert result["state"] == "temporarily_occluded" and result["observation"] is None
    assert motion.update(.2, [], (1000, 500))["state"] == "lost"


def test_camera_cut_drops_old_motion_and_time_order_is_strict():
    motion = ImageBallMotion()
    motion.update(0, [ball(100)], (1000, 500))
    result = motion.update(.03, [], (1000, 500), cut=True)
    assert result["state"] == "lost" and result["prediction"] is None
    with pytest.raises(ValueError):
        motion.update(.03, [], (1000, 500))


def test_camera_compensation_and_invalid_input_preserve_state():
    motion=ImageBallMotion()
    motion.update(0,[ball(100)],(1000,500))
    before=motion.mean.copy()
    with pytest.raises(ValueError):
        motion.update(.03,[],(1000,500),camera_affine=[[0,0,0],[0,0,0]])
    np.testing.assert_allclose(motion.mean,before)
    assert motion.time==0
    result=motion.update(.03,[],(1000,500),camera_affine=[[1,0,10],[0,1,0]])
    assert result['prediction']['center_pixels']==[110.,100.]
    assert np.linalg.eigvalsh(motion.covariance).min()>=0


def test_long_unprocessed_gap_reacquires_without_carrying_a_prediction():
    motion=ImageBallMotion()
    motion.update(0,[ball(100)],(1000,500))
    result=motion.update(1,[ball(800)],(1000,500))
    assert result['state']=='reacquired' and result['prediction'] is None


def test_annotation_stage_preserves_original_selection_and_person_data():
    original={"source":"detection","center_pixels":[500,400]}
    frames=[{"frame":78,"timestamp":2.6,"candidates":[],"ball":original,"players":[{"track_id":7}]}]
    annotate_motion_states(frames,(1000,500))
    assert frames[0]['ball'] is original and frames[0]['players']==[{'track_id':7}]
    assert frames[0]['ball_motion']['observation'] is None
