"""Known synthetic physical-ball paths, not just equality of logical ID values."""

from copy import deepcopy

import numpy as np
import pytest

from src.detection.ball_detector import BallCandidate
from src.tracking.persistent_ball import PersistentBallTracker, pitch_evidence


def ball(x, y=100, score=.8):
    return BallCandidate((x - 2, y - 2, x + 2, y + 2), score)


def initialize(tracker, x=100):
    result = None
    for i in range(3):
        result = tracker.update(i, i / 30, [ball(x + 4 * i)], (1920, 1080))
    assert result["state"] == "detected"
    return result


def test_temporal_initialization_not_id_one_on_every_detection():
    t = PersistentBallTracker()
    assert t.update(0, 0, [ball(100)], (1920, 1080))["ball_id"] is None
    assert t.update(1, 1 / 30, [ball(800)], (1920, 1080))["observation"] is None
    assert t.update(2, 2 / 30, [ball(100)], (1920, 1080))["observation"] is None
    assert t.update(3, 3 / 30, [ball(104)], (1920, 1080))["observation"] is None
    result = t.update(4, 4 / 30, [ball(108)], (1920, 1080))
    assert result["observation"]["center_pixels"] == [108, 100]
    assert result["ball_id"] == 1 and not result["identity_verified"]


def test_follows_known_moving_ball_instead_of_higher_confidence_spare():
    t = PersistentBallTracker()
    initialize(t)
    for i in range(3, 25):
        actual = ball(100 + 4 * i, score=.65)
        distractor = ball(700, score=.99)
        result = t.update(i, i / 30, [distractor, actual], (1920, 1080))
        assert result["observation"]["candidate_index"] == 1
        assert result["observation"]["center_pixels"] == list(actual.center)
    assert 1 <= t.adaptive_scale <= 9
    assert np.linalg.eigvalsh(t.covariance).min() >= -1e-8


def test_gap_occlusion_and_confirmed_recovery_preserve_measurement():
    t = PersistentBallTracker()
    initialize(t)
    gap = t.update(3, .1, [], (1920, 1080), people=[(0, 0, 500, 500)])
    assert gap["state"] == "predicted" and gap["observation"] is None
    assert gap["occlusion_hypothesis"]
    first = t.update(4, 4 / 30, [ball(116)], (1920, 1080))
    assert first["observation"] is None
    result = t.update(5, 5 / 30, [ball(120)], (1920, 1080))
    assert result["state"] == "reacquired"
    assert result["observation"]["center_pixels"] == [120, 100]
    assert result["prediction"] is None and result["ball_id"] == gap["ball_id"]


def test_identity_expiry_does_not_switch_to_a_lone_distant_ball():
    t = PersistentBallTracker()
    initialize(t)
    for i in range(3, 35):
        result = t.update(i, i / 30, [ball(1500, score=.99)], (1920, 1080))
        assert result["observation"] is None
    assert result["state"] == "lost" and result["prediction"] is None
    assert t.expired


def test_stationary_ball_is_not_rejected_as_paint_and_airborne_mask_is_not_a_veto():
    t = PersistentBallTracker()
    for i in range(12):
        candidates = [ball(100)]
        evidence = pitch_evidence(np.zeros((54, 96)), candidates, (1920, 1080),
                                  mask_reliable=True, grounded=[False])
        result = t.update(i, i / 30, candidates, (1920, 1080), evidence=evidence)
        assert result["candidates"][0]["soft_penalty"] == 0
        if i >= 2:
            assert result["state"] == "detected"
    unknown = pitch_evidence(np.zeros((54, 96)), candidates, (1920, 1080), mask_reliable=True)
    result = t.update(12, .4, candidates, (1920, 1080), evidence=unknown)
    assert result["candidates"][0]["soft_penalty"] == 0


def test_grounded_pitch_cue_is_soft_and_unreliable_mask_is_ignored():
    t = PersistentBallTracker()
    for i in range(3):
        result = t.update(i, i / 30, [ball(100)], (1920, 1080),
                          evidence=[{"grounded": True, "pitch_support": 0.}])
    assert result["observation"] is not None
    assert result["candidates"][0]["soft_penalty"] == pytest.approx(.15)
    assert pitch_evidence(None, [ball(100)], (1920, 1080), mask_reliable=False) == [{}]


def test_camera_affine_direction_reliability_and_cut_reset():
    t = PersistentBallTracker()
    initialize(t)
    result = t.update(3, .1, [], (1920, 1080), camera_affine=[[1, 0, 250], [0, 1, 0]],
                      camera_reliable=True)
    assert result["camera_compensated"]
    assert result["prediction"]["center_pixels"][0] == pytest.approx(358)
    epoch = result["identity_epoch"]
    result = t.update(4, 4 / 30, [ball(700)], (1920, 1080), cut=True)
    assert result["ball_id"] is None and result["identity_epoch"] != epoch
    assert result["prediction"] is None


def test_ambiguity_and_skipped_source_frames_cannot_confirm():
    t = PersistentBallTracker()
    for i in range(4):
        result = t.update(i, i / 30, [ball(100), ball(300)], (1920, 1080))
        assert result["observation"] is None
    t = PersistentBallTracker()
    for i in (0, 2, 4):
        assert t.update(i, i / 30, [ball(100)], (1920, 1080))["observation"] is None


def test_invalid_input_does_not_mutate_filter_or_source():
    t = PersistentBallTracker()
    initialize(t)
    before = t.mean.copy()
    candidates = [ball(112)]
    original = deepcopy(candidates)
    with pytest.raises(ValueError, match="camera affine"):
        t.update(3, .1, candidates, (1920, 1080), camera_affine=[[0, 0, 0], [0, 0, 0]])
    np.testing.assert_equal(t.mean, before)
    assert t.index == 2 and candidates == original
    with pytest.raises(ValueError, match="increasing"):
        t.update(2, 2 / 30, [], (1920, 1080))


def test_reacquisition_from_lost_stays_spatially_bounded_and_needs_adjacent_frames():
    t = PersistentBallTracker()
    initialize(t)
    for i in range(3, 11):
        result = t.update(i, i / 30, [], (1920, 1080))
    assert result["state"] == "lost" and result["prediction"] is None
    assert t.update(11, 11 / 30, [ball(124)], (1920, 1080))["observation"] is None
    # A skipped source frame cannot supply consecutive recovery confirmation.
    assert t.update(13, 13 / 30, [ball(128)], (1920, 1080))["observation"] is None
    result = t.update(14, 14 / 30, [ball(132)], (1920, 1080))
    assert result["state"] == "reacquired"
    assert result["observation"]["center_pixels"] == [132, 100]


def test_unreliable_camera_ignored_and_gated_innovation_adapts_process_noise():
    t = PersistentBallTracker()
    initialize(t)
    result = t.update(3, .1, [ball(138)], (1920, 1080),
                      camera_affine=[[1, 0, 250], [0, 1, 0]], camera_reliable=False)
    assert not result["camera_compensated"]
    assert result["observation"]["center_pixels"] == [138, 100]
    assert 1 < result["adaptive_process_scale"] <= 9


def test_tracked_ambiguity_withholds_both_real_measurements():
    t = PersistentBallTracker()
    initialize(t)
    result = t.update(3, .1, [ball(107), ball(109)], (1920, 1080))
    assert result["state"] == "predicted" and result["observation"] is None
