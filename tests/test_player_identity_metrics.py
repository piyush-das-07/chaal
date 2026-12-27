"""Point-label identity measurements distinguish misses from ID switches."""

from experiments.evaluate_player_identity import score


def frame(index, track):
    return {"frame":index,"players":[] if track is None else [{"track_id":track,
             "bbox_x1":0,"bbox_y1":0,"bbox_x2":10,"bbox_y2":20}]}


def test_switch_after_gap_is_distinct_from_missing_detection():
    labels = [{"frame":i,"people":[{"human_id":"A","foot_pixels":[5,20]}]} for i in range(3)]
    result = score(labels,[frame(0,1),frame(1,None),frame(2,2)],20)["counts"]
    assert result["identity_switches_on_matched_points"] == 1
    assert result["matched_gap_recoveries"] == 1
    assert result["unmatched_labelled_observations"] == 1


def test_unlabelled_people_do_not_become_false_positives():
    result = score([{"frame":0,"people":[]}],[frame(0,1)],20)
    assert result["counts"] == {}
