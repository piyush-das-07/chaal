"""Overlap review must respect shot boundaries and preserve original IDs."""

from src.evaluation.player_overlap import overlap_fraction, review_overlaps


def row(track, x, shot=0):
    return {"track_id": track, "tracking_shot": shot,
            "bbox_x1": x, "bbox_y1": 0, "bbox_x2": x+10, "bbox_y2": 20}


def test_overlap_and_following_disappearance_are_review_candidates():
    first, second = row(1,0), row(2,5)
    assert overlap_fraction(first,second) == .5
    result = review_overlaps([{"frame":0,"players":[first,second]}, {"frame":1,"players":[first]}])
    assert result["pairs"][0]["track_ids"] == [1,2]
    assert result["pairs"][0]["events"][1]["event"] == "disappearance_after_overlap"
    assert first["track_id"] == 1


def test_shots_and_disjoint_boxes_do_not_get_linked():
    assert review_overlaps([{"frame":0,"players":[row(1,0),row(2,5,shot=1)]}])["pairs"] == []
    assert overlap_fraction(row(1,0),row(2,20)) == 0


def test_camera_cut_does_not_become_an_occlusion_event():
    result=review_overlaps([{"frame":0,"players":[row(1,0),row(2,5)]},
                           {"frame":1,"players":[row(3,0,shot=1)],"shot_boundary_suspected":True}])
    assert len(result["pairs"][0]["events"])==1
