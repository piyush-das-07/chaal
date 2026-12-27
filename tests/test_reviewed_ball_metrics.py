"""Uncertain, foreign-video and unprocessed frames cannot become metric evidence."""

from src.detection.ball_detector import BallCandidate
from src.evaluation.ball_metrics import (
    compare_reviewed_ball_methods,
    score_reviewed_ball_labels,
)


def label(index, visibility="visible", sha="source"):
    return {"frame": index, "visibility": visibility, "video_sha256": sha,
            "reviewed": True, "width": 100, "height": 100,
            "center_pixels": [10,10] if visibility == "visible" else None}


def test_unknown_and_unprocessed_are_excluded_not_counted_as_absence():
    candidate = BallCandidate((8,8,12,12), .9)
    result = score_reviewed_ball_labels([label(0), label(1,"absent"), label(2,"occluded"),
        label(3), label(4,sha="foreign")], {0:[candidate],1:[candidate],2:[candidate]}, "source", 4)
    assert result["true_positives"] == 1 and result["false_positives"] == 1
    assert result["false_negatives"] == 0 and result["F1"] == 2/3
    assert result["mean_matched_localization_error_pixels"] == 0
    assert result["excluded_frames"] == {2:"occluded",3:"unprocessed_by_method"}


def test_no_labels_means_unavailable_metrics():
    result = score_reviewed_ball_labels([],{},"source",4)
    assert result["F1"] is None and result["precision"] is None


def test_method_comparison_uses_identical_processed_frame_partition():
    methods={"first":{0:[],1:[]},"second":{1:[],2:[]}}
    result=compare_reviewed_ball_methods([label(0),label(1),label(2)],methods,"source",4)
    assert result["common_processed_frames"] == [1]
    assert all(value["labelled_frames"]==1 for value in result["methods"].values())
