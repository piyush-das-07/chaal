"""Annotation admission must preserve labels and never infer training negatives."""

from copy import deepcopy

import pytest

from src.evaluation.ball_training_annotations import audit_ball_frame_labels


def frame(**changes):
    return {
        "source_sha256": "a" * 64,
        "frame_index": 0,
        "width": 1920,
        "height": 1080,
        "review_status": "human_verified",
        "reviewed_by": "SOFTWARE_FIXTURE_NOT_HUMAN_EVIDENCE",
        "label_format": "native_ball_xyxy",
        "state": "boxes",
        "boxes": [[120.5, 220, 124, 225.5]],
    } | changes


def test_native_edges_and_explicit_empty_frames_without_mutation():
    rows = [frame(boxes=[[0, 0, 1920, 1080]]), frame(frame_index=1, state="reviewed_empty", boxes=[])]
    original = deepcopy(rows)
    assert audit_ball_frame_labels(rows)["valid_indices"] == [0, 1]
    assert rows == original


@pytest.mark.parametrize("changes", [
    {"boxes": None}, {"boxes": []}, {"boxes": [[100, 200]]},
    {"label_format": "point"}, {"state": None},
    {"state": "reviewed_empty"}, {"review_status": "automatic_unverified"},
    {"reviewed_by": " "}, {"width": True}, {"frame_index": -1},
    {"source_sha256": "unknown"}, {"boxes": [[0, 0, float("nan"), 2]]},
    {"boxes": [[0, 0, True, 2]]}, {"boxes": [[0, 0, 1921, 3]]},
    {"boxes": [[2, 2, 2, 3]]}, {"boxes": [[3, 2, 2, 3]]},
    {"boxes": [[-1, 0, 2, 3]]}, {"boxes": [[0, 0, float("inf"), 3]]},
])
def test_unsafe_annotation_is_not_a_training_example(changes):
    assert not audit_ball_frame_labels([frame(**changes)])["valid_indices"]


def test_duplicate_conflicts_and_malformed_records_fail_closed():
    rows = [frame(), frame(state="reviewed_empty", boxes=[]), None, {"frame_index": []}]
    report = audit_ball_frame_labels(rows)
    assert not report["valid_indices"]
    assert report["blocker_counts"]["duplicate_source_frame"] == 2
