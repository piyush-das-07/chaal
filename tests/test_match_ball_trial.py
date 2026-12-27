import pytest

from experiments.score_match_ball_trial import evaluate


def test_counts_one_match_and_scores_empty_frames():
    items = [
        {
            "video_sha256": "sample",
            "frame": i,
            "candidates": {"detector": {"peaks": [[0.6, 2, 2], [0.4, 4, 4]]}},
        }
        for i in range(3)
    ]
    reviews = [
        {
            "video_sha256": "sample",
            "frame": i,
            "reviewed": True,
            "visibility": state,
            "center_pixels": [2, 2] if i == 0 else None,
        }
        for i, state in enumerate(("visible", "absent", "uncertain"))
    ]
    scores = evaluate(items, reviews)["detector"]
    assert (scores["recall"], scores["precision"], scores["fp_per_frame"]) == (
        1,
        0.25,
        1.5,
    )
    with pytest.raises(ValueError):
        evaluate(items, reviews[:-1])
