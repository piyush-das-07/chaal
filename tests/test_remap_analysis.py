"""Verify cached remapping preserves evidence and rejects incompatible references."""

import json

import pytest

from src.calibration.homography import HomographyTransformer
from src.calibration.remap_analysis import remap


def test_degenerate_points_do_not_replace_existing_fit():
    transformer = HomographyTransformer()
    corners = [[0, 0], [1, 0], [0, 1], [1, 1]]
    transformer.calibrate(corners, corners)
    matrix = transformer.matrix.copy()
    with pytest.raises(ValueError, match="non-collinear"):
        transformer.calibrate([[0, 0], [1, 0], [2, 0], [3, 0]], corners)
    assert (transformer.matrix == matrix).all()


def test_reference_from_another_video_is_rejected_before_any_output(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({"source_video": "first.mp4"}))
    (run / "observations.json").write_text(json.dumps({"frames": []}))
    reference = tmp_path / "ref.json"
    reference.write_text(json.dumps({"video": "second.mp4"}))
    output = tmp_path / "remapped"
    with pytest.raises(ValueError, match="exact source video"):
        remap(run, reference, output)
    assert not output.exists()
