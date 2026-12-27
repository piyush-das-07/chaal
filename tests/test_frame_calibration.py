"""Synthetic contract checks never count as real-footage landmark validation."""

import hashlib
import json

import numpy as np
import pytest

from src.calibration.frame_contract import (
    CONVENTION,
    candidate_record,
    transform,
    validate_record,
)
from src.calibration.frame_store import CalibrationStore
from tests.test_tactical import repository


def example(video=None, frame=0):
    geometry = {"sport": "football", "length": 105.0, "width": 68.0}
    h = [[0.1, 0, -5], [0, 0.1, -3], [0, 0, 1]]
    record = candidate_record(
        source_sha256=hashlib.sha256(video.read_bytes()).hexdigest()
        if video
        else "a" * 64,
        frame=frame,
        timestamp=frame / 30,
        image_size=[100, 80],
        geometry=geometry,
        matrix=h,
        method="synthetic",
        reference_frame=0,
        shot=0,
        frame_sha256="b" * 64,
        provenance={"kind": "synthetic-test"},
        fit_annotation_ids=["fit-only"],
    )
    image = [[10, 10], [85, 10], [85, 65], [10, 65]]
    pitch = transform(image, h).tolist()
    review = {
        k: record[k]
        for k in ("source_sha256", "frame", "frame_sha256", "image_size", "geometry")
    }
    review.update(
        confirmed=True,
        reviewer="synthetic-test",
        points=[
            {
                "annotation_id": f"heldout-{i}",
                "usage": "evaluation",
                "confirmed": True,
                "image": p,
                "pitch": q,
            }
            for i, (p, q) in enumerate(zip(image, pitch, strict=True))
        ],
    )
    return record, review


def test_independent_errors_and_rejection_of_fit_labels():
    record, review = example()
    result = validate_record(record, review)
    assert result["accepted"]
    assert result["max_error_metres"] < 1e-10
    assert result["max_error_pixels"] < 1e-10
    review["points"][0]["annotation_id"] = "fit-only"
    assert not validate_record(record, review)["accepted"]


@pytest.mark.parametrize(
    "field,value",
    [("frame", 1), ("image_size", [200, 80]), ("source_sha256", "c" * 64)],
)
def test_wrong_review_identity(field, value):
    record, review = example()
    review[field] = value
    assert not validate_record(record, review)["accepted"]


def test_pending_sparse_bad_geometry_and_bad_inverse_rejected():
    record, review = example()
    assert not validate_record(record, None)["accepted"]
    review["confirmed"] = False
    assert not validate_record(record, review)["accepted"]
    review["confirmed"] = True
    review["points"][0]["pitch"][0] += 3
    assert not validate_record(record, review)["accepted"]
    record, review = example()
    record["pitch_to_image"][0][2] += 50
    assert not validate_record(record, review)["accepted"]
    record, review = example()
    record["cut"] = True
    assert not validate_record(record, review)["accepted"]


def test_projection_composition_and_camera_pan():
    old = np.array([[0.1, 0, -5], [0, 0.1, -3], [0, 0, 1]])
    current_to_reference = np.array([[1, 0, -20], [0, 1, -10], [0, 0, 1]])
    moved = old @ current_to_reference
    assert np.allclose(transform([[40, 40]], moved), transform([[20, 30]], old))
    assert transform([[0, 0], [2, 0]], [[1, 0, 0], [0, 1, 0], [1, 0, -1]]) is None
    assert np.allclose(
        transform([[40, 40]], moved * 1e-12), transform([[40, 40]], moved)
    )


def test_futsal_convention_and_sparse_review():
    record, review = example()
    record["geometry"] = review["geometry"] = {
        "sport": "futsal",
        "length": 40,
        "width": 20,
    }
    assert validate_record(record, review)["accepted"]
    review["points"].pop()
    assert not validate_record(record, review)["accepted"]


def test_sidecar_binds_source_and_reprojects_feet(tmp_path):
    repo = repository(tmp_path)
    video = repo.library.matches["demo"]["video"]
    record, review = example(video)
    path = tmp_path / "data/tactical/calibration/demo.json"
    path.parent.mkdir(parents=True)
    data = {
        "schema_version": 2,
        "coordinate_convention": CONVENTION,
        "source_sha256": record["source_sha256"],
        "records": {"0": record},
        "reviews": {"0": review},
    }
    path.write_text(json.dumps(data))
    result = repo.analyze("demo", 0)
    assert result["source"]["calibration"]["projection_available"]
    point = result["source"]["players"][0]
    assert point["pitch_x"] == pytest.approx(-3.5)
    assert point["saved_pitch"] == [-10, -5]
    assert result["source"]["players"][0]["track_id"] == 1
    data["reviews"]["0"]["confirmed"] = False
    path.write_text(json.dumps(data))
    result = repo.analyze("demo", 0)
    assert not result["source"]["calibration"]["projection_available"]
    assert result["metrics"]["accepted_players"] == 0
    data["reviews"]["0"]["confirmed"] = True
    data["records"]["0"]["timestamp"] = 0.5
    path.write_text(json.dumps(data))
    store = CalibrationStore(tmp_path)
    assert not store.get(
        "demo", 0, video, {"width": 100, "height": 80, "fps": 30}, repo.geometry("demo")
    )["accepted"]


def test_materialization_never_promotes_pending_or_overwrites(tmp_path):
    from experiments.materialize_calibration import materialize

    record, review = example()
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "demo_candidates.json").write_text(
        json.dumps(
            {
                "source_sha256": record["source_sha256"],
                "frames": [{"frame": 0, "candidates": {"fixed": record}}],
            }
        )
    )
    reviewed = tmp_path / "review.json"
    review["confirmed"] = False
    reviewed.write_text(json.dumps({"frames": [{"clip": "demo", **review}]}))
    output = tmp_path / "calibration.json"
    with pytest.raises(ValueError):
        materialize(pack, reviewed, "demo", "fixed", output)
    assert not output.exists()
    review["confirmed"] = True
    reviewed.write_text(json.dumps({"frames": [{"clip": "demo", **review}]}))
    assert materialize(pack, reviewed, "demo", "fixed", output)["accepted_frames"] == [
        "0"
    ]
    with pytest.raises(FileExistsError):
        materialize(pack, reviewed, "demo", "fixed", output)


def test_runtime_journal_saves_actual_matrix_without_changing_rows(tmp_path):
    from types import SimpleNamespace

    from src.calibration.calibration_pipeline import FrameCalibrationResult
    from src.calibration.frame_journal import CalibrationJournal
    from src.tracking.map_player_clip import map_observations

    video = tmp_path / "source.mp4"
    video.write_bytes(b"synthetic-source-identity")
    result = FrameCalibrationResult(
        True,
        np.array([[1.0, 2.0]]),
        np.array([True]),
        1.0,
        "test",
        "synthetic",
        np.eye(3),
    )
    pipeline = SimpleNamespace(
        reference_calibrated=True,
        map_frame_points=lambda image, points: result,
        tracking_shot=2,
        tracking_cut=False,
        reference_frame_index=7,
    )
    image = np.zeros((80, 100, 3), np.uint8)
    args = (pipeline, image, [[10, 10, 20, 30]], [4], [0.9], 8, 30)
    before = map_observations(*args)
    writer = CalibrationJournal(
        tmp_path / "journal", video, {"sport": "football", "length": 105, "width": 68}
    )
    after = map_observations(*args, calibration_sink=writer)
    assert before == after
    saved = json.loads((tmp_path / "journal/000008.json").read_bytes())
    assert saved["image_to_pitch"] == np.eye(3).tolist()
    assert saved["status"] == "estimated"
    assert saved["reference_frame"] == 7 and saved["shot"] == 2
