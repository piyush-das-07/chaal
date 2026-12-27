"""Dense reference metrics must distinguish predictions, unknowns and physical errors."""

import hashlib
import json
from copy import deepcopy

import pytest

from experiments.score_ball_failure_audit import run
from src.evaluation.ball_failure_audit import evaluate_failure_audit, failure_category


def fixture():
    records, labels = [], []
    observation = {"xyxy": [8., 8., 12., 12.], "confidence": .8}
    for i in range(5):
        source = {"window_id": "control", "frame": i, "video_sha256": "a" * 64,
                  "image_sha256": str(i) * 64, "width": 100, "height": 100}
        result = {"observation": deepcopy(observation), "prediction": None,
                  "state": "detected", "reason": "Confirmed actual detector measurement",
                  "ball_id": 1, "candidate_diagnostics": [{"candidate_index": 0, "rejected": None}]}
        records.append(source | {"timestamp": i / 30, "candidates": [deepcopy(observation)],
                                  "methods": {"persistent_raw": result}})
        labels.append(source | {"review_status": "human_verified", "visibility": "visible",
                                "center_pixels": [10., 10.], "occlusion": "none",
                                "reviewed_by": "SOFTWARE_TEST_NOT_ACTUAL_HUMAN_LABELS"})
    return records, labels


def test_predictions_do_not_inflate_recall_and_gaps_create_real_fragments():
    records, labels = fixture()
    for i in (1, 2):
        records[i]["methods"]["persistent_raw"].update(
            observation=None, prediction={"center_pixels": [10., 10.]}, state="predicted")
    original = deepcopy((records, labels))
    result = evaluate_failure_audit(records, labels)
    stats = result["methods"]["persistent_raw"]
    assert stats["visible_ball_recall"] == pytest.approx(.6)
    assert stats["association_accuracy_given_candidate"] == pytest.approx(.6)
    assert stats["prediction_only_scored_frames"] == 2
    assert stats["prediction_only_mean_error_pixels"] == 0
    assert stats["visible_fragmentation"] == 1
    assert stats["longest_correct_continuous_frames"] == 2
    assert stats["reacquisition_episodes"][0]["latency_frames"] == 2
    assert (records, labels) == original


def test_constant_id_does_not_make_a_wrong_object_correct():
    records, labels = fixture()
    records[2]["methods"]["persistent_raw"]["observation"]["xyxy"] = [70, 70, 74, 74]
    result = evaluate_failure_audit(records, labels)
    stats = result["methods"]["persistent_raw"]
    assert stats["correct"] == 4 and stats["wrong_visible_selection"] == 1
    assert result["persistent_verified_outcomes"][2]["failure_category"] == "association_wrong_selection"


def test_sparse_or_assistant_review_cannot_establish_dense_runs():
    records, labels = fixture()
    for i in (1, 2, 3):
        labels[i]["review_status"] = "assistant_visual_review"
    result = evaluate_failure_audit(records, labels)
    assert result["complete_windows"] == []
    assert result["verified_frames"] == 2
    assert result["pending_frames"] == 3
    assert result["methods"]["persistent_raw"]["visible_fragmentation"] is None
    assert result["methods"]["persistent_raw"]["longest_correct_continuous_frames"] is None


def test_negative_false_positive_rate_does_not_count_occlusion_as_absence():
    records, labels = fixture()
    for i in (1, 2):
        labels[i].update(visibility="absent", center_pixels=None)
    records[2]["methods"]["persistent_raw"]["observation"] = None
    labels[3].update(visibility="occluded", center_pixels=None, occlusion="full")
    labels[4].update(visibility="uncertain", center_pixels=None, occlusion="unknown")
    stats = evaluate_failure_audit(records, labels)["methods"]["persistent_raw"]
    assert stats["false_positive_rate_verified_negative"] == pytest.approx(.5)
    assert stats["negative"] == 2 and stats["occluded_unknown_coordinate"] == 1


def test_unreturned_reacquisition_is_censored_not_zero_latency():
    records, labels = fixture()
    labels[1].update(visibility="occluded", center_pixels=None, occlusion="full")
    for i in (2, 3, 4):
        records[i]["methods"]["persistent_raw"]["observation"] = None
    stats = evaluate_failure_audit(records, labels)["methods"]["persistent_raw"]
    assert stats["reacquisition_episodes"][0]["right_censored"]
    assert stats["mean_uncensored_reacquisition_seconds"] is None


def test_reference_validation_and_mechanisms_fail_closed():
    records, labels = fixture()
    records[0]["methods"]["persistent_raw"].update(
        observation=None, reason="Identity horizon expired; explicit reset required")
    assert failure_category(records[0], labels[0], 20) == "reacquisition_expired"
    records[0]["candidates"] = []
    assert failure_category(records[0], labels[0], 20) == "detector_recall"
    labels[1]["image_sha256"] = "foreign"
    with pytest.raises(ValueError, match="mismatch"):
        evaluate_failure_audit(records, labels)


def test_hidden_or_unlocalizable_reference_cannot_be_invented():
    records, labels = fixture()
    labels[0].update(visibility="occluded", occlusion="full")
    with pytest.raises(ValueError, match="invent coordinates"):
        evaluate_failure_audit(records, labels)
    labels[0].update(visibility="visible", center_pixels=None)
    with pytest.raises(ValueError, match="native coordinates"):
        evaluate_failure_audit(records, labels)


def test_cut_does_not_create_cross_shot_reacquisition():
    records, labels = fixture()
    labels[0].update(visibility="occluded", center_pixels=None, occlusion="full")
    records[1]["cut"] = True
    assert evaluate_failure_audit(records, labels)["methods"]["persistent_raw"]["reacquisition_episodes"] == []


def test_window_starting_untracked_has_unknown_recovery_onset():
    records, labels = fixture()
    records[0]["methods"]["persistent_raw"]["observation"] = None
    stats = evaluate_failure_audit(records, labels)["methods"]["persistent_raw"]
    event = stats["reacquisition_episodes"][0]
    assert event["left_censored"] and not event["right_censored"]
    assert event["latency_frames"] is None
    assert event["latency_lower_bound_seconds"] == pytest.approx(1 / 30)
    assert stats["mean_uncensored_reacquisition_seconds"] is None


def test_export_scorer_binds_pack_and_never_overwrites_results(tmp_path):
    records, labels = fixture()
    manifest = tmp_path / "manifest.json"
    frames = tmp_path / "frame_records.json"
    frames.write_text(json.dumps(records), encoding="utf-8")
    manifest.write_text(json.dumps({"schema_version": 1,
        "frame_records_sha256": hashlib.sha256(frames.read_bytes()).hexdigest()}), encoding="utf-8")
    envelope = {"audit_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "frame_records_sha256": hashlib.sha256(frames.read_bytes()).hexdigest(), "items": labels}
    review, output = tmp_path / "review.json", tmp_path / "results.json"
    review.write_text(json.dumps(envelope), encoding="utf-8")
    run(tmp_path, review, output)
    assert json.loads(output.read_bytes())["verified_frames"] == 5
    with pytest.raises(FileExistsError):
        run(tmp_path, review, output)
    envelope["audit_manifest_sha256"] = "foreign"
    review.write_text(json.dumps(envelope), encoding="utf-8")
    with pytest.raises(ValueError, match="Foreign"):
        run(tmp_path, review, tmp_path / "other.json")
    envelope["audit_manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    frames.write_text(json.dumps(records) + "\n", encoding="utf-8")
    envelope["frame_records_sha256"] = hashlib.sha256(frames.read_bytes()).hexdigest()
    review.write_text(json.dumps(envelope), encoding="utf-8")
    with pytest.raises(ValueError, match="Foreign"):
        run(tmp_path, review, tmp_path / "changed_records.json")
