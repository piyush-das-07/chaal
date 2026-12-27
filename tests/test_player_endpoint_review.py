"""Review files must bind to frozen source frames and preserve uncertain labels."""

import hashlib
import json

import pytest

from src.evaluation.player_endpoint_review import prediction_digest, validate_judgements


def fixture():
    manifest = json.dumps({"source_sha256": "source", "samples": [{"sample_id": "a", "frames": [2,3]}, {"sample_id": "b", "frames": [9,10]}]}).encode()
    payload = {"schema_version": 1, "manifest_sha256": hashlib.sha256(manifest).hexdigest(), "source_sha256": "source", "labels": [{"sample_id": "a", "frames": [2,3], "decision": "same"}, {"sample_id": "b", "frames": [9,10], "decision": "uncertain"}]}
    predictions = [{"sample_id": key, "proposal": {"from": [1,frames[0]], "to": [2,frames[1]], "guard_allows": allows}} for key,frames,allows in [("a",[2,3],True),("b",[9,10],False)]]
    obj = json.loads(manifest)
    obj["schema_version"] = 2
    obj["frozen_predictions_sha256"] = prediction_digest(predictions)
    manifest = json.dumps(obj).encode()
    payload["schema_version"] = 2
    payload["manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
    return manifest,payload,predictions


def test_uncertain_is_not_negative_and_withheld_is_not_predicted_different():
    result = validate_judgements(*fixture())
    assert result["allowed_agreement"] == 1
    assert result["counts"]["withheld"]["uncertain"] == 1


@pytest.mark.parametrize("kind", ["manifest", "source", "frames", "duplicate", "unreviewed", "prediction"])
def test_tampering_and_incomplete_reviews_are_rejected(kind):
    manifest,payload,predictions = fixture()
    if kind == "manifest":
        payload["manifest_sha256"] = "other"
    elif kind == "source":
        payload["source_sha256"] = "other"
    elif kind == "frames":
        payload["labels"][0]["frames"] = [0,1]
    elif kind == "duplicate":
        payload["labels"][1] = payload["labels"][0]
    elif kind == "unreviewed":
        payload["labels"][0]["decision"] = "unreviewed"
    else:
        predictions[0]["proposal"]["from"][1] = 99
    with pytest.raises(ValueError):
        validate_judgements(manifest,payload,predictions)


@pytest.mark.parametrize("mutation", ["guard", "identity", "boolean"])
def test_same_frame_prediction_changes_cannot_change_metrics(mutation):
    manifest, payload, predictions = fixture()
    if mutation == "guard":
        predictions[0]["proposal"]["guard_allows"] = False
    elif mutation == "identity":
        predictions[0]["proposal"]["from"][0] = 999
    else:
        predictions[0]["proposal"]["guard_allows"] = 1
    with pytest.raises(ValueError):
        validate_judgements(manifest, payload, predictions)


@pytest.mark.parametrize("mutation", ["duplicate", "empty", "incomplete", "legacy"])
def test_manifest_integrity(mutation):
    manifest, payload, predictions = fixture()
    obj = json.loads(manifest)
    if mutation == "duplicate":
        obj["samples"][1] = obj["samples"][0]
    elif mutation == "empty":
        obj["samples"] = []
    elif mutation == "incomplete":
        del obj["samples"][0]["frames"]
    else:
        obj["schema_version"] = 1
    manifest = json.dumps(obj).encode()
    payload["manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
    with pytest.raises(ValueError):
        validate_judgements(manifest, payload, predictions)
