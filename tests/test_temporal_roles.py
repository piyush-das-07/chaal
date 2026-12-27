"""Sparse roles must preserve track geometry and expose propagated evidence."""

import hashlib
import json

import numpy as np
import pytest

from src.teams.temporal_roles import RoleBackend, TemporalPersonRoles


class Backend:
    def __init__(self):
        self.calls = 0

    def predict(self, image):
        self.calls += 1
        return {"classes": {0: "referee"}, "predictions": [
            {"class_id": 0, "confidence": .9, "xyxy": [0, 0, 10, 20]}]}


def row(track=4, shot=0):
    return {"track_id": track, "tracking_shot": shot,
            "bbox_x1": 0, "bbox_y1": 0, "bbox_x2": 10, "bbox_y2": 20,
            "foot_x": 5, "foot_y": 19, "pitch_x": None, "pitch_y": None}


def test_sparse_roles_leave_boxes_ids_and_positions_intact():
    backend = Backend()
    roles = TemporalPersonRoles(backend, interval=3)
    image = np.zeros((30, 30, 3), np.uint8)
    first = row()
    roles.annotate(image, [first], 0)
    next_row = row()
    before = next_row.copy()
    roles.annotate(image, [next_row], 1)
    assert all(next_row[key] == value for key, value in before.items())
    assert next_row["role"] == "REFEREE" and next_row["role_reference_frame"] == 0
    assert next_row["role_source"] == "temporal_propagation_unvalidated"
    assert backend.calls == 1
    roles.annotate(image, [row()], 3)
    assert backend.calls == 2


def test_reacquired_identity_or_changed_shot_requires_fresh_evidence():
    backend = Backend()
    roles = TemporalPersonRoles(backend)
    image = np.zeros((30, 30, 3), np.uint8)
    roles.annotate(image, [row()], 0)
    roles.annotate(image, [], 1)
    roles.annotate(image, [row()], 2)
    roles.annotate(image, [row(shot=1)], 3)
    assert backend.calls == 3


def test_content_cache_needs_no_model(tmp_path):
    weights = tmp_path / "fixture.pt"
    weights.write_bytes(b"fixture, not executable weights")
    backend = RoleBackend(weights, tmp_path)
    image = np.zeros((10, 10, 3), np.uint8)
    digest = hashlib.sha256(image.tobytes()).hexdigest()
    record = {"image_sha256": digest, "weights_sha256": backend.identity, "image_size": 640,
              "native_shape": [10, 10, 3], "confidence_threshold": .10,
              "classes": {0: "referee"}, "predictions": []}
    target = tmp_path / f"{digest}_10x10_{backend.identity}_roles640_v1.json"
    target.write_text(json.dumps(record))
    assert backend.predict(image) == json.loads(json.dumps(record))
    assert backend.model is None and backend.cache_hits == 1


def test_unknown_roles_retry_before_routine_interval():
    backend = Backend()
    backend.predict = lambda image: {"classes": {0: "player"}, "predictions": []}
    roles = TemporalPersonRoles(backend, interval=10, uncertain_interval=3)
    image = np.zeros((30, 30, 3), np.uint8)
    for index in range(3):
        roles.annotate(image, [row()], index)
    assert roles.last_refresh == 0
    roles.annotate(image, [row()], 3)
    assert roles.last_refresh == 3


def test_roles_reject_nonchronological_source_frames():
    roles = TemporalPersonRoles(Backend())
    image = np.zeros((30, 30, 3), np.uint8)
    roles.annotate(image, [row()], 2)
    with pytest.raises(ValueError, match="increasing"):
        roles.annotate(image, [row()], 1)


def test_cached_native_shape_mismatch_is_rejected(tmp_path):
    weights = tmp_path / "fixture.pt"
    weights.write_bytes(b"fixture, not executable weights")
    backend = RoleBackend(weights, tmp_path)
    image = np.zeros((10, 10, 3), np.uint8)
    digest = hashlib.sha256(image.tobytes()).hexdigest()
    record = {"image_sha256": digest, "weights_sha256": backend.identity, "image_size": 640,
              "native_shape": [5, 20, 3], "confidence_threshold": .10}
    (tmp_path / f"{digest}_10x10_{backend.identity}_roles640_v1.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="provenance"):
        backend.predict(image)
    assert backend.model is None
