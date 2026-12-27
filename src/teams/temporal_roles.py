"""Sparse semantic roles attached to existing person tracks, without replacing boxes."""

import hashlib
import json
from pathlib import Path

from src.teams.person_roles import person_classes, role_prediction


class RoleBackend:
    """Content-addressed local predictions; models load only on cache misses."""

    def __init__(self, weights, cache, device="cpu"):
        self.weights, self.cache, self.device = Path(weights), Path(cache), device
        if not self.weights.is_file():
            raise FileNotFoundError(self.weights)
        with self.weights.open("rb") as file:
            self.identity = hashlib.file_digest(file, "sha256").hexdigest()
        self.model = None
        self.requests = self.cache_hits = 0

    def predict(self, image):
        if image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise ValueError("Expected a nonempty native BGR frame.")
        self.requests += 1
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        target = self.cache / f"{digest}_{image.shape[1]}x{image.shape[0]}_{self.identity}_roles640_v1.json"
        if target.exists():
            record = json.loads(target.read_text(encoding="utf-8"))
            if (record["image_sha256"] != digest or record["weights_sha256"] != self.identity
                    or record["image_size"] != 640 or record["confidence_threshold"] != .10
                    or record["native_shape"] != list(image.shape)):
                raise ValueError("Semantic role cache provenance mismatch.")
            self.cache_hits += 1
            return record
        if self.model is None:
            from ultralytics import YOLO
            self.model = YOLO(str(self.weights))
        result = self.model.predict(image, imgsz=640, conf=.10, device=self.device, verbose=False)[0].boxes
        record = {"image_sha256": digest, "weights_sha256": self.identity, "image_size": 640,
                  "native_shape": list(image.shape),
                  "confidence_threshold": .10, "classes": self.model.names, "predictions": [
                      {"xyxy": box, "class_id": int(label), "confidence": score}
                      for box, label, score in zip(result.xyxy.cpu().tolist(), result.cls.cpu().tolist(),
                                                   result.conf.cpu().tolist(), strict=True)]}
        self.cache.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(record), encoding="utf-8")
        temporary.replace(target)
        return record


class TemporalPersonRoles:
    """Refresh on new/reacquired IDs or interval; explicitly label propagated evidence.

    ID continuity is an assumption, not a re-identification proof. A missing frame
    or changed shot requests fresh semantics rather than carrying a role over it.
    """

    def __init__(self, backend, interval=10, uncertain_interval=3):
        if interval < 1 or uncertain_interval < 1:
            raise ValueError("Role refresh interval must be positive.")
        self.backend, self.interval = backend, interval
        self.uncertain_interval = uncertain_interval
        self.state = {}
        self.last_refresh = None
        self.last_frame = None

    def annotate(self, image, rows, frame_index):
        # Import lazily to keep role-provider setup independent of tracking imports.
        from src.teams.cached_roles import match_roles

        if self.last_frame is not None and frame_index <= self.last_frame:
            raise ValueError("Semantic roles require increasing source-frame indices.")
        self.last_frame = frame_index
        scopes = [(row.get("tracking_shot", 0), row.get("track_id")) for row in rows]
        refresh = self.last_refresh is None or frame_index - self.last_refresh >= self.interval
        if self.last_refresh is not None and frame_index - self.last_refresh >= self.uncertain_interval:
            refresh |= any(self.state.get(key, {}).get("evidence", {}).get("role", "UNKNOWN") == "UNKNOWN"
                           for key in scopes)
        refresh |= any(key not in self.state or self.state[key]["seen"] != frame_index - 1
                       for key in scopes)
        if not rows:
            return
        if refresh:
            record = self.backend.predict(image)
            classes = person_classes(record["classes"])
            predictions = [item for item in record["predictions"]
                           if item["class_id"] in classes and item["confidence"] >= .5]
            matches = match_roles(rows, predictions)
            for index, row in enumerate(rows):
                row.update(role="UNKNOWN", role_source="unavailable", role_detection_confidence=None,
                           role_reference_frame=frame_index)
                if index in matches:
                    slot, overlap = matches[index]
                    item = predictions[slot]
                    row.update(role_prediction(item["class_id"], item["confidence"], classes))
                    row["role_association_iou"] = overlap
                previous_role = self.state.get(scopes[index], {}).get("evidence", {}).get("role", "UNKNOWN")
                row["role_change_review"] = (previous_role != "UNKNOWN" and row["role"] != "UNKNOWN"
                                             and previous_role != row["role"])
            self.last_refresh = frame_index
        else:
            for key, row in zip(scopes, rows, strict=True):
                state = self.state[key]
                row.update(state["evidence"])
                row["role_source"] = ("temporal_propagation_unvalidated"
                                      if row["role"] != "UNKNOWN" else "unavailable")
        # Retain only currently observed identities; do not bridge an occlusion gap.
        keys = ("role", "role_detection_confidence", "role_reference_frame")
        self.state = {key: {"seen": frame_index, "evidence": {name: row[name] for name in keys}}
                      for key, row in zip(scopes, rows, strict=True) if key[1] is not None}
