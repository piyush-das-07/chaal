"""Local project presentation and append-only, source-bound human corrections.

No inference is performed here. Archiving hides a project in the product library;
original media and predictions remain available for restoration.
"""

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from uuid import uuid4

from src.storage.cache import BoundedCache, file_version

TEAMS = {"TEAM_1", "TEAM_2", "UNKNOWN"}
ROLES = {"OUTFIELD_PLAYER", "GOALKEEPER", "REFEREE", "UNKNOWN"}


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def text(value, maximum=120):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError("Enter text of 1 to " + str(maximum) + " characters")
    return value.strip()


class ProductStore:
    def __init__(self, root):
        self.path = Path(root) / "data/studio/project_details.json"
        self.lock = RLock()

    def read(self):
        return json.loads(self.path.read_bytes()) if self.path.exists() else {}

    def details(self, key):
        with self.lock:
            return self.read().get(key, {})

    def update(self, key, payload):
        if not isinstance(payload, dict):
            raise TypeError("Project details must be an object")
        with self.lock:
            data = self.read()
            value = data.setdefault(key, {})
            for name in ("title", "collection", "team_a", "team_b"):
                if name in payload:
                    value[name] = text(payload[name])
            for name in ("colour_a", "colour_b"):
                if name in payload:
                    if not isinstance(payload[name], str) or not re.fullmatch(
                        r"#[0-9a-fA-F]{6}", payload[name]
                    ):
                        raise ValueError("Choose a six-digit team colour")
                    value[name] = payload[name]
            if "archived" in payload:
                if type(payload["archived"]) is not bool:
                    raise ValueError("Invalid archive state")
                value["archived"] = payload["archived"]
            value["updated_utc"] = datetime.now(UTC).isoformat()
            atomic_json(self.path, data)
            return value


class ManualReview:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.path = self.root / "data/studio/manual_reviews.json"
        self.lock = RLock()
        self.version = None
        self.events = []
        self.entries = {}
        self.hashes = BoundedCache(16)

    def refresh(self):
        with self.lock:
            return self._refresh()

    def _refresh(self):
        version = file_version(self.path) if self.path.exists() else None
        if version != self.version:
            data = json.loads(self.path.read_bytes()) if version else {"events": []}
            self.events = data["events"]
            reverted = {e["target"] for e in self.events if e["kind"] == "revert"}
            self.entries = {}
            for event in self.events:
                if event["kind"] != "revert" and event["id"] not in reverted:
                    token = event["analysis_id"], event["frame"]
                    self.entries.setdefault(token, []).append(event)
            self.version = version
        return version

    def fingerprint(self, path):
        token = file_version(path)
        digest = self.hashes.get(token)
        if digest is None:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            self.hashes.put(token, digest)
        return digest

    def active(self, key, frame, source):
        with self.lock:
            self.refresh()
            events = self.entries.get((key, frame), [])
            if not events:
                return []
            digest = self.fingerprint(source)
            return [e for e in events if e["source_sha256"] == digest]

    def apply(self, key, frame, row, source, *, events=None):
        identity = row.get("id", row.get("track_id"))
        shot = row.get("shot", row.get("tracking_shot", 0))
        result = row
        for event in self.active(key, frame, source) if events is None else events:
            if (
                event["kind"] == "classification"
                and event["track_id"] == identity
                and event["shot"] == shot
            ):
                result = {
                    **result,
                    **event["changes"],
                    "manual_correction": event["id"],
                    "automated_classification": event["original"],
                }
        return result

    def add(self, key, payload, frame, source):
        if not isinstance(payload, dict):
            raise TypeError("Correction must be an object")
        reviewer = text(payload.get("reviewer"), 80)
        reason = text(payload.get("reason"), 500)
        kind = payload.get("kind", "classification")
        with self.lock:
            self.refresh()
            event = {
                "id": uuid4().hex,
                "analysis_id": key,
                "frame": frame["frame"],
                "reviewer": reviewer,
                "reason": reason,
                "created_utc": datetime.now(UTC).isoformat(),
                "kind": kind,
                "source_file": str(source.relative_to(self.root)),
                "source_sha256": self.fingerprint(source),
            }
            if kind == "revert":
                target = next(
                    (
                        e
                        for e in self.events
                        if e["id"] == payload.get("target") and e["analysis_id"] == key
                    ),
                    None,
                )
                if (
                    target is None
                    or target["kind"] == "revert"
                    or any(e.get("target") == target["id"] for e in self.events)
                ):
                    raise ValueError("Choose an active correction to undo")
                event["target"] = target["id"]
                for name in ("frame", "source_file", "source_sha256"):
                    event[name] = target[name]
            elif kind == "classification":
                identity = payload.get("track_id")
                people = [p for p in frame["players"] if p["track_id"] == identity]
                if type(identity) is not int or len(people) != 1:
                    raise ValueError("Choose a unique player visible on this source frame")
                person = people[0]
                changes = payload.get("changes")
                if (
                    not isinstance(changes, dict)
                    or not changes
                    or set(changes) - {"team", "role"}
                ):
                    raise ValueError("Only team and role can be corrected")
                if (
                    changes.get("team", "UNKNOWN") not in TEAMS
                    or changes.get("role", "UNKNOWN") not in ROLES
                ):
                    raise ValueError("Invalid team or role")
                event.update(
                    track_id=person["track_id"],
                    shot=person["shot"],
                    changes=changes,
                    original=person.get("automated_classification")
                    or {k: person[k] for k in ("team", "role")},
                )
            elif kind == "group":
                ids = payload.get("track_ids")
                if (
                    not isinstance(ids, list)
                    or not 2 <= len(ids) <= 11
                    or any(type(i) is not int for i in ids)
                    or len(set(ids)) != len(ids)
                ):
                    raise ValueError("Choose 2 to 11 distinct visible track IDs")
                people = [p for p in frame["players"] if p["track_id"] in ids]
                if len(people) != len(ids) or len({p["shot"] for p in people}) != 1:
                    raise ValueError("Group members must be visible in the same shot")
                event.update(
                    track_ids=ids,
                    label=text(payload.get("label"), 60),
                    shot=people[0]["shot"],
                )
            else:
                raise ValueError("Unsupported review action")
            atomic_json(
                self.path, {"schema_version": 1, "events": self.events + [event]}
            )
            self.refresh()
            return event

    def history(self, key):
        with self.lock:
            self.refresh()
            reverted = {e["target"] for e in self.events if e["kind"] == "revert"}
            return [
                {**e, "active": e["id"] not in reverted and e["kind"] != "revert"}
                for e in self.events
                if e["analysis_id"] == key
            ]
